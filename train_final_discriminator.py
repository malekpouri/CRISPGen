"""
CRISPGen - Final Discriminator Training  (v3 — unified dataset)
================================================================
Trains the Cross-Attention Discriminator on the 1.59M-row unified
off-target cache (X_unified_offtarget_dnabert.npz).

Key design points:
  - Memory-mapped npz loading  → only the slices needed per batch
    are pulled into RAM (avoids loading 4.38 GB at once).
  - WeightedRandomSampler      → positive events (1.04 %) upsampled ×20.
  - Weighted MSE + Pearson     → focal-style penalty on positives.
  - Checkpoint on best val PCC (not MSE).
  - 45 epochs, CosineAnnealingLR.

Outputs:
  final_biomimetic_discriminator.pt   — best checkpoint (by val PCC)
  final_discriminator_metrics.json    — per-epoch loss/PCC history
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# ──────────────────────────────────────────────
# 0. Paths & hyper-parameters
# ──────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH   = os.path.join(SCRIPT_DIR, "X_unified_offtarget_dnabert.npz")
CKPT_PATH    = os.path.join(SCRIPT_DIR, "final_biomimetic_discriminator.pt")
METRICS_PATH = os.path.join(SCRIPT_DIR, "final_discriminator_metrics.json")

# Model
EMB_DIM      = 768
N_HEADS      = 8
DROPOUT      = 0.15
CNN_CHANNELS = 256
HIDDEN_DIM   = 512

# Training
BATCH_SIZE      = 1024      # large batch fits easily in 8 GB VRAM for pre-computed embeds
EPOCHS          = 45
LR              = 3e-4
WEIGHT_DECAY    = 1e-4
TRAIN_FRAC      = 0.80
SEED            = 42
POS_OVERSAMPLE  = 20        # positive events drawn ~20× more often than negatives

# ──────────────────────────────────────────────
# 1. Device
# ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Device] {device}")
if device.type == "cuda":
    print(f"         {torch.cuda.get_device_name(0)}  "
          f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
torch.manual_seed(SEED)
if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

# ──────────────────────────────────────────────
# 2. Memory-efficient dataset
# ──────────────────────────────────────────────
class NpzDataset(Dataset):
    """
    Loads the full npz into RAM once, then serves tensors per index.
    For 4.38 GB at float32 the two embedding arrays alone are ~3.7 GB;
    we convert them to float16 in memory (halving to ~1.85 GB) and cast
    back to float32 per batch on the GPU.
    """
    def __init__(self, path: str):
        print(f"\n[Step 1] Memory-mapping {os.path.basename(path)} …")
        raw = np.load(path)
        # Store embeddings as float16 to halve RAM usage
        self.emb_grna      = torch.from_numpy(raw["emb_grna"].astype(np.float16))
        self.emb_offtarget = torch.from_numpy(raw["emb_offtarget"].astype(np.float16))
        self.targets       = torch.from_numpy(raw["targets"].astype(np.float32))
        mm = raw["mismatches"].astype(np.float32)
        self.mismatches    = torch.from_numpy(mm / max(float(mm.max()), 1.0))

        # Sample weights for WeightedRandomSampler
        self.sample_weights = torch.where(
            self.targets > 0,
            torch.full_like(self.targets, float(POS_OVERSAMPLE)),
            torch.ones_like(self.targets),
        )
        pos = int((self.targets > 0).sum())
        neg = len(self.targets) - pos
        print(f"         Total      : {len(self.targets):,}")
        print(f"         Positives  : {pos:,}  ({100*pos/len(self.targets):.2f}%)")
        print(f"         Negatives  : {neg:,}  ({100*neg/len(self.targets):.2f}%)")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return (
            self.emb_grna[idx].float(),       # cast back to f32 per sample
            self.emb_offtarget[idx].float(),
            self.mismatches[idx],
            self.targets[idx],
        )

# ──────────────────────────────────────────────
# 3. Model
# ──────────────────────────────────────────────
class CrossAttentionDiscriminator(nn.Module):
    """
    Cross-Attention Discriminator — final production version.

    Flow:
      LayerNorm → Cross-Attn (gRNA q, off-target k/v) → Residual + LN
               → Self-Attn on [gRNA‖off-target] pair  → Residual + LN
               → CNN 1-D backbone (2 tokens × 768-d)
               → Dense head + mismatch scalar → Sigmoid score
    """
    def __init__(self):
        super().__init__()
        self.ln_g  = nn.LayerNorm(EMB_DIM)
        self.ln_o  = nn.LayerNorm(EMB_DIM)

        self.cross_attn = nn.MultiheadAttention(
            EMB_DIM, N_HEADS, dropout=DROPOUT, batch_first=True)
        self.cross_ln   = nn.LayerNorm(EMB_DIM)

        self.self_attn  = nn.MultiheadAttention(
            EMB_DIM, N_HEADS, dropout=DROPOUT, batch_first=True)
        self.self_ln    = nn.LayerNorm(EMB_DIM)

        self.cnn = nn.Sequential(
            nn.Conv1d(EMB_DIM, CNN_CHANNELS, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(CNN_CHANNELS, CNN_CHANNELS, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(CNN_CHANNELS + 1, HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, g, o, mm):
        g = self.ln_g(g).unsqueeze(1)          # (B,1,768)
        o = self.ln_o(o).unsqueeze(1)

        ca, _ = self.cross_attn(g, o, o)
        g     = self.cross_ln(g + ca)

        pair  = torch.cat([g, o], dim=1)       # (B,2,768)
        sa, _ = self.self_attn(pair, pair, pair)
        pair  = self.self_ln(pair + sa)

        x = self.cnn(pair.transpose(1, 2)).squeeze(-1)   # (B,C)
        x = torch.cat([x, mm.unsqueeze(1)], dim=1)        # (B,C+1)
        return self.head(x).squeeze(1)                     # (B,)

# ──────────────────────────────────────────────
# 4. Loss helpers
# ──────────────────────────────────────────────
def pearson_r(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    vp = pred - pred.mean()
    vt = tgt  - tgt.mean()
    return (vp * vt).sum() / (vp.norm() * vt.norm() + 1e-8)

def weighted_mse(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    w = torch.where(tgt > 0,
                    torch.full_like(tgt, float(POS_OVERSAMPLE)),
                    torch.ones_like(tgt))
    return (w * (pred - tgt) ** 2).mean()

def combined_loss(pred, tgt, pcc_weight=0.2):
    return weighted_mse(pred, tgt) + pcc_weight * (1.0 - pearson_r(pred, tgt))

# ──────────────────────────────────────────────
# 5. Data split & loaders
# ──────────────────────────────────────────────
dataset = NpzDataset(CACHE_PATH)

n_train = int(len(dataset) * TRAIN_FRAC)
n_val   = len(dataset) - n_train
train_ds, val_ds = random_split(
    dataset, [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED),
)
print(f"         Train : {n_train:,}   Val : {n_val:,}")

train_weights = dataset.sample_weights[train_ds.indices]
sampler = WeightedRandomSampler(train_weights, len(train_ds), replacement=True)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          sampler=sampler, num_workers=4,
                          pin_memory=True, persistent_workers=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=4,
                          pin_memory=True, persistent_workers=True)

# ──────────────────────────────────────────────
# 6. Model, optimiser, scheduler
# ──────────────────────────────────────────────
print(f"\n[Step 2] Initialising Cross-Attention Discriminator …")
model    = CrossAttentionDiscriminator().to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"         Trainable parameters: {n_params:,}")

optimiser = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimiser, T_max=EPOCHS, eta_min=LR / 100)

# ──────────────────────────────────────────────
# 7. Training loop
# ──────────────────────────────────────────────
print(f"\n[Step 3] Training for {EPOCHS} epochs …\n")

best_val_pcc = -float("inf")
history      = []

for epoch in range(1, EPOCHS + 1):

    # ── Train ─────────────────────────────────────────────────────────────
    model.train()
    t_loss_sum = 0.0
    t_pred_buf, t_true_buf = [], []

    for g, o, mm, y in tqdm(train_loader,
                              desc=f"Ep {epoch:02d}/{EPOCHS} [train]",
                              leave=False, dynamic_ncols=True):
        g, o, mm, y = g.to(device), o.to(device), mm.to(device), y.to(device)
        optimiser.zero_grad()
        pred = model(g, o, mm)
        loss = combined_loss(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()

        t_loss_sum += weighted_mse(pred.detach(), y).item() * len(y)
        t_pred_buf.append(pred.detach().cpu())
        t_true_buf.append(y.cpu())

    t_wmse  = t_loss_sum / n_train
    t_pred  = torch.cat(t_pred_buf)
    t_true  = torch.cat(t_true_buf)
    t_pcc   = pearson_r(t_pred, t_true).item()

    # ── Validate ──────────────────────────────────────────────────────────
    model.eval()
    v_mse_sum = 0.0
    v_pred_buf, v_true_buf = [], []

    with torch.no_grad():
        for g, o, mm, y in val_loader:
            g, o, mm, y = g.to(device), o.to(device), mm.to(device), y.to(device)
            pred = model(g, o, mm)
            v_mse_sum += nn.functional.mse_loss(pred, y).item() * len(y)
            v_pred_buf.append(pred.cpu())
            v_true_buf.append(y.cpu())

    v_mse  = v_mse_sum / n_val
    v_pred = torch.cat(v_pred_buf)
    v_true = torch.cat(v_true_buf)
    v_pcc  = pearson_r(v_pred, v_true).item()

    scheduler.step()

    row = dict(epoch=epoch,
               train_wmse=round(t_wmse, 6),
               train_pcc=round(t_pcc, 4),
               val_mse=round(v_mse, 6),
               val_pcc=round(v_pcc, 4),
               lr=round(scheduler.get_last_lr()[0], 8))
    history.append(row)

    flag = ""
    if v_pcc > best_val_pcc:
        best_val_pcc = v_pcc
        torch.save(model.state_dict(), CKPT_PATH)
        flag = "  ← best PCC"

    print(f"Ep {epoch:02d}/{EPOCHS}  "
          f"train wMSE={t_wmse:.5f}  PCC={t_pcc:.4f}  |  "
          f"val MSE={v_mse:.5f}  PCC={v_pcc:.4f}{flag}")

# ──────────────────────────────────────────────
# 8. Save metrics
# ──────────────────────────────────────────────
with open(METRICS_PATH, "w") as f:
    json.dump({"best_val_pcc": round(best_val_pcc, 4),
               "total_epochs": EPOCHS,
               "history": history}, f, indent=2)

print(f"\n{'='*60}")
print(f"  FINAL DISCRIMINATOR TRAINING COMPLETE")
print(f"{'='*60}")
print(f"  Best val PCC : {best_val_pcc:.4f}")
print(f"  Checkpoint   : {CKPT_PATH}")
print(f"  Metrics JSON : {METRICS_PATH}")
print(f"{'='*60}")
