"""
CRISPGen - Cross-Attention Discriminator  (v2 — imbalance-corrected)
=====================================================================
Predicts off-target cleavage score from paired DNABERT-2 embeddings:
  - emb_grna      (N, 768): guide RNA embedding
  - emb_offtarget (N, 768): off-target genomic locus embedding
  - mismatches    (N,):     integer mismatch count (auxiliary feature)

Architecture:
  1. Multi-Head Cross-Attention  (gRNA queries over off-target keys/values)
  2. Residual projection + LayerNorm
  3. CNN backbone over the fused token dimension
  4. Dense head with mismatch scalar injection → scalar cleavage score

v2 changes:
  - WeightedRandomSampler: positive events (score > 0) upsampled 10×
  - Loss: weighted MSE (focal-style) + Pearson term
  - Checkpoint saved on best *val PCC* (not val MSE)
  - 60 epochs with cosine LR schedule

Usage:
    python discriminator.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import json

# ──────────────────────────────────────────────
# 0. Paths & hyperparameters
# ──────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH   = os.path.join(SCRIPT_DIR, "X_offtarget_dnabert.npz")
CKPT_PATH    = os.path.join(SCRIPT_DIR, "discriminator_best.pt")
METRICS_PATH = os.path.join(SCRIPT_DIR, "discriminator_metrics.json")

EMB_DIM      = 768
N_HEADS      = 8          # must divide EMB_DIM evenly
DROPOUT      = 0.1
CNN_CHANNELS = 256
CNN_KERNEL   = 3
HIDDEN_DIM   = 512

BATCH_SIZE      = 512
EPOCHS          = 60
LR              = 3e-4
WEIGHT_DECAY    = 1e-4
TRAIN_FRAC      = 0.80
SEED            = 42
POS_OVERSAMPLE  = 10    # positive events (score>0) are drawn this many times more often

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
# 2. Dataset
# ──────────────────────────────────────────────
class OffTargetDataset(Dataset):
    def __init__(self, emb_grna, emb_offtarget, targets, mismatches):
        self.emb_grna      = torch.from_numpy(emb_grna).float()
        self.emb_offtarget = torch.from_numpy(emb_offtarget).float()
        self.targets       = torch.from_numpy(targets).float()
        mm = mismatches.astype(np.float32)
        self.mismatches    = torch.from_numpy(mm / max(mm.max(), 1.0)).float()
        # Sample weights: positive events (score > 0) get POS_OVERSAMPLE weight
        self.sample_weights = torch.where(
            self.targets > 0,
            torch.full_like(self.targets, float(POS_OVERSAMPLE)),
            torch.ones_like(self.targets),
        )

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return (self.emb_grna[idx],
                self.emb_offtarget[idx],
                self.mismatches[idx],
                self.targets[idx])

# ──────────────────────────────────────────────
# 3. Model
# ──────────────────────────────────────────────
class CrossAttentionDiscriminator(nn.Module):
    """
    Cross-Attention Discriminator for gRNA / off-target cleavage prediction.

    Each embedding (768-d) is treated as a single token.  Cross-attention lets
    the gRNA query attend over the off-target context, capturing nucleotide
    interaction patterns that are the hallmark of off-target binding.

    The attended representation is then fused via a 1-D CNN backbone (operating
    over the 2-token sequence) before a dense head produces the scalar score.
    """

    def __init__(self,
                 emb_dim:      int = EMB_DIM,
                 n_heads:      int = N_HEADS,
                 cnn_channels: int = CNN_CHANNELS,
                 cnn_kernel:   int = CNN_KERNEL,
                 hidden_dim:   int = HIDDEN_DIM,
                 dropout:      float = DROPOUT):
        super().__init__()

        # ── Layer-norm inputs ──────────────────────────────────────────────
        self.ln_grna   = nn.LayerNorm(emb_dim)
        self.ln_offtgt = nn.LayerNorm(emb_dim)

        # ── Cross-Attention: gRNA queries, off-target keys/values ──────────
        # batch_first=True → (B, seq, dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=emb_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_ln   = nn.LayerNorm(emb_dim)

        # ── Self-Attention: let attended gRNA and off-target interact again ─
        self.self_attn = nn.MultiheadAttention(
            embed_dim=emb_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.self_attn_ln = nn.LayerNorm(emb_dim)

        # ── CNN backbone over the 2-token sequence ─────────────────────────
        # Input:  (B, 2, 768)  treated as (B, channels_in=768, length=2)
        self.cnn = nn.Sequential(
            nn.Conv1d(emb_dim, cnn_channels, kernel_size=cnn_kernel,
                      padding=cnn_kernel // 2),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),   # → (B, cnn_channels, 1)
        )

        # ── Dense prediction head (with mismatch scalar injection) ─────────
        self.head = nn.Sequential(
            nn.Linear(cnn_channels + 1, hidden_dim),   # +1 for mismatch scalar
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),              # clamp output to [0,1]
        )

    def forward(self,
                emb_grna:      torch.Tensor,   # (B, 768)
                emb_offtarget: torch.Tensor,   # (B, 768)
                mismatches:    torch.Tensor,   # (B,)
                ) -> torch.Tensor:             # (B,)

        g = self.ln_grna(emb_grna).unsqueeze(1)       # (B, 1, 768)
        o = self.ln_offtgt(emb_offtarget).unsqueeze(1) # (B, 1, 768)

        # Cross-attention: gRNA queries attend over off-target
        attended, _ = self.cross_attn(query=g, key=o, value=o)
        g = self.attn_ln(g + attended)                # residual + LN

        # Self-attention over the concatenated pair
        pair = torch.cat([g, o], dim=1)               # (B, 2, 768)
        sa, _ = self.self_attn(pair, pair, pair)
        pair  = self.self_attn_ln(pair + sa)

        # CNN backbone: (B, 2, 768) → (B, 768, 2) → conv → (B, C)
        x = pair.transpose(1, 2)                      # (B, 768, 2)
        x = self.cnn(x).squeeze(-1)                   # (B, cnn_channels)

        # Inject normalised mismatch count
        mm = mismatches.unsqueeze(1)                  # (B, 1)
        x  = torch.cat([x, mm], dim=1)               # (B, C+1)

        return self.head(x).squeeze(1)                # (B,)


# ──────────────────────────────────────────────
# 4. Loss helpers
# ──────────────────────────────────────────────
def pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - Pearson r  (minimising drives higher correlation)."""
    vp = pred   - pred.mean()
    vt = target - target.mean()
    r  = (vp * vt).sum() / (vp.norm() * vt.norm() + 1e-8)
    return 1.0 - r


def weighted_mse(pred: torch.Tensor,
                 target: torch.Tensor,
                 pos_weight: float = float(POS_OVERSAMPLE)) -> torch.Tensor:
    """MSE with higher penalty on non-zero (positive off-target) events.

    Samples with target > 0 receive a weight of pos_weight; others weight=1.
    This is functionally equivalent to a focal-style loss for regression.
    """
    w = torch.where(target > 0,
                    torch.full_like(target, pos_weight),
                    torch.ones_like(target))
    return (w * (pred - target) ** 2).mean()


# ──────────────────────────────────────────────
# 5. Load data
# ──────────────────────────────────────────────
print(f"\n[Step 1] Loading off-target cache …")
cache = np.load(CACHE_PATH)
dataset = OffTargetDataset(
    cache["emb_grna"],
    cache["emb_offtarget"],
    cache["targets"],
    cache["mismatches"],
)
print(f"         Total samples : {len(dataset)}")

n_train = int(len(dataset) * TRAIN_FRAC)
n_val   = len(dataset) - n_train
train_ds, val_ds = random_split(
    dataset, [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED),
)
print(f"         Train : {n_train}   Val : {n_val}")

# Weighted sampler — upsample positive off-target events during training
train_weights = dataset.sample_weights[train_ds.indices]
n_pos  = (train_weights > 1).sum().item()
n_neg  = (train_weights == 1).sum().item()
print(f"         Positives (score>0) : {n_pos:,}  ({100*n_pos/n_train:.1f}%)")
print(f"         Negatives (score=0) : {n_neg:,}  ({100*n_neg/n_train:.1f}%)")
sampler = WeightedRandomSampler(
    weights=train_weights,
    num_samples=len(train_ds),
    replacement=True,
)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          sampler=sampler, num_workers=4, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=4, pin_memory=True)

# ──────────────────────────────────────────────
# 6. Model, optimiser, scheduler
# ──────────────────────────────────────────────
print(f"\n[Step 2] Initialising model …")
model = CrossAttentionDiscriminator().to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"         Trainable parameters: {n_params:,}")

optimiser = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimiser, T_max=EPOCHS, eta_min=LR / 100)

# ──────────────────────────────────────────────
# 7. Training loop
# ──────────────────────────────────────────────
print(f"\n[Step 3] Training for {EPOCHS} epochs …\n")

best_val_pcc = -float("inf")   # checkpoint now tracked by PCC, not MSE
history      = []

for epoch in range(1, EPOCHS + 1):

    # ── Train ──────────────────────────────────────────────────────────────
    model.train()
    train_wloss = train_pcc = 0.0
    all_train_pred, all_train_true = [], []
    for g, o, mm, y in tqdm(train_loader,
                              desc=f"Epoch {epoch:02d}/{EPOCHS} [train]",
                              leave=False):
        g, o, mm, y = g.to(device), o.to(device), mm.to(device), y.to(device)
        optimiser.zero_grad()
        pred = model(g, o, mm)
        # focal-style weighted MSE + Pearson term
        loss = weighted_mse(pred, y) + 0.1 * pearson_loss(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        train_wloss += weighted_mse(pred.detach(), y).item() * len(y)
        all_train_pred.append(pred.detach().cpu())
        all_train_true.append(y.cpu())

    train_wloss /= n_train
    all_train_pred = torch.cat(all_train_pred)
    all_train_true = torch.cat(all_train_true)
    train_pcc = (1 - pearson_loss(all_train_pred, all_train_true)).item()

    # ── Validate ───────────────────────────────────────────────────────────
    model.eval()
    val_mse_raw = 0.0
    all_pred, all_true = [], []
    with torch.no_grad():
        for g, o, mm, y in val_loader:
            g, o, mm, y = g.to(device), o.to(device), mm.to(device), y.to(device)
            pred = model(g, o, mm)
            # report plain MSE on validation (no weighting) for interpretability
            val_mse_raw += nn.functional.mse_loss(pred, y).item() * len(y)
            all_pred.append(pred.cpu())
            all_true.append(y.cpu())

    val_mse_raw /= n_val
    all_pred = torch.cat(all_pred)
    all_true  = torch.cat(all_true)
    val_pcc  = (1 - pearson_loss(all_pred, all_true)).item()

    scheduler.step()

    row = dict(epoch=epoch,
               train_wmse=round(train_wloss, 6),
               train_pcc=round(train_pcc, 4),
               val_mse=round(val_mse_raw, 6),
               val_pcc=round(val_pcc, 4),
               lr=round(scheduler.get_last_lr()[0], 8))
    history.append(row)

    # ── Checkpoint on best val PCC ─────────────────────────────────────────
    flag = ""
    if val_pcc > best_val_pcc:
        best_val_pcc = val_pcc
        torch.save(model.state_dict(), CKPT_PATH)
        flag = "  ← best PCC"

    print(f"Epoch {epoch:02d}/{EPOCHS}  "
          f"train wMSE={train_wloss:.5f}  PCC={train_pcc:.4f}  |  "
          f"val MSE={val_mse_raw:.5f}  PCC={val_pcc:.4f}{flag}")

# ──────────────────────────────────────────────
# 8. Save metrics
# ──────────────────────────────────────────────
with open(METRICS_PATH, "w") as f:
    json.dump({"best_val_pcc": round(best_val_pcc, 4),
               "history": history}, f, indent=2)
print(f"\n✅ Training complete.")
print(f"   Best val PCC : {best_val_pcc:.4f}")
print(f"   Checkpoint   : {CKPT_PATH}")
print(f"   Metrics JSON : {METRICS_PATH}")
