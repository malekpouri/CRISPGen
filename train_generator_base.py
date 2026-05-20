"""
CRISPGen - Conditional Latent Diffusion Generator  (base implementation)
=========================================================================
Architecture overview:
  1. Condition encoder  — projects [efficiency_scalar] into a 768-dim
     condition vector via sinusoidal timestep-style embedding.
  2. Denoising Transformer Decoder  — 6 layers, 512-dim model dim,
     8 heads.  At each diffusion step t it takes:
       • noisy latent z_t  (B, 768)
       • timestep t         (B,)     — sinusoidal embedding
       • efficiency cond c  (B, 768) — desired efficiency level
     and predicts the noise ε (DDPM-style x0 prediction).
  3. DDPM sampler  — 1000-step linear β schedule; inference runs
     50 DDIM steps for speed.
  4. Sequence Projection Head  — maps generated 768-dim latent to
     (20, 4) logits over {A, C, G, T} per position → 20-bp gRNA string.

Training objective:
  • Diffusion loss   : MSE(pred_noise, true_noise)
  • Efficiency loss  : MSE(pred_efficiency, target_efficiency)   [auxiliary]
    The model simultaneously learns to reconstruct the gRNA embedding AND
    to predict the efficiency of its output — these two signals reinforce
    each other inside the shared latent space.

Outputs:
  generator_base.pt                 — best checkpoint (by val diffusion loss)
  generator_base_metrics.json       — per-epoch history
  generator_samples.txt             — 20 synthesised gRNA sequences

Usage:
    python train_generator_base.py
"""

import os, json, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# ──────────────────────────────────────────────
# 0. Paths & hyper-parameters
# ──────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH   = os.path.join(SCRIPT_DIR, "X_dnabert.npz")
CKPT_PATH    = os.path.join(SCRIPT_DIR, "generator_base.pt")
METRICS_PATH = os.path.join(SCRIPT_DIR, "generator_base_metrics.json")
SAMPLES_PATH = os.path.join(SCRIPT_DIR, "generator_samples.txt")

# Diffusion
T_STEPS      = 1000        # training diffusion steps
BETA_START   = 1e-4
BETA_END     = 0.02
DDIM_STEPS   = 50          # inference steps

# Model
LATENT_DIM   = 768
MODEL_DIM    = 512
N_HEADS      = 8
N_LAYERS     = 6
DROPOUT      = 0.1
SEQ_LEN      = 20          # gRNA length in nucleotides
VOCAB_SIZE   = 4           # A C G T

# Training
BATCH_SIZE   = 256
EPOCHS       = 60
LR           = 3e-4
WEIGHT_DECAY = 1e-4
TRAIN_FRAC   = 0.85
SEED         = 42
EFF_LOSS_W   = 0.3         # weight of auxiliary efficiency prediction loss

NUCLEOTIDES  = ["A", "C", "G", "T"]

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
# 2. DDPM noise schedule
# ──────────────────────────────────────────────
def make_ddpm_schedule(T: int, beta_start: float, beta_end: float):
    betas      = torch.linspace(beta_start, beta_end, T)          # (T,)
    alphas     = 1.0 - betas
    alpha_bar  = torch.cumprod(alphas, dim=0)                     # ᾱ_t
    return betas, alphas, alpha_bar

betas, alphas, alpha_bar = make_ddpm_schedule(T_STEPS, BETA_START, BETA_END)
alpha_bar = alpha_bar.to(device)

def q_sample(x0: torch.Tensor, t: torch.Tensor,
             noise: torch.Tensor | None = None) -> tuple:
    """Forward diffusion: sample x_t given x_0 and t."""
    if noise is None:
        noise = torch.randn_like(x0)
    ab  = alpha_bar[t].view(-1, 1)                                # (B,1)
    x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
    return x_t, noise

# ──────────────────────────────────────────────
# 3. Sinusoidal embedding (shared for timestep and efficiency)
# ──────────────────────────────────────────────
class SinusoidalEmbedding(nn.Module):
    """Maps a scalar in [0,1] or integer timestep to a d-dim vector."""
    def __init__(self, dim: int, max_period: int = 10_000):
        super().__init__()
        self.dim        = dim
        self.max_period = max_period

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B,) float or int
        half    = self.dim // 2
        freqs   = torch.exp(
            -math.log(self.max_period) *
            torch.arange(half, device=x.device) / half
        )                                                          # (half,)
        args    = x.float().unsqueeze(1) * freqs.unsqueeze(0)     # (B, half)
        emb     = torch.cat([args.sin(), args.cos()], dim=-1)     # (B, dim)
        return emb

# ──────────────────────────────────────────────
# 4. Condition encoder
# ──────────────────────────────────────────────
class ConditionEncoder(nn.Module):
    """
    Projects a scalar efficiency value (0–1) into LATENT_DIM space.
    This becomes the 'cross-attention key/value' for the denoising decoder.
    """
    def __init__(self):
        super().__init__()
        self.sin_emb = SinusoidalEmbedding(MODEL_DIM)
        self.proj    = nn.Sequential(
            nn.Linear(MODEL_DIM, LATENT_DIM),
            nn.SiLU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )

    def forward(self, efficiency: torch.Tensor) -> torch.Tensor:
        # efficiency: (B,) in [0,1]
        # Scale to [0, 1000] to match timestep magnitude for sinusoidal emb
        e = self.sin_emb(efficiency * 1000)
        return self.proj(e)                                        # (B, LATENT_DIM)

# ──────────────────────────────────────────────
# 5. Denoising Transformer Decoder
# ──────────────────────────────────────────────
class DenoisingTransformerDecoder(nn.Module):
    """
    Predicts ε (noise) in the DDPM x_0-prediction formulation.

    Inputs:
      z_t   (B, LATENT_DIM)  — noisy latent at step t
      t     (B,)             — diffusion timestep (integer 0..T-1)
      cond  (B, LATENT_DIM)  — efficiency condition vector

    The three inputs are fused via learned projections into MODEL_DIM,
    then processed by a stack of Transformer decoder layers where:
      • self-attention operates over a (B, 3, MODEL_DIM) sequence
        (z_t token, t token, cond token)
      • cross-attention lets z_t attend over [t, cond]
    Output: predicted noise ε with shape (B, LATENT_DIM).
    """
    def __init__(self):
        super().__init__()
        self.t_emb    = SinusoidalEmbedding(MODEL_DIM)
        self.z_proj   = nn.Linear(LATENT_DIM, MODEL_DIM)
        self.c_proj   = nn.Linear(LATENT_DIM, MODEL_DIM)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=MODEL_DIM, nhead=N_HEADS,
            dim_feedforward=MODEL_DIM * 4,
            dropout=DROPOUT, activation="gelu",
            batch_first=True, norm_first=True,   # pre-LN for stability
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=N_LAYERS)

        # Output projection back to latent space — predicts noise ε
        self.out_proj = nn.Sequential(
            nn.LayerNorm(MODEL_DIM),
            nn.Linear(MODEL_DIM, LATENT_DIM),
        )
        # Auxiliary head: predicts efficiency from the denoised representation
        self.eff_head = nn.Sequential(
            nn.Linear(MODEL_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self,
                z_t:  torch.Tensor,    # (B, LATENT_DIM)
                t:    torch.Tensor,    # (B,)  integer
                cond: torch.Tensor,    # (B, LATENT_DIM)
                ) -> tuple:
        # Project each input to MODEL_DIM, treat as a 3-token sequence
        zt_tok  = self.z_proj(z_t).unsqueeze(1)    # (B, 1, MODEL_DIM)
        t_tok   = self.t_emb(t.float()).unsqueeze(1)# (B, 1, MODEL_DIM)
        c_tok   = self.c_proj(cond).unsqueeze(1)   # (B, 1, MODEL_DIM)

        # Target = noisy latent token; memory = [timestep, condition]
        tgt     = zt_tok                            # (B, 1, MODEL_DIM)
        memory  = torch.cat([t_tok, c_tok], dim=1) # (B, 2, MODEL_DIM)

        out     = self.decoder(tgt, memory)         # (B, 1, MODEL_DIM)
        out     = out.squeeze(1)                    # (B, MODEL_DIM)

        noise_pred = self.out_proj(out)             # (B, LATENT_DIM)
        eff_pred   = self.eff_head(out)             # (B, 1)

        return noise_pred, eff_pred.squeeze(1)

# ──────────────────────────────────────────────
# 6. Sequence Projection Head
# ──────────────────────────────────────────────
class SequenceProjectionHead(nn.Module):
    """
    Maps a 768-dim latent vector to (SEQ_LEN, VOCAB_SIZE) logits.
    Each of the 20 positions independently predicts one of {A, C, G, T}.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 1024),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(1024, SEQ_LEN * VOCAB_SIZE),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        logits = self.net(z)                               # (B, 20*4)
        return logits.view(-1, SEQ_LEN, VOCAB_SIZE)        # (B, 20, 4)

    def decode(self, z: torch.Tensor) -> list[str]:
        """Greedy decode a batch of latents to 20-bp strings."""
        logits = self.forward(z)                           # (B, 20, 4)
        idxs   = logits.argmax(dim=-1)                    # (B, 20)
        return ["".join(NUCLEOTIDES[i] for i in row) for row in idxs.tolist()]

# ──────────────────────────────────────────────
# 7. Full Generator model
# ──────────────────────────────────────────────
class CRISPGenGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cond_enc = ConditionEncoder()
        self.denoiser = DenoisingTransformerDecoder()
        self.seq_head = SequenceProjectionHead()

    def forward(self, z_t, t, efficiency):
        cond              = self.cond_enc(efficiency)
        noise_pred, eff_p = self.denoiser(z_t, t, cond)
        return noise_pred, eff_p

    @torch.no_grad()
    def ddim_sample(self,
                    efficiency: torch.Tensor,
                    n_steps:    int = DDIM_STEPS) -> torch.Tensor:
        """
        DDIM deterministic sampling (η=0).
        Returns denoised latent z_0 of shape (B, LATENT_DIM).
        """
        B   = efficiency.shape[0]
        z   = torch.randn(B, LATENT_DIM, device=device)
        ab  = alpha_bar.cpu()

        # Evenly spaced timestep schedule for DDIM
        step_idx = torch.linspace(T_STEPS - 1, 0, n_steps).long()

        for i, t_cur in enumerate(step_idx):
            t_prev = step_idx[i + 1] if i + 1 < len(step_idx) else torch.tensor(0)
            t_batch = torch.full((B,), t_cur.item(), device=device, dtype=torch.long)

            noise_pred, _ = self.forward(z, t_batch, efficiency)

            ab_t   = ab[t_cur].to(device)
            ab_p   = ab[t_prev].to(device)
            x0_est = (z - (1 - ab_t).sqrt() * noise_pred) / ab_t.sqrt()
            x0_est = x0_est.clamp(-3, 3)
            z      = ab_p.sqrt() * x0_est + (1 - ab_p).sqrt() * noise_pred

        return z   # (B, LATENT_DIM) — denoised gRNA embedding

    @torch.no_grad()
    def generate_sequences(self,
                           efficiency: float = 0.9,
                           n_samples:  int   = 20) -> list[str]:
        """Generate `n_samples` gRNA strings conditioned on `efficiency`."""
        eff = torch.full((n_samples,), efficiency, device=device)
        z0  = self.ddim_sample(eff)
        return self.seq_head.decode(z0)

# ──────────────────────────────────────────────
# 8. Dataset
# ──────────────────────────────────────────────
class OnTargetDataset(Dataset):
    def __init__(self, path: str):
        raw = np.load(path)
        self.embeddings = torch.from_numpy(raw["embeddings"]).float()
        self.targets    = torch.from_numpy(raw["targets"]).float()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.targets[idx]

# ──────────────────────────────────────────────
# 9. Load data
# ──────────────────────────────────────────────
print(f"\n[Step 1] Loading on-target cache …")
dataset = OnTargetDataset(CACHE_PATH)
print(f"         Samples  : {len(dataset)}")
print(f"         Emb dim  : {dataset.embeddings.shape[1]}")
print(f"         Eff range: [{dataset.targets.min():.3f}, {dataset.targets.max():.3f}]")

n_train = int(len(dataset) * TRAIN_FRAC)
n_val   = len(dataset) - n_train
train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                generator=torch.Generator().manual_seed(SEED))
print(f"         Train : {n_train}   Val : {n_val}")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

# ──────────────────────────────────────────────
# 10. Model, optimiser, scheduler
# ──────────────────────────────────────────────
print(f"\n[Step 2] Building CRISPGen Generator …")
model    = CRISPGenGenerator().to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"         Trainable parameters: {n_params:,}")

optimiser = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimiser, T_max=EPOCHS, eta_min=LR / 100)

# ──────────────────────────────────────────────
# 11. Training loop
# ──────────────────────────────────────────────
print(f"\n[Step 3] Training for {EPOCHS} epochs …\n")

best_val_loss = float("inf")
history       = []

for epoch in range(1, EPOCHS + 1):

    # ── Train ─────────────────────────────────────────────────────────────
    model.train()
    tr_diff = tr_eff = 0.0

    for x0_batch, eff_batch in tqdm(train_loader,
                                     desc=f"Ep {epoch:02d}/{EPOCHS} [train]",
                                     leave=False, dynamic_ncols=True):
        x0_batch  = x0_batch.to(device)
        eff_batch = eff_batch.to(device)

        # Sample random timestep and noise
        t     = torch.randint(0, T_STEPS, (x0_batch.shape[0],), device=device)
        noise = torch.randn_like(x0_batch)
        z_t, true_noise = q_sample(x0_batch, t, noise)

        noise_pred, eff_pred = model(z_t, t, eff_batch)

        diff_loss = F.mse_loss(noise_pred, true_noise)
        eff_loss  = F.mse_loss(eff_pred, eff_batch)
        loss      = diff_loss + EFF_LOSS_W * eff_loss

        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()

        tr_diff += diff_loss.item() * len(x0_batch)
        tr_eff  += eff_loss.item()  * len(x0_batch)

    tr_diff /= n_train
    tr_eff  /= n_train

    # ── Validate ──────────────────────────────────────────────────────────
    model.eval()
    vl_diff = vl_eff = 0.0

    with torch.no_grad():
        for x0_batch, eff_batch in val_loader:
            x0_batch  = x0_batch.to(device)
            eff_batch = eff_batch.to(device)

            t     = torch.randint(0, T_STEPS, (x0_batch.shape[0],), device=device)
            z_t, true_noise = q_sample(x0_batch, t)

            noise_pred, eff_pred = model(z_t, t, eff_batch)
            vl_diff += F.mse_loss(noise_pred, true_noise).item() * len(x0_batch)
            vl_eff  += F.mse_loss(eff_pred, eff_batch).item()    * len(x0_batch)

    vl_diff /= n_val
    vl_eff  /= n_val

    scheduler.step()

    row = dict(epoch=epoch,
               train_diff=round(tr_diff, 6), train_eff=round(tr_eff, 6),
               val_diff=round(vl_diff, 6),   val_eff=round(vl_eff, 6),
               lr=round(scheduler.get_last_lr()[0], 8))
    history.append(row)

    flag = ""
    if vl_diff < best_val_loss:
        best_val_loss = vl_diff
        torch.save(model.state_dict(), CKPT_PATH)
        flag = "  ← best"

    print(f"Ep {epoch:02d}/{EPOCHS}  "
          f"train diff={tr_diff:.5f}  eff={tr_eff:.5f}  |  "
          f"val diff={vl_diff:.5f}  eff={vl_eff:.5f}{flag}")

# ──────────────────────────────────────────────
# 12. Save metrics
# ──────────────────────────────────────────────
with open(METRICS_PATH, "w") as f:
    json.dump({"best_val_diff_loss": round(best_val_loss, 6),
               "total_epochs": EPOCHS,
               "history": history}, f, indent=2)

# ──────────────────────────────────────────────
# 13. Generate sample sequences
# ──────────────────────────────────────────────
print(f"\n[Step 4] Loading best checkpoint and generating sequences …")
model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))
model.eval()

lines = ["# CRISPGen Generated gRNA Sequences",
         "# Format: efficiency_target | sequence",
         ""]
for target_eff in [0.5, 0.7, 0.9]:
    seqs = model.generate_sequences(efficiency=target_eff, n_samples=10)
    lines.append(f"## Target efficiency: {target_eff}")
    for i, s in enumerate(seqs, 1):
        gc = (s.count("G") + s.count("C")) / len(s)
        lines.append(f"  {i:>2}. {s}  [GC={gc:.0%}]")
    lines.append("")

with open(SAMPLES_PATH, "w") as f:
    f.write("\n".join(lines))

print(f"\n{'='*60}")
print(f"  GENERATOR TRAINING COMPLETE")
print(f"{'='*60}")
print(f"  Best val diff loss  : {best_val_loss:.6f}")
print(f"  Checkpoint          : {CKPT_PATH}")
print(f"  Metrics JSON        : {METRICS_PATH}")
print(f"  Generated sequences : {SAMPLES_PATH}")
print(f"\n  Sample gRNAs (efficiency=0.9):")
for seq in seqs[:5]:
    gc = (seq.count("G") + seq.count("C")) / len(seq)
    print(f"    {seq}  GC={gc:.0%}")
print(f"{'='*60}")
