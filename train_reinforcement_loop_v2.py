"""
CRISPGen - Adversarial RL Refinement v2  (dual-critic, no auxiliary collapse)
==============================================================================
Fixes the eff_pred collapse from v1 by replacing the internal auxiliary head
with TWO independent frozen external critics:

  On-Target Critic  (OnTargetCritic)  — MLP trained on X_dnabert.npz
                                         predicts on-target efficiency from
                                         the translated gRNA embedding.
  Off-Target Critic (CrossAttentionDiscriminator) — val PCC 0.8157
                                         predicts off-target cleavage risk.

Reward (per generated gRNA, fully decoupled):
  R = λ₁ · OnTargetCritic(grna_emb)
    − λ₂ · OffTargetCritic(grna_emb, target_emb, mm=0)

  λ₁ = 1.0   (maximise on-target efficiency)
  λ₂ = 2.0   (penalise off-target risk)

Policy gradient:
  REINFORCE + EMA baseline + Gumbel-Softmax (τ=0.5) straight-through.
  Gradients flow:  z0 (detached) → seq_head → Gumbel → translator → critics.

Phase 1 — Train OnTargetCritic on X_dnabert.npz (10 epochs, then freeze).
Phase 2 — RL fine-tuning of Generator + EmbeddingTranslator (20 epochs).

Outputs:
  on_target_critic.pt          — trained on-target critic
  rl_v2_generator.pt           — best RL v2 checkpoint
  rl_v2_metrics.json           — per-epoch metrics
  rl_v2_samples.txt            — 30 final gRNA sequences with dual scores
"""

import os, json, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
# 0. Paths & hyper-parameters
# ─────────────────────────────────────────────────────────────
SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
ONTARGET_CACHE  = os.path.join(SCRIPT_DIR, "X_dnabert.npz")
GEN_CKPT        = os.path.join(SCRIPT_DIR, "generator_base.pt")
DISC_CKPT       = os.path.join(SCRIPT_DIR, "final_biomimetic_discriminator.pt")
CRITIC_CKPT     = os.path.join(SCRIPT_DIR, "on_target_critic.pt")
RL_CKPT         = os.path.join(SCRIPT_DIR, "rl_v2_generator.pt")
METRICS_PATH    = os.path.join(SCRIPT_DIR, "rl_v2_metrics.json")
SAMPLES_PATH    = os.path.join(SCRIPT_DIR, "rl_v2_samples.txt")

# Diffusion schedule (must match generator_base.py)
T_STEPS, BETA_START, BETA_END, DDIM_STEPS = 1000, 1e-4, 0.02, 50

# Model dims
LATENT_DIM   = 768
MODEL_DIM    = 512
N_HEADS      = 8
N_LAYERS     = 6
SEQ_LEN      = 20
VOCAB_SIZE   = 4
CNN_CHANNELS = 256
DISC_HIDDEN  = 512
DISC_DROPOUT = 0.15
DROPOUT_GEN  = 0.1

# Critic hyper-params
CRITIC_HIDDEN    = 512
CRITIC_EPOCHS    = 15
CRITIC_LR        = 1e-3
CRITIC_BATCH     = 256
CRITIC_DROPOUT   = 0.2

# RL hyper-params
LAMBDA_EFF        = 1.0
LAMBDA_OT         = 2.0
GUMBEL_TAU        = 0.5
RL_BATCH          = 128
RL_EPOCHS         = 20
RL_LR             = 3e-5
RL_WEIGHT_DECAY   = 1e-5
TRAIN_FRAC        = 0.85
SEED              = 42
BASELINE_MOMENTUM = 0.95
NUCLEOTIDES       = ["A", "C", "G", "T"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Device] {device}")
if device.type == "cuda":
    print(f"         {torch.cuda.get_device_name(0)}  "
          f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
torch.manual_seed(SEED)
if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

# ─────────────────────────────────────────────────────────────
# 1. DDPM schedule
# ─────────────────────────────────────────────────────────────
betas     = torch.linspace(BETA_START, BETA_END, T_STEPS)
alpha_bar = torch.cumprod(1.0 - betas, dim=0).to(device)

# ─────────────────────────────────────────────────────────────
# 2. On-Target Critic  (trained here, then frozen)
# ─────────────────────────────────────────────────────────────
class OnTargetCritic(nn.Module):
    """
    Predicts on-target efficiency (0-1) from a 768-dim gRNA embedding.
    Trained on X_dnabert.npz; serves as the frozen efficiency judge in RL.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(LATENT_DIM),
            nn.Linear(LATENT_DIM, CRITIC_HIDDEN),
            nn.GELU(),
            nn.Dropout(CRITIC_DROPOUT),
            nn.Linear(CRITIC_HIDDEN, CRITIC_HIDDEN // 2),
            nn.GELU(),
            nn.Dropout(CRITIC_DROPOUT),
            nn.Linear(CRITIC_HIDDEN // 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)   # (B,)

# ─────────────────────────────────────────────────────────────
# 3. Generator classes (identical to generator_base.py)
# ─────────────────────────────────────────────────────────────
class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: int = 10_000):
        super().__init__(); self.dim = dim; self.max_period = max_period
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half  = self.dim // 2
        freqs = torch.exp(-math.log(self.max_period) * torch.arange(half, device=x.device) / half)
        args  = x.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)

class ConditionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.sin_emb = SinusoidalEmbedding(MODEL_DIM)
        self.proj    = nn.Sequential(nn.Linear(MODEL_DIM, LATENT_DIM), nn.SiLU(), nn.Linear(LATENT_DIM, LATENT_DIM))
    def forward(self, e): return self.proj(self.sin_emb(e * 1000))

class DenoisingTransformerDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.t_emb  = SinusoidalEmbedding(MODEL_DIM)
        self.z_proj = nn.Linear(LATENT_DIM, MODEL_DIM)
        self.c_proj = nn.Linear(LATENT_DIM, MODEL_DIM)
        dl = nn.TransformerDecoderLayer(MODEL_DIM, N_HEADS, MODEL_DIM*4,
                                        DROPOUT_GEN, "gelu", batch_first=True, norm_first=True)
        self.decoder  = nn.TransformerDecoder(dl, num_layers=N_LAYERS)
        self.out_proj = nn.Sequential(nn.LayerNorm(MODEL_DIM), nn.Linear(MODEL_DIM, LATENT_DIM))
        self.eff_head = nn.Sequential(nn.Linear(MODEL_DIM, 128), nn.GELU(), nn.Linear(128, 1), nn.Sigmoid())
    def forward(self, zt, t, cond):
        tgt = self.z_proj(zt).unsqueeze(1)
        mem = torch.cat([self.t_emb(t.float()).unsqueeze(1), self.c_proj(cond).unsqueeze(1)], dim=1)
        out = self.decoder(tgt, mem).squeeze(1)
        return self.out_proj(out), self.eff_head(out).squeeze(1)

class SequenceProjectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(LATENT_DIM, 1024), nn.GELU(),
                                  nn.Dropout(DROPOUT_GEN), nn.Linear(1024, SEQ_LEN * VOCAB_SIZE))
    def forward(self, z): return self.net(z).view(-1, SEQ_LEN, VOCAB_SIZE)
    def decode(self, z):
        return ["".join(NUCLEOTIDES[i] for i in row) for row in self.forward(z).argmax(dim=-1).tolist()]

class CRISPGenGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cond_enc = ConditionEncoder()
        self.denoiser = DenoisingTransformerDecoder()
        self.seq_head = SequenceProjectionHead()
    def forward(self, zt, t, efficiency):
        return self.denoiser(zt, t, self.cond_enc(efficiency))
    def ddim_sample(self, efficiency: torch.Tensor, n_steps: int = DDIM_STEPS) -> torch.Tensor:
        B = efficiency.shape[0]; z = torch.randn(B, LATENT_DIM, device=device); ab = alpha_bar.cpu()
        step_idx = torch.linspace(T_STEPS - 1, 0, n_steps).long()
        for i, t_cur in enumerate(step_idx):
            t_prev  = step_idx[i + 1] if i + 1 < len(step_idx) else torch.tensor(0)
            t_batch = torch.full((B,), t_cur.item(), device=device, dtype=torch.long)
            noise_pred, _ = self.forward(z, t_batch, efficiency)
            ab_t = ab[t_cur].to(device); ab_p = ab[t_prev].to(device)
            x0   = ((z - (1 - ab_t).sqrt() * noise_pred) / ab_t.sqrt()).clamp(-3, 3)
            z    = ab_p.sqrt() * x0 + (1 - ab_p).sqrt() * noise_pred
        return z

# ─────────────────────────────────────────────────────────────
# 4. Off-Target Discriminator (identical to train_final_discriminator.py)
# ─────────────────────────────────────────────────────────────
class CrossAttentionDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_g      = nn.LayerNorm(LATENT_DIM); self.ln_o = nn.LayerNorm(LATENT_DIM)
        self.cross_attn = nn.MultiheadAttention(LATENT_DIM, N_HEADS, dropout=DISC_DROPOUT, batch_first=True)
        self.cross_ln   = nn.LayerNorm(LATENT_DIM)
        self.self_attn  = nn.MultiheadAttention(LATENT_DIM, N_HEADS, dropout=DISC_DROPOUT, batch_first=True)
        self.self_ln    = nn.LayerNorm(LATENT_DIM)
        self.cnn  = nn.Sequential(
            nn.Conv1d(LATENT_DIM, CNN_CHANNELS, 3, padding=1), nn.GELU(),
            nn.Conv1d(CNN_CHANNELS, CNN_CHANNELS, 1), nn.GELU(), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(
            nn.Linear(CNN_CHANNELS + 1, DISC_HIDDEN), nn.GELU(), nn.Dropout(DISC_DROPOUT),
            nn.Linear(DISC_HIDDEN, DISC_HIDDEN // 2), nn.GELU(), nn.Dropout(DISC_DROPOUT),
            nn.Linear(DISC_HIDDEN // 2, 1), nn.Sigmoid())
    def forward(self, g, o, mm):
        g = self.ln_g(g).unsqueeze(1); o = self.ln_o(o).unsqueeze(1)
        ca, _ = self.cross_attn(g, o, o); g = self.cross_ln(g + ca)
        pair  = torch.cat([g, o], dim=1); sa, _ = self.self_attn(pair, pair, pair)
        pair  = self.self_ln(pair + sa)
        x = self.cnn(pair.transpose(1, 2)).squeeze(-1)
        return self.head(torch.cat([x, mm.unsqueeze(1)], dim=1)).squeeze(1)

# ─────────────────────────────────────────────────────────────
# 5. Embedding Translator  (same as v1)
# ─────────────────────────────────────────────────────────────
class EmbeddingTranslator(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_proj = nn.Linear(VOCAB_SIZE, MODEL_DIM)
        el = nn.TransformerEncoderLayer(MODEL_DIM, 8, MODEL_DIM * 2, 0.1,
                                        "gelu", batch_first=True, norm_first=True)
        self.encoder  = nn.TransformerEncoder(el, num_layers=3)
        self.out_proj = nn.Sequential(nn.LayerNorm(MODEL_DIM), nn.Linear(MODEL_DIM, LATENT_DIM))
    def forward(self, oh: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.encoder(self.token_proj(oh)).mean(dim=1))

# ─────────────────────────────────────────────────────────────
# 6. Load on-target data
# ─────────────────────────────────────────────────────────────
print(f"\n[Step 1] Loading on-target cache …")
raw      = np.load(ONTARGET_CACHE)
emb_all  = torch.from_numpy(raw["embeddings"]).float()
tgt_all  = torch.from_numpy(raw["targets"]).float()
print(f"         Samples={len(tgt_all)}  eff range=[{tgt_all.min():.3f}, {tgt_all.max():.3f}]")

n_train  = int(len(tgt_all) * TRAIN_FRAC); n_val = len(tgt_all) - n_train
full_ds  = TensorDataset(emb_all, tgt_all)
train_ds, val_ds = random_split(full_ds, [n_train, n_val],
                                generator=torch.Generator().manual_seed(SEED))

critic_train_loader = DataLoader(train_ds, batch_size=CRITIC_BATCH, shuffle=True,
                                  num_workers=2, pin_memory=True)
critic_val_loader   = DataLoader(val_ds,   batch_size=CRITIC_BATCH, shuffle=False,
                                  num_workers=2, pin_memory=True)
rl_train_loader     = DataLoader(train_ds, batch_size=RL_BATCH, shuffle=True,
                                  num_workers=2, pin_memory=True)

# ─────────────────────────────────────────────────────────────
# 7. Phase 1 — Train / load On-Target Critic
# ─────────────────────────────────────────────────────────────
critic = OnTargetCritic().to(device)

if os.path.exists(CRITIC_CKPT):
    print(f"\n[Phase 1] Loading existing OnTargetCritic from {CRITIC_CKPT} …")
    critic.load_state_dict(torch.load(CRITIC_CKPT, map_location=device, weights_only=True))
else:
    print(f"\n[Phase 1] Training OnTargetCritic for {CRITIC_EPOCHS} epochs …")
    c_opt  = AdamW(critic.parameters(), lr=CRITIC_LR, weight_decay=1e-4)
    c_sch  = CosineAnnealingLR(c_opt, T_max=CRITIC_EPOCHS, eta_min=CRITIC_LR / 50)
    best_val_mse = float("inf")

    for ep in range(1, CRITIC_EPOCHS + 1):
        critic.train()
        tr_loss = 0.0
        for emb, tgt in tqdm(critic_train_loader, desc=f"  Critic Ep {ep:02d}/{CRITIC_EPOCHS}", leave=False):
            emb, tgt = emb.to(device), tgt.to(device)
            pred = critic(emb)
            loss = F.mse_loss(pred, tgt)
            c_opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            c_opt.step()
            tr_loss += loss.item() * len(tgt)
        tr_loss /= n_train

        critic.eval()
        vl_loss = 0.0; vl_preds, vl_trues = [], []
        with torch.no_grad():
            for emb, tgt in critic_val_loader:
                emb, tgt = emb.to(device), tgt.to(device)
                pred = critic(emb)
                vl_loss += F.mse_loss(pred, tgt).item() * len(tgt)
                vl_preds.append(pred.cpu()); vl_trues.append(tgt.cpu())
        vl_loss /= n_val
        vl_pred = torch.cat(vl_preds); vl_true = torch.cat(vl_trues)
        vp = vl_pred - vl_pred.mean(); vt = vl_true - vl_true.mean()
        pcc = ((vp * vt).sum() / (vp.norm() * vt.norm() + 1e-8)).item()
        c_sch.step()
        flag = ""
        if vl_loss < best_val_mse:
            best_val_mse = vl_loss
            torch.save(critic.state_dict(), CRITIC_CKPT)
            flag = "  ← best"
        print(f"  Critic Ep {ep:02d}/{CRITIC_EPOCHS}  train_mse={tr_loss:.5f}  val_mse={vl_loss:.5f}  val_PCC={pcc:.4f}{flag}")

    critic.load_state_dict(torch.load(CRITIC_CKPT, map_location=device, weights_only=True))
    print(f"  OnTargetCritic saved → {CRITIC_CKPT}")

# Freeze critic
for p in critic.parameters():
    p.requires_grad = False
critic.eval()
print(f"  OnTargetCritic frozen. Params: {sum(p.numel() for p in critic.parameters()):,}")

# ─────────────────────────────────────────────────────────────
# 8. Load frozen Off-Target Discriminator
# ─────────────────────────────────────────────────────────────
print(f"\n[Step 2] Loading frozen Off-Target Discriminator …")
discriminator = CrossAttentionDiscriminator().to(device)
discriminator.load_state_dict(torch.load(DISC_CKPT, map_location=device, weights_only=True))
for p in discriminator.parameters():
    p.requires_grad = False
discriminator.eval()
print(f"  Discriminator frozen. Params: {sum(p.numel() for p in discriminator.parameters()):,}")

# ─────────────────────────────────────────────────────────────
# 9. Load Generator (trainable) + EmbeddingTranslator (trainable)
# ─────────────────────────────────────────────────────────────
print(f"\n[Step 3] Loading Generator …")
generator = CRISPGenGenerator().to(device)
generator.load_state_dict(torch.load(GEN_CKPT, map_location=device, weights_only=True))
print(f"  Generator params: {sum(p.numel() for p in generator.parameters() if p.requires_grad):,}")

translator = EmbeddingTranslator().to(device)
print(f"  Translator params: {sum(p.numel() for p in translator.parameters() if p.requires_grad):,}")

optimiser = AdamW(
    list(generator.parameters()) + list(translator.parameters()),
    lr=RL_LR, weight_decay=RL_WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimiser, T_max=RL_EPOCHS, eta_min=RL_LR / 50)

# ─────────────────────────────────────────────────────────────
# 10. Pre-RL baseline measurement
# ─────────────────────────────────────────────────────────────
def evaluate_dual(gen, trans, loader, n_batches=None):
    """Returns (mean_eff, mean_disc, mean_reward) over loader."""
    eff_scores, disc_scores = [], []
    gen.eval(); trans.eval()
    with torch.no_grad():
        for i, (target_emb, eff_tgt) in enumerate(loader):
            if n_batches and i >= n_batches:
                break
            target_emb = target_emb.to(device)
            eff_cond   = torch.full((target_emb.shape[0],), 0.9, device=device)
            z0    = gen.ddim_sample(eff_cond)
            oh    = F.softmax(gen.seq_head(z0) / GUMBEL_TAU, dim=-1)
            ge    = trans(oh)
            mm    = torch.zeros(ge.shape[0], device=device)
            e_sc  = critic(ge)
            d_sc  = discriminator(ge, target_emb, mm)
            eff_scores.append(e_sc.cpu()); disc_scores.append(d_sc.cpu())
    e = torch.cat(eff_scores); d = torch.cat(disc_scores)
    r = LAMBDA_EFF * e - LAMBDA_OT * d
    return e.mean().item(), d.mean().item(), r.mean().item()

print(f"\n[Step 4] Pre-RL baseline (8 val batches) …")
pre_eff, pre_disc, pre_reward = evaluate_dual(generator, translator, critic_val_loader, n_batches=8)
print(f"  Pre-RL  → eff={pre_eff:.4f}  disc={pre_disc:.4f}  reward={pre_reward:.4f}")

# ─────────────────────────────────────────────────────────────
# 11. Phase 2 — RL training loop
# ─────────────────────────────────────────────────────────────
print(f"\n[Phase 2] RL v2 training for {RL_EPOCHS} epochs …\n")

best_reward  = -float("inf")
baseline     = pre_reward
history      = []

for epoch in range(1, RL_EPOCHS + 1):
    generator.train(); translator.train()
    ep_eff = []; ep_disc = []; ep_rew = []; ep_loss = 0.0; n_batch = 0

    for target_emb, eff_tgt in tqdm(rl_train_loader,
                                     desc=f"Ep {epoch:02d}/{RL_EPOCHS} [RL-v2]",
                                     leave=False, dynamic_ncols=True):
        target_emb = target_emb.to(device)
        # Condition on the dataset's own target efficiency for diversity
        eff_cond = eff_tgt.to(device)

        # Sample z0 without gradients; gradient path is seq_head → translator → critics
        with torch.no_grad():
            z0 = generator.ddim_sample(eff_cond)
        z0 = z0.detach()

        # Differentiable path
        logits   = generator.seq_head(z0)                          # (B,20,4)
        soft_oh  = F.gumbel_softmax(logits, tau=GUMBEL_TAU, hard=False, dim=-1)
        grna_emb = translator(soft_oh)                             # (B,768)

        # Dual-critic reward (fully external — no collapsed auxiliary head)
        mm_zeros = torch.zeros(grna_emb.shape[0], device=device)
        eff_score  = critic(grna_emb)                              # (B,) — frozen
        disc_score = discriminator(grna_emb, target_emb, mm_zeros) # (B,) — frozen

        reward    = LAMBDA_EFF * eff_score - LAMBDA_OT * disc_score  # (B,)
        mean_r    = reward.mean().item()

        # REINFORCE with EMA baseline
        baseline  = BASELINE_MOMENTUM * baseline + (1 - BASELINE_MOMENTUM) * mean_r
        advantage = reward - baseline                               # (B,)

        rl_loss   = -(advantage.detach() * reward).mean()

        optimiser.zero_grad()
        rl_loss.backward()
        nn.utils.clip_grad_norm_(
            list(generator.parameters()) + list(translator.parameters()), 1.0)
        optimiser.step()

        ep_eff.append(eff_score.detach().mean().item())
        ep_disc.append(disc_score.detach().mean().item())
        ep_rew.append(mean_r)
        ep_loss += rl_loss.item(); n_batch += 1

    scheduler.step()

    mean_eff  = float(np.mean(ep_eff))
    mean_disc = float(np.mean(ep_disc))
    mean_rew  = float(np.mean(ep_rew))
    mean_loss = ep_loss / n_batch

    flag = ""
    if mean_rew > best_reward:
        best_reward = mean_rew
        torch.save({"generator": generator.state_dict(),
                    "translator": translator.state_dict()}, RL_CKPT)
        flag = "  ← best"

    row = dict(epoch=epoch, eff=round(mean_eff, 4), disc=round(mean_disc, 4),
               reward=round(mean_rew, 4), loss=round(mean_loss, 6),
               lr=round(scheduler.get_last_lr()[0], 8))
    history.append(row)

    print(f"Ep {epoch:02d}/{RL_EPOCHS}  "
          f"eff={mean_eff:.4f}  disc={mean_disc:.4f}  "
          f"reward={mean_rew:.4f}  loss={mean_loss:.5f}{flag}")

# ─────────────────────────────────────────────────────────────
# 12. Post-RL evaluation
# ─────────────────────────────────────────────────────────────
print(f"\n[Step 5] Loading best RL v2 checkpoint …")
ckpt = torch.load(RL_CKPT, map_location=device, weights_only=True)
generator.load_state_dict(ckpt["generator"])
translator.load_state_dict(ckpt["translator"])

post_eff, post_disc, post_reward = evaluate_dual(generator, translator, critic_val_loader, n_batches=8)

eff_delta  = post_eff  - pre_eff
disc_delta = pre_disc  - post_disc   # positive = improvement (lower is better)
rew_delta  = post_reward - pre_reward

print(f"\n  {'Metric':<20} {'Pre-RL':>8}  {'Post-RL':>8}  {'Change':>8}")
print(f"  {'-'*48}")
print(f"  {'On-target eff':<20} {pre_eff:>8.4f}  {post_eff:>8.4f}  {eff_delta:>+8.4f}")
print(f"  {'Off-target disc':<20} {pre_disc:>8.4f}  {post_disc:>8.4f}  {-disc_delta:>+8.4f}")
print(f"  {'Reward':<20} {pre_reward:>8.4f}  {post_reward:>8.4f}  {rew_delta:>+8.4f}")

# ─────────────────────────────────────────────────────────────
# 13. Generate final sequences
# ─────────────────────────────────────────────────────────────
print(f"\n[Step 6] Generating RL v2-optimised sequences …")

generator.eval(); translator.eval()
ref_emb = emb_all[:10].to(device)

lines = [
    "# CRISPGen RL v2 — Dual-Critic Optimised gRNA Sequences",
    f"# Pre-RL  : eff={pre_eff:.4f}  disc={pre_disc:.4f}  reward={pre_reward:.4f}",
    f"# Post-RL : eff={post_eff:.4f}  disc={post_disc:.4f}  reward={post_reward:.4f}",
    f"# Delta   : Δeff={eff_delta:+.4f}  Δdisc(lower=better)={disc_delta:+.4f}",
    "",
]

with torch.no_grad():
    for target_eff, label in [(0.5, "Low (0.5)"), (0.7, "Medium (0.7)"), (0.9, "High (0.9)")]:
        n  = 10
        eff_t = torch.full((n,), target_eff, device=device)
        z0    = generator.ddim_sample(eff_t)
        seqs  = generator.seq_head.decode(z0)
        oh    = F.softmax(generator.seq_head(z0) / GUMBEL_TAU, dim=-1)
        ge    = translator(oh)
        mm    = torch.zeros(n, device=device)
        e_sc  = critic(ge).cpu().tolist()
        d_sc  = discriminator(ge, ref_emb, mm).cpu().tolist()
        r_sc  = [LAMBDA_EFF * e - LAMBDA_OT * d for e, d in zip(e_sc, d_sc)]

        lines.append(f"## Target efficiency: {label}")
        for i, (seq, e, d, r) in enumerate(zip(seqs, e_sc, d_sc, r_sc), 1):
            gc = (seq.count("G") + seq.count("C")) / len(seq)
            lines.append(f"  {i:>2}. {seq}  [GC={gc:.0%}  eff={e:.4f}  disc={d:.4f}  R={r:.4f}]")
        lines.append("")

with open(SAMPLES_PATH, "w") as f:
    f.write("\n".join(lines))

# ─────────────────────────────────────────────────────────────
# 14. Save metrics
# ─────────────────────────────────────────────────────────────
metrics = {
    "pre_rl":  {"eff": round(pre_eff, 4),  "disc": round(pre_disc, 4),  "reward": round(pre_reward, 4)},
    "post_rl": {"eff": round(post_eff, 4), "disc": round(post_disc, 4), "reward": round(post_reward, 4)},
    "delta":   {"eff": round(eff_delta, 4), "disc_reduction": round(disc_delta, 4), "reward": round(rew_delta, 4)},
    "best_reward": round(best_reward, 4),
    "total_epochs": RL_EPOCHS,
    "critic_epochs": CRITIC_EPOCHS,
    "history": history,
}
with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n{'='*65}")
print(f"  RL v2 COMPLETE")
print(f"{'='*65}")
print(f"  On-target eff : {pre_eff:.4f} → {post_eff:.4f}  ({eff_delta:+.4f})")
print(f"  Off-target disc: {pre_disc:.4f} → {post_disc:.4f}  ({-disc_delta:+.4f})")
print(f"  Best reward   : {best_reward:.4f}")
print(f"  Checkpoint    : {RL_CKPT}")
print(f"  Metrics       : {METRICS_PATH}")
print(f"  Sequences     : {SAMPLES_PATH}")
print(f"{'='*65}")
print(f"\n  Top-5 RL v2 sequences (eff=0.9):")
for line in lines:
    if "eff=0.9" in line or (line.startswith("  ") and "[GC=" in line and "## Target" not in line):
        if "High" in line or (line.startswith("  ") and len(lines) > 0):
            pass
# Re-print cleanly
with open(SAMPLES_PATH) as f:
    content = f.read()
high_block = content.split("## Target efficiency: High")[1].split("##")[0].strip().split("\n")
for l in high_block[:5]:
    print(f"  {l.strip()}")
