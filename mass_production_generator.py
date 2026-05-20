"""
CRISPGen Mass Production Generator
===================================
Synthesises a large pool of novel sgRNA sequences using the trained
Dual-Critic RL v2 generator, with:

  • Batched generation with periodic CSV checkpointing
  • tqdm progress bar with live eff / disc score display
  • Graceful Ctrl-C handler — never loses data

Usage
-----
    python mass_production_generator.py [--total 20000] [--batch 256]
                                        [--target-eff 0.9] [--save-every 5]
                                        [--out report/CRISPGen_Mass_Pool.csv]

Output columns
--------------
    id, seq, gc, eff, disc, reward
"""

import argparse
import csv
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── optional tqdm (fail gracefully if missing) ────────────────────────────────
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("[WARN] tqdm not installed — plain progress output will be used.")
    print("       Install with:  pip install tqdm")

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG  (must mirror train_reinforcement_loop_v2.py)
# ══════════════════════════════════════════════════════════════════════════════
T_STEPS, BETA_START, BETA_END, DDIM_STEPS = 1000, 1e-4, 0.02, 50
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
CRITIC_HIDDEN   = 512
CRITIC_DROPOUT  = 0.2
LAMBDA_EFF      = 1.0
LAMBDA_OT       = 2.0
GUMBEL_TAU      = 0.5
NUCLEOTIDES     = ["A", "C", "G", "T"]

# Checkpoint paths
NOTEBOOK_DIR    = Path(__file__).parent
GENERATOR_CKPT  = NOTEBOOK_DIR / "rl_v2_generator.pt"
CRITIC_CKPT     = NOTEBOOK_DIR / "on_target_critic.pt"
DISC_CKPT       = NOTEBOOK_DIR / "final_biomimetic_discriminator.pt"
ONTARGET_CACHE  = NOTEBOOK_DIR / "X_dnabert.npz"
DEFAULT_OUT     = NOTEBOOK_DIR / "report" / "CRISPGen_Mass_Pool.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ══════════════════════════════════════════════════════════════════════════════
#  MODEL DEFINITIONS  — reverse-engineered from checkpoint state_dict shapes
# ══════════════════════════════════════════════════════════════════════════════

class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: int = 10_000):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) *
                          torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        args = x[:, None].float() * self.freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ConditionEncoder(nn.Module):
    """
    Checkpoint shapes:
      proj.0.weight (768, 512) → Linear(MODEL_DIM=512, 768)
      proj.2.weight (768, 768) → Linear(768, 768)
    Output dim = LATENT_DIM = 768
    """
    def __init__(self):
        super().__init__()
        self.sin_emb = SinusoidalEmbedding(MODEL_DIM)          # 512-dim
        self.proj    = nn.Sequential(
            nn.Linear(MODEL_DIM, LATENT_DIM),                   # 512→768
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM))                  # 768→768

    def forward(self, e):
        return self.proj(self.sin_emb(e * 1000))


class DenoisingTransformerDecoder(nn.Module):
    """
    Checkpoint keys:
      z_proj   (512, 768)  — projects noisy latent 768→512
      c_proj   (512, 768)  — projects conditioning 768→512
      decoder  — nn.TransformerDecoder (6 layers, d_model=512, 8 heads, ff=2048)
      out_proj — LayerNorm(512) + Linear(512→768)
      eff_head — Linear(512,128) + GELU + Linear(128,1) [auxiliary, ignored at inference]
    """
    def __init__(self):
        super().__init__()
        self.z_proj  = nn.Linear(LATENT_DIM, MODEL_DIM)         # 768→512
        self.c_proj  = nn.Linear(LATENT_DIM, MODEL_DIM)         # 768→512
        dec_layer    = nn.TransformerDecoderLayer(
            MODEL_DIM, N_HEADS, MODEL_DIM * 4,
            DROPOUT_GEN, "gelu", batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=N_LAYERS)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(MODEL_DIM),
            nn.Linear(MODEL_DIM, LATENT_DIM))                   # 512→768
        self.eff_head = nn.Sequential(
            nn.Linear(MODEL_DIM, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, zt: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        tgt = self.z_proj(zt).unsqueeze(1)                      # (B,1,512)
        mem = self.c_proj(cond).unsqueeze(1)                    # (B,1,512)
        out = self.decoder(tgt, mem).squeeze(1)                 # (B,512)
        return self.out_proj(out)                               # (B,768)


class SequenceProjectionHead(nn.Module):
    """
    Checkpoint shapes:
      net.0.weight (1024, 768) → Linear(LATENT_DIM, 1024)
      net.3.weight (80,  1024) → Linear(1024, SEQ_LEN*VOCAB_SIZE=80)
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, SEQ_LEN * VOCAB_SIZE))              # 1024→80

    def forward(self, z):
        return self.net(z).view(-1, SEQ_LEN, VOCAB_SIZE)

    def decode(self, z):
        return ["".join(NUCLEOTIDES[i] for i in row)
                for row in self.forward(z).argmax(dim=-1).tolist()]


class CRISPGenGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cond_enc = ConditionEncoder()
        self.denoiser = DenoisingTransformerDecoder()
        self.seq_head = SequenceProjectionHead()

    def _eps(self, zt: torch.Tensor, efficiency: torch.Tensor) -> torch.Tensor:
        cond = self.cond_enc(efficiency)                        # (B,768)
        return self.denoiser(zt, cond)                          # (B,768)

    def ddim_sample(self, efficiency: torch.Tensor,
                    n_steps: int = DDIM_STEPS) -> torch.Tensor:
        betas     = torch.linspace(BETA_START, BETA_END, T_STEPS, device=device)
        alpha_bar = torch.cumprod(1.0 - betas, dim=0)
        idx       = torch.linspace(T_STEPS - 1, 0, n_steps, dtype=torch.long)
        ab        = alpha_bar[idx]
        ab_prev   = torch.cat([alpha_bar[idx[1:]],
                               torch.tensor([1.0], device=device)])
        n  = efficiency.shape[0]
        zt = torch.randn(n, LATENT_DIM, device=device)
        with torch.no_grad():
            for i in range(n_steps):
                eps_pred = self._eps(zt, efficiency)
                z0_pred  = (zt - (1 - ab[i]).sqrt() * eps_pred) / ab[i].sqrt().clamp(min=1e-8)
                zt       = ab_prev[i].sqrt() * z0_pred + (1 - ab_prev[i]).sqrt() * eps_pred
        return zt


class OnTargetCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(LATENT_DIM),
            nn.Linear(LATENT_DIM, CRITIC_HIDDEN), nn.GELU(), nn.Dropout(CRITIC_DROPOUT),
            nn.Linear(CRITIC_HIDDEN, CRITIC_HIDDEN // 2), nn.GELU(), nn.Dropout(CRITIC_DROPOUT),
            nn.Linear(CRITIC_HIDDEN // 2, CRITIC_HIDDEN // 4), nn.GELU(),
            nn.Linear(CRITIC_HIDDEN // 4, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CrossAttentionDiscriminator(nn.Module):
    """
    Reverse-engineered from final_biomimetic_discriminator.pt:
      ln_g / ln_o          — LayerNorm on guide / off-target inputs
      cross_attn           — MHA(768, 768→768)  query=g, kv=o
      cross_ln             — post-cross-attn LayerNorm
      self_attn            — MHA(768, 768→768)
      self_ln              — post-self-attn LayerNorm
      cnn.0  Conv1d(768→256, k=3)  cnn.2  Conv1d(256→256, k=1)
      head   Linear(257,512) → GELU → Dropout → Linear(512,256) → GELU → Dropout → Linear(256,1) → Sigmoid
    """
    def __init__(self):
        super().__init__()
        self.ln_g      = nn.LayerNorm(LATENT_DIM)
        self.ln_o      = nn.LayerNorm(LATENT_DIM)
        self.cross_attn = nn.MultiheadAttention(LATENT_DIM, 4, batch_first=True,
                                                dropout=DISC_DROPOUT)
        self.cross_ln  = nn.LayerNorm(LATENT_DIM)
        self.self_attn  = nn.MultiheadAttention(LATENT_DIM, 4, batch_first=True,
                                                dropout=DISC_DROPOUT)
        self.self_ln   = nn.LayerNorm(LATENT_DIM)
        self.cnn       = nn.Sequential(
            nn.Conv1d(LATENT_DIM, CNN_CHANNELS, 3, padding=1), nn.ReLU(),
            nn.Conv1d(CNN_CHANNELS, CNN_CHANNELS, 1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        # head input: CNN_CHANNELS(256) + 1(mismatch scalar) = 257
        self.head = nn.Sequential(
            nn.Linear(CNN_CHANNELS + 1, DISC_HIDDEN), nn.GELU(),
            nn.Dropout(DISC_DROPOUT),
            nn.Linear(DISC_HIDDEN, CNN_CHANNELS), nn.GELU(),
            nn.Dropout(DISC_DROPOUT),
            nn.Linear(CNN_CHANNELS, 1), nn.Sigmoid())

    def forward(self, g, o, mm):
        g3 = self.ln_g(g).unsqueeze(1)
        o3 = self.ln_o(o).unsqueeze(1)
        a, _ = self.cross_attn(g3, o3, o3)
        a  = self.cross_ln(a)
        s, _ = self.self_attn(a, a, a)
        s  = self.self_ln(s)
        c  = self.cnn(s.transpose(1, 2)).squeeze(-1)
        return self.head(torch.cat([c, mm.unsqueeze(-1)], dim=-1)).squeeze(-1)


class EmbeddingTranslator(nn.Module):
    """
    Checkpoint shapes:
      token_proj (512, 4)      → Linear(4, 512)
      encoder    3-layer TransformerEncoder, d_model=512, 8 heads, ff=1024
      out_proj   LayerNorm(512) + Linear(512, 768)
    """
    def __init__(self):
        super().__init__()
        self.token_proj = nn.Linear(VOCAB_SIZE, MODEL_DIM)      # 4→512
        el = nn.TransformerEncoderLayer(
            MODEL_DIM, N_HEADS, MODEL_DIM * 2, 0.1,
            "gelu", batch_first=True)
        self.encoder  = nn.TransformerEncoder(el, num_layers=3)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(MODEL_DIM),
            nn.Linear(MODEL_DIM, LATENT_DIM))                   # 512→768

    def forward(self, oh: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.encoder(self.token_proj(oh)).mean(dim=1))


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def load_models():
    """Load and freeze all model components."""
    print(f"[Device] {device}" +
          (f"  —  {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))

    generator  = CRISPGenGenerator().to(device)
    translator = EmbeddingTranslator().to(device)

    ckpt = torch.load(GENERATOR_CKPT, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "generator" in ckpt:
        # strict=False: sinusoidal freqs buffer recomputed from formula, not stored
        missing, unexpected = generator.load_state_dict(ckpt["generator"], strict=False)
        if any(k != "cond_enc.sin_emb.freqs" for k in missing):
            raise RuntimeError(f"Unexpected missing keys: {missing}")
        translator.load_state_dict(ckpt["translator"])
    else:
        generator.load_state_dict(ckpt, strict=False)
    generator.eval();  translator.eval()

    critic = OnTargetCritic().to(device)
    critic.load_state_dict(
        torch.load(CRITIC_CKPT, map_location=device, weights_only=False))
    critic.eval()

    discriminator = CrossAttentionDiscriminator().to(device)
    disc_ckpt = torch.load(DISC_CKPT, map_location=device, weights_only=False)
    disc_state = disc_ckpt.get("model_state_dict", disc_ckpt)
    discriminator.load_state_dict(disc_state)
    discriminator.eval()

    # Reference embedding for discriminator (mean of on-target corpus)
    raw     = np.load(ONTARGET_CACHE)
    ref_emb = torch.from_numpy(raw["embeddings"]).float().mean(0, keepdim=True).to(device)

    for m in (generator, translator, critic, discriminator):
        for p in m.parameters():
            p.requires_grad_(False)

    print(f"[Models] Loaded  generator={GENERATOR_CKPT.name}"
          f"  critic={CRITIC_CKPT.name}  disc={DISC_CKPT.name}")
    return generator, translator, critic, discriminator, ref_emb


def gc_content(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq)


def open_csv(path: Path, resume: bool) -> tuple[csv.DictWriter, object, int]:
    """Open the output CSV, return (writer, file_handle, rows_already_saved)."""
    fieldnames = ["id", "seq", "gc", "eff", "disc", "reward"]
    existing   = 0
    if resume and path.exists():
        with open(path, newline="") as f:
            existing = sum(1 for _ in csv.DictReader(f))
        fh     = open(path, "a", newline="")
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        print(f"[Resume] {existing:,} sequences already in {path.name} — appending.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh     = open(path, "w", newline="")
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
    return writer, fh, existing


def flush_batch(writer, fh, batch: list[dict], total_saved: int) -> int:
    """Write a pending batch to CSV and flush; return updated total."""
    writer.writerows(batch)
    fh.flush()
    return total_saved + len(batch)


# ══════════════════════════════════════════════════════════════════════════════
#  GENERATION LOOP
# ══════════════════════════════════════════════════════════════════════════════

def run(args):
    generator, translator, critic, discriminator, ref_emb = load_models()

    out_path  = Path(args.out)
    writer, fh, already_saved = open_csv(out_path, resume=args.resume)
    target    = args.total - already_saved          # sequences still needed
    if target <= 0:
        print(f"[Done] Target of {args.total:,} already reached in {out_path}.")
        fh.close();  return

    n_batches    = math.ceil(target / args.batch)
    total_saved  = already_saved
    pending      = []                               # buffer between checkpoints
    interrupted  = False

    # ── graceful Ctrl-C handler ───────────────────────────────────────────────
    def _handle_interrupt(sig, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT,  _handle_interrupt)
    signal.signal(signal.SIGTERM, _handle_interrupt)

    # ── progress bar ──────────────────────────────────────────────────────────
    desc_fmt = "eff={eff:.4f} disc={disc:.4f} R={r:.4f}"
    pbar = (tqdm(total=target, unit="seq", dynamic_ncols=True,
                 bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} "
                            "[{elapsed}<{remaining}, {rate_fmt}]  {postfix}")
            if HAS_TQDM else None)

    print(f"\n[Run] Generating {target:,} sequences  "
          f"(batch={args.batch}, target_eff={args.target_eff:.2f}, "
          f"save_every={args.save_every} batches)")
    print(f"[Out] {out_path}\n")

    t_start       = time.time()
    seqs_this_run = 0
    start_id      = total_saved + 1

    try:
        for batch_idx in range(n_batches):
            if interrupted:
                break

            # How many to generate in this batch
            remaining_needed = target - seqs_this_run
            bs = min(args.batch, remaining_needed)

            eff_cond = torch.full((bs,), args.target_eff, device=device)

            with torch.no_grad():
                z0      = generator.ddim_sample(eff_cond)
                logits  = generator.seq_head(z0)
                soft_oh = F.softmax(logits / GUMBEL_TAU, dim=-1)
                g_emb   = translator(soft_oh)
                mm_zero = torch.zeros(bs, device=device)
                ref_exp = ref_emb.expand(bs, -1)

                eff_scores  = critic(g_emb).cpu().tolist()
                disc_scores = discriminator(g_emb, ref_exp, mm_zero).cpu().tolist()
                seqs        = generator.seq_head.decode(z0)

            batch_rows = []
            for i, (seq, eff, disc) in enumerate(zip(seqs, eff_scores, disc_scores)):
                reward = LAMBDA_EFF * eff - LAMBDA_OT * disc
                batch_rows.append({
                    "id":     f"CRISPGen_MP_{start_id + seqs_this_run + i:06d}",
                    "seq":    seq,
                    "gc":     f"{gc_content(seq):.4f}",
                    "eff":    f"{eff:.6f}",
                    "disc":   f"{disc:.6f}",
                    "reward": f"{reward:.6f}",
                })

            pending.extend(batch_rows)
            seqs_this_run += len(batch_rows)

            # ── live stats for progress display ───────────────────────────────
            avg_eff  = sum(float(r["eff"])  for r in batch_rows) / len(batch_rows)
            avg_disc = sum(float(r["disc"]) for r in batch_rows) / len(batch_rows)
            avg_r    = sum(float(r["reward"]) for r in batch_rows) / len(batch_rows)

            if pbar:
                pbar.set_postfix_str(desc_fmt.format(eff=avg_eff,
                                                     disc=avg_disc, r=avg_r))
                pbar.update(len(batch_rows))
            else:
                elapsed = time.time() - t_start
                rate    = seqs_this_run / elapsed if elapsed > 0 else 0
                pct     = seqs_this_run / target * 100
                eta     = (target - seqs_this_run) / rate if rate > 0 else float("inf")
                print(f"  [{pct:5.1f}%] batch {batch_idx+1}/{n_batches}  "
                      f"saved={total_saved+len(pending):,}  "
                      f"speed={rate:.1f} seq/s  ETA={eta:.0f}s  "
                      f"eff={avg_eff:.4f}  disc={avg_disc:.4f}  R={avg_r:.4f}")

            # ── periodic checkpoint ───────────────────────────────────────────
            if (batch_idx + 1) % args.save_every == 0 or seqs_this_run >= target:
                total_saved = flush_batch(writer, fh, pending, total_saved)
                pending.clear()
                if pbar:
                    pbar.set_description(f"✓ saved {total_saved:,}")

    except Exception as exc:
        print(f"\n[ERROR] Unexpected exception: {exc}")
        raise

    finally:
        # ── always save whatever is still pending ─────────────────────────────
        if pending:
            total_saved = flush_batch(writer, fh, pending, total_saved)
            pending.clear()

        fh.close()
        if pbar:
            pbar.close()

        elapsed = time.time() - t_start
        status  = "INTERRUPTED" if interrupted else "COMPLETE"
        print(f"\n{'='*60}")
        print(f"  Status          : {status}")
        print(f"  Sequences saved : {total_saved:,}  (target {args.total:,})")
        print(f"  Wall time       : {elapsed:.1f} s  "
              f"({total_saved/elapsed:.1f} seq/s average)")
        print(f"  Output file     : {out_path}")
        print(f"{'='*60}\n")

        if interrupted:
            print("[Safe exit] Ctrl-C caught — all generated data has been saved.")
            sys.exit(0)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="CRISPGen mass-production gRNA generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--total",      type=int,   default=20_000,
                   help="Total sequences to synthesise")
    p.add_argument("--batch",      type=int,   default=256,
                   help="Mini-batch size per DDIM call")
    p.add_argument("--target-eff", type=float, default=0.9,
                   help="Efficiency conditioning value [0, 1]")
    p.add_argument("--save-every", type=int,   default=5,
                   help="Checkpoint to CSV every N batches")
    p.add_argument("--out",        type=str,   default=str(DEFAULT_OUT),
                   help="Output CSV path")
    p.add_argument("--resume",     action="store_true",
                   help="Append to existing CSV instead of overwriting")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
