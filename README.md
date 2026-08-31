# CRISPGen — Deep Generative Framework for Optimal CRISPR/Cas9 Guide RNA Design

<p align="center">
  <img src="assets/fig9_system_architecture.png" alt="CRISPGen System Architecture" width="900"/>
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.compbiolchem.2026.109328"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.compbiolchem.2026.109328-blue.svg" alt="Article DOI"/></a>
  <a href="https://doi.org/10.1016/j.compbiolchem.2026.109328"><img src="https://img.shields.io/badge/Published-Comput.%20Biol.%20Chem.%202026-b31b1b.svg" alt="Published in Computational Biology and Chemistry"/></a>
  <a href="https://github.com/malekpouri/CRISPGen/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"/></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.1+"/></a>
  <a href="https://huggingface.co/zhihan1996/DNABERT-2-117M"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-DNABERT--2-yellow" alt="DNABERT-2"/></a>
  <img src="https://img.shields.io/badge/CRISPR-Cas9-brightgreen" alt="CRISPR-Cas9"/>
</p>

> **CRISPGen** is a deep generative framework that directly co-optimizes on-target efficiency and off-target safety in CRISPR guide RNA design through end-to-end Dual-Critic Reinforcement Learning — synthesizing novel sgRNA sequences *de novo*, without exhaustive genomic enumeration. On-target viability of the generated pool is corroborated by an independent external CRISPRon screen (see the manuscript's reward-saturation analysis).

> 📄 **Published** in *Computational Biology and Chemistry* (Elsevier), 2026, article 109328.
> Malekpouri M., Lotfi S. **DOI: [10.1016/j.compbiolchem.2026.109328](https://doi.org/10.1016/j.compbiolchem.2026.109328)**.
> If you use CRISPGen, please cite the article (see [Citation](#citation)).

---

## Why CRISPGen?

Classical CRISPR design tools (CRISPRon, DeepCRISPR, CHOPCHOP) are **discriminative**: they score candidates enumerated from a fixed genomic window. CRISPGen is **generative**: it learns the joint distribution of high-efficiency, low-risk guides from experimental data and synthesizes novel sequences directly — producing guides that are optimized from first principles, not filtered from an impoverished local pool.

| Property | Classical Tools | **CRISPGen** |
|---|---|---|
| Paradigm | Filter pre-enumerated candidates | Synthesize *de novo* |
| Off-target handling | Post-hoc scoring | Built into the reward signal |
| Throughput | Hours (genome-wide) | ~645 seq/s on a single GPU |
| Scale demonstrated | ~2,500 PAM-site candidates | **3,000,000** novel guides |
| External CRISPRon score (300k pool) | — | **50.66 / 100** (mean) |

---

## Key Results at a Glance

| Metric | Value |
|:---|---:|
| Mean on-target efficiency (internal critic) | **0.9996** |
| Off-target risk reduction vs. pre-RL baseline | **−99.7%** (0.4155 → 0.0013) |
| Sequences passing dual safety screen (1k pool) | **100%** |
| Structural safety ratio vs. GRCh38 chr22 | **98.6%** (MM ≤ 3) |
| Mean external CRISPRon score — 1k pilot | **47.10 / 100** |
| Mean external CRISPRon score — 300k mass pool | **50.66 / 100** |
| Proportion with CRISPRon ≥ 50 (300k pool) | **57.4%** |
| Mean pairwise Hamming distance (1k pool) | **12.95 / 20 nt** |
| 3-mer Shannon entropy | **5.52 bits (92% of max)** |
| Production throughput (RTX 5050, single GPU) | **644.8 seq/s** |
| Total sequences generated (Supplementary Dataset S2) | **3,000,000** |

---

## System Architecture

<p align="center">
  <img src="assets/fig9_system_architecture.png" alt="CRISPGen End-to-End Pipeline" width="860"/>
</p>

CRISPGen is composed of three tightly integrated stages:

### 1. DNABERT-2 Contextual Embedding
- **Model:** `zhihan1996/DNABERT-2-117M` (117M parameters, 12-layer transformer, BPE tokenization)
- Each 20-nt sgRNA or off-target sequence → 768-dimensional contextual embedding via mean-pooling over final encoder hidden states
- Pre-trained on multi-species vertebrate genomes; encodes seed-region sensitivity, GC thermodynamics, and cross-platform off-target priors invisible to one-hot encodings

### 2. Conditional Latent Diffusion Generator
- **Architecture:** 6-layer Transformer Decoder, 512-dim latent space, 8 attention heads, 28.3M parameters
- **Schedule:** DDPM T=1,000 (training) → DDIM τ=50 (inference, 20× speedup)
- Conditioned on a scalar on-target efficiency target c ∈ [0,1]
- Trained on 12,832 DeepSpCas9 efficiency measurements; emergent GC-content gradient as a function of conditioning confirmed statistically (Welch's t, p=0.0012)

### 3. Dual-Critic Reinforcement Learning
- **OnTargetCritic** f_φ: MLP (768→512→256→128→1), pre-trained on DeepSpCas9 corpus, frozen during RL
- **CrossAttentionDiscriminator** f_θ: trained on 1,591,490 experimental off-target pairs from 6 platforms (CIRCLE-seq, GUIDE-seq, SITE-seq, Kleinstiver, Listgarten), validation PCC = 0.8157, frozen during RL
- **EmbeddingTranslator** g_ψ: differentiable bridge (soft one-hot → 768-dim), enables gradient flow via Gumbel-Softmax relaxation (τ=0.5)
- **Reward:** R = 1.0·f_φ − 2.0·f_θ; optimized via REINFORCE + EMA baseline (α=0.95)
- Phase transition at Epoch 4: off-target score 0.999 → 0.173 in a single epoch; converged by Epoch 5

---

## Visual Gallery

### Dual-Critic RL Training Dynamics — The Epoch 4 Breakthrough

<p align="center">
  <img src="assets/fig7_rl_breakthrough.png" alt="RL Training Breakthrough at Epoch 4" width="780"/>
</p>

> At Epoch 4, the EmbeddingTranslator's learned embedding manifold crosses the discriminator's decision boundary. Off-target risk drops from 0.999 to 0.173 in a single gradient update; on-target efficiency simultaneously rises from near-zero to 0.736. The system converges to its final operating point by Epoch 5.

---

### Off-Target Safety Profile — Pre-RL vs. Post-RL Distribution Shift

<p align="center">
  <img src="assets/fig8_kde_distribution_shift.png" alt="Pre- vs Post-RL Off-Target KDE" width="780"/>
</p>

> Kernel density estimates of off-target discriminator scores before (orange, μ=0.4155) and after (blue, μ=0.0013) Dual-Critic RL optimization. The 99.7% absolute risk reduction collapses the broad pre-RL distribution to a tight spike near zero. No post-RL sequence exceeds the f_θ = 0.05 safety threshold.

---

## Installation

### Requirements
- Python 3.10+
- CUDA-capable GPU (≥ 6 GB VRAM recommended; tested on NVIDIA GeForce RTX 5050, 8.1 GB)
- CUDA 12.x

### Step 1 — Clone the repository

```bash
git clone https://github.com/malekpouri/CRISPGen.git
cd CRISPGen
```

### Step 2 — Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows
```

### Step 3 — Install dependencies

```bash
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers>=4.38.0 numpy>=1.26.0 pandas>=2.0.0 tqdm>=4.66.0 einops>=0.7.0 openpyxl>=3.1.0
```

### Step 4 — Download DNABERT-2

DNABERT-2 is automatically downloaded on first use via HuggingFace:

```python
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
model = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
```

Or pre-download manually:

```bash
git lfs install
git clone https://huggingface.co/zhihan1996/DNABERT-2-117M
```

---

## Usage

### Inference — Generate 1,000 Optimized sgRNAs

> **Note:** the four pre-trained checkpoints are **not** stored in this Git
> repository (they exceed standard Git limits). Download them first from Hugging
> Face or Zenodo — see [Model Weights & Data](#model-weights--data) and
> `checkpoints/download_weights.txt` — then place them at the repository root.

```python
import torch
from mass_production_generator import load_models, generate_batch

# Load pre-trained checkpoints (download first — see "Model Weights & Data")
generator, critic, discriminator = load_models(
    generator_path="rl_v2_generator.pt",
    critic_path="on_target_critic.pt",
    discriminator_path="final_biomimetic_discriminator.pt",
    embedding_path="X_dnabert.npz",
)

# Generate with efficiency conditioning target c=0.9
sequences = generate_batch(
    generator=generator,
    critic=critic,
    discriminator=discriminator,
    n_sequences=1000,
    batch_size=128,
    target_eff=0.9,
)

# sequences is a list of dicts: [{seq, gc, eff, disc, reward}, ...]
for s in sequences[:5]:
    print(f"{s['seq']}  eff={s['eff']:.4f}  disc={s['disc']:.4f}  R={s['reward']:.4f}")
```

### Mass Production — 3,000,000 Sequence Generation

Use `mass_production_generator.py` for large-scale, checkpoint-resumable runs:

```bash
# Generate 3,000,000 sequences, saving every 10,000 batches
python mass_production_generator.py \
    --total 3000000 \
    --batch 512 \
    --target-eff 0.9 \
    --save-every 10 \
    --out report/CRISPGen_Mass_Pool.csv

# Resume an interrupted run from the last checkpoint
python mass_production_generator.py \
    --total 3000000 \
    --batch 512 \
    --resume \
    --out report/CRISPGen_Mass_Pool.csv
```

**CLI options:**

| Flag | Default | Description |
|---|---|---|
| `--total` | 1,000,000 | Total sequences to generate |
| `--batch` | 512 | Batch size per forward pass |
| `--target-eff` | 0.9 | On-target efficiency conditioning (0–1) |
| `--save-every` | 10 | Flush CSV every N batches |
| `--out` | `report/CRISPGen_Mass_Pool.csv` | Output CSV path |
| `--resume` | False | Resume from existing output CSV |

### Prepare Sequences for CRISPRon

Pad 20-nt guides to the 30-nt format required by CRISPRon (4 nt upstream + 20 nt protospacer + 6 nt downstream with NGG PAM):

```bash
python prepare_crispron_input.py
# Input:  crispgen_1000_sequences.fasta
# Output: crispron_ready_sequences.fasta  (30-nt padded, GGAA + <guide> + TGGCGG)
```

---

## Repository Structure

```
CRISPGen/
├── mass_production_generator.py     # Large-scale generation with checkpointing
├── prepare_crispron_input.py        # Pad guides for CRISPRon validation
├── train_reinforcement_loop_v2.py   # Dual-Critic RL training
├── train_generator_base.py          # Conditional diffusion generator training
├── train_final_discriminator.py     # Cross-attention discriminator training
├── data_pipeline.py                 # Dataset loading and DNABERT-2 embedding
├── discriminator.py                 # CrossAttentionDiscriminator architecture
├── paper_plots/                     # All publication figures (PNG + PDF)
│   ├── fig9_system_architecture.png
│   ├── fig7_rl_breakthrough.png
│   ├── fig8_kde_distribution_shift.png
│   └── ...
├── report/
│   └── CRISPGen_Manuscript.md       # Full research manuscript
├── requirements.txt
└── LICENSE

# Hosted externally (NOT in this Git repo — download separately):
#   rl_v2_generator.pt                 -> Hugging Face / Zenodo (see below)
#   on_target_critic.pt                -> Hugging Face / Zenodo
#   final_biomimetic_discriminator.pt  -> Hugging Face / Zenodo
#   X_dnabert.npz                      -> Hugging Face / Zenodo
#   CRISPGen_Mass_Pool.zip (Suppl. S2) -> Hugging Face datasets / Zenodo
```

---

## Model Weights & Data

The pre-trained checkpoints and the 3M-sequence library are hosted externally
(they are too large for standard Git hosting). All locations below are **live**,
and SHA-256 checksums for every file are listed in
`checkpoints/download_weights.txt`.

| Artefact | Location |
|---|---|
| `rl_v2_generator.pt`, `on_target_critic.pt`, `final_biomimetic_discriminator.pt`, `X_dnabert.npz` | https://huggingface.co/malekpouri/CRISPGen-Checkpoints |
| `CRISPGen_Mass_Pool.zip` (Supplementary Dataset S2, 3M sequences) | https://huggingface.co/datasets/malekpouri/CRISPGen-Checkpoints |
| All of the above (archival, citable DOI) | https://zenodo.org/records/21428641 — **DOI: 10.5281/zenodo.21428641** |

See `checkpoints/download_weights.txt` for one-line `huggingface_hub` / `wget`
download commands and checksum verification.

---

## Supplementary Dataset S2

The complete **3,000,000-sequence CRISPGen biosequence library**
(`CRISPGen_Mass_Pool.zip`) is hosted on the Hugging Face dataset repository and
archived on Zenodo (see [Model Weights & Data](#model-weights--data)); it is **not**
committed to this Git repository.

- **Format:** CSV (zipped) with columns `id`, `seq` (20-nt protospacer), `gc`, `eff` (f_φ), `disc` (f_θ), `reward`
- **Uniqueness:** 91.53% (2,745,900 distinct sequences)
- **External validation:** 300k sub-sample CRISPRon mean = 50.66/100, %≥50 = 57.4%
- **Use case:** Filter by `reward ≥ 0.95` for RL-grade off-target suppression; filter by `gc` range for thermodynamic targeting

---

## Citation

If you use CRISPGen in your research, please cite the published article and the archived
software/data (Zenodo):

```bibtex
@article{crispgen2026,
  title   = {{CRISPGen}: A Deep Generative Framework for Multi-Objective
             {CRISPR/Cas9} Guide {RNA} Design via Conditional Latent Diffusion
             and Dual-Critic Reinforcement Learning},
  author  = {Malekpouri, Mohammad and Lotfi, Somayeh},
  journal = {Computational Biology and Chemistry},
  year    = {2026},
  pages   = {109328},
  doi     = {10.1016/j.compbiolchem.2026.109328},
  url     = {https://doi.org/10.1016/j.compbiolchem.2026.109328}
}

@dataset{crispgen_checkpoints_2026,
  title     = {{CRISPGen}-Checkpoints: pre-trained models and 3M biosequence library},
  author    = {Malekpouri, Mohammad and Lotfi, Somayeh},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21428641},
  url       = {https://doi.org/10.5281/zenodo.21428641}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">Built with DNABERT-2 · PyTorch · ❤️ for open-source genomics</p>
