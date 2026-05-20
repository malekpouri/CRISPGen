"""
CRISPGen - Phase 3 Data Pipeline
=================================
Loads DeepSpCas9 on-target dataset (aax9249_table_s1.xlsx), extracts 20-bp
gRNA sequences from 30-mer context, normalises efficiency scores, generates
768-dim DNABERT-2 embeddings, and caches everything to X_dnabert.npz.

Usage:
    python data_pipeline.py

Output:
    notebook/X_dnabert.npz   — keys: embeddings (N, 768), targets (N,)
"""

import os
import sys
import importlib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

# Make HuggingFace cached modules importable (needed for DNABERT-2 custom classes)
_hf_modules = os.path.expanduser("~/.cache/huggingface/modules")
if _hf_modules not in sys.path:
    sys.path.insert(0, _hf_modules)

# ──────────────────────────────────────────────
# 0. Paths
# ──────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT    = os.path.join(SCRIPT_DIR, "..")          # Human genomes Dataset/
XLSX_PATH    = os.path.join(DATA_ROOT, "aax9249_table_s1.xlsx")
OUTPUT_PATH  = os.path.join(SCRIPT_DIR, "X_dnabert.npz")

DNABERT_MODEL = "zhihan1996/DNABERT-2-117M"            # official HuggingFace ID
BATCH_SIZE    = 64                                     # safe for 8 GB+ VRAM; drop to 32 on CPU
SEQ_COL       = "Target context sequence (4+20+3+3)"
TARGET_COL    = "Background subtracted indel (%)"
GRNA_START    = 4                                      # slice [4:24] → 20-bp gRNA
GRNA_END      = 24

# ──────────────────────────────────────────────
# 1. Device
# ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Device] Using: {device}")
if device.type == "cuda":
    print(f"         GPU : {torch.cuda.get_device_name(0)}")
    print(f"         VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ──────────────────────────────────────────────
# 2. Load & Clean Dataset
# ──────────────────────────────────────────────
print("\n[Step 1] Loading DeepSpCas9 dataset …")
df = pd.read_excel(XLSX_PATH)
print(f"         Raw rows: {len(df)}")

# Drop rows with missing sequence or target
df = df[[SEQ_COL, TARGET_COL]].dropna()
df.columns = ["context_30mer", "indel_pct"]

# Extract 20-bp gRNA from the 4+20+3+3 = 30-mer context
df["grna_20bp"] = df["context_30mer"].str[GRNA_START:GRNA_END].str.upper()

# Sanity check: every gRNA must be exactly 20 nt and contain only ACGT
valid_mask = df["grna_20bp"].str.match(r"^[ACGT]{20}$")
n_invalid  = (~valid_mask).sum()
if n_invalid:
    print(f"         ⚠  Dropping {n_invalid} rows with non-standard nucleotides.")
df = df[valid_mask].reset_index(drop=True)

# Min-max normalise indel (%) → [0, 1]
indel_min = df["indel_pct"].min()
indel_max = df["indel_pct"].max()
df["indel_norm"] = (df["indel_pct"] - indel_min) / (indel_max - indel_min)

sequences = df["grna_20bp"].tolist()
targets   = df["indel_norm"].values.astype(np.float32)

print(f"         Clean rows : {len(df)}")
print(f"         Indel range: [{df['indel_pct'].min():.3f}, {df['indel_pct'].max():.3f}] %")
print(f"         Norm  range: [{targets.min():.4f}, {targets.max():.4f}]")
print(f"         Sample gRNA: {sequences[0]}")

# ──────────────────────────────────────────────
# 3. Load DNABERT-2
# ──────────────────────────────────────────────
print(f"\n[Step 2] Loading DNABERT-2 from HuggingFace ({DNABERT_MODEL}) …")
print("         (First run will download ~450 MB; subsequent runs use cache)")

tokenizer = AutoTokenizer.from_pretrained(
    DNABERT_MODEL,
    trust_remote_code=True,
)

# AutoModel conflicts with DNABERT-2's custom config_class in transformers >=4.38.
# Load the custom BertModel and BertConfig directly from the HF cache module.
# The tokenizer download above ensures the module files are already cached.
import transformers_modules  # noqa: E402 — populated by the tokenizer call above
_dnabert_hash = "7bce263b15377fc15361f52cfab88f8b586abda0"
_module_path = f"transformers_modules.zhihan1996.DNABERT-2-117M.{_dnabert_hash}"
_cfg_mod   = importlib.import_module(f"{_module_path}.configuration_bert")
_bert_mod  = importlib.import_module(f"{_module_path}.bert_layers")
BertConfig = _cfg_mod.BertConfig
BertModel  = _bert_mod.BertModel

# Load config from HF hub JSON, then instantiate model with the custom classes
from huggingface_hub import hf_hub_download
import json
cfg_path = hf_hub_download(DNABERT_MODEL, "config.json")
with open(cfg_path) as f:
    cfg_dict = json.load(f)
cfg_dict.setdefault("pad_token_id",
                    tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
# Remove HF-internal keys that PretrainedConfig doesn't accept as kwargs
_skip = {"transformers_version", "model_type", "auto_map"}
config = BertConfig(**{k: v for k, v in cfg_dict.items() if k not in _skip})

# Load pre-trained weights (DNABERT-2 uses pytorch_model.bin, not safetensors)
from huggingface_hub import hf_hub_download as _dl
weights_path = _dl(DNABERT_MODEL, "pytorch_model.bin")
model = BertModel(config)
state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
model.load_state_dict(state_dict, strict=False)

model.to(device)
model.eval()
print(f"         Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ──────────────────────────────────────────────
# 4. Tokenisation Strategy
# ──────────────────────────────────────────────
# DNABERT-2 uses a Byte Pair Encoding (BPE) tokeniser trained on DNA sequences.
# Unlike DNABERT-1 (fixed k-mer splitting), DNABERT-2's tokeniser learns
# variable-length sub-sequence tokens from genomic data, capturing biologically
# meaningful motifs automatically.
#
# For a 20-bp input the tokeniser produces ~5–10 tokens.  We apply mean pooling
# over the last hidden state (excluding the [CLS] and [SEP] tokens) to produce
# a single 768-dim embedding per sequence.  Mean pooling gives better coverage
# than the CLS token alone for short sequences.

# ──────────────────────────────────────────────
# 5. Embedding Generation
# ──────────────────────────────────────────────
print(f"\n[Step 3] Generating embeddings (batch_size={BATCH_SIZE}) …")

all_embeddings = []
n_batches      = (len(sequences) + BATCH_SIZE - 1) // BATCH_SIZE

with torch.no_grad():
    for i in tqdm(range(n_batches), desc="Embedding batches", unit="batch"):
        batch_seqs = sequences[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]

        inputs = tokenizer(
            batch_seqs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # DNABERT-2 custom BertModel returns (sequence_output, pooled_output) tuple
        outputs     = model(**inputs)
        hidden      = outputs[0]                         # (B, T, 768)
        attn_mask   = inputs["attention_mask"].unsqueeze(-1)  # (B, T, 1)

        # Mean pool over non-padding tokens
        summed      = (hidden * attn_mask).sum(dim=1)    # (B, 768)
        counts      = attn_mask.sum(dim=1).clamp(min=1)  # (B, 1)
        mean_embed  = (summed / counts).cpu().numpy()    # (B, 768)

        all_embeddings.append(mean_embed)

        # Free GPU memory explicitly between batches
        if device.type == "cuda":
            torch.cuda.empty_cache()

embeddings = np.concatenate(all_embeddings, axis=0)     # (N, 768)
print(f"         Done. Embeddings shape: {embeddings.shape}")

# ──────────────────────────────────────────────
# 6. Save Cache
# ──────────────────────────────────────────────
print(f"\n[Step 4] Saving cache to {OUTPUT_PATH} …")
np.savez_compressed(
    OUTPUT_PATH,
    embeddings=embeddings,
    targets=targets,
)
print(f"         Saved successfully.")

# ──────────────────────────────────────────────
# 7. Validation
# ──────────────────────────────────────────────
print("\n[Step 5] Validating saved file …")
loaded = np.load(OUTPUT_PATH)
print(f"         embeddings shape : {loaded['embeddings'].shape}")
print(f"         targets    shape : {loaded['targets'].shape}")
print(f"         embeddings dtype : {loaded['embeddings'].dtype}")
print(f"         targets    dtype : {loaded['targets'].dtype}")
print(f"         targets    range : [{loaded['targets'].min():.4f}, {loaded['targets'].max():.4f}]")
print("\n✅ Pipeline complete. Cache is ready for generative model training.")
