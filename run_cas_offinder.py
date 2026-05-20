"""
CRISPGen — Cas-OFFinder Runner (with pure-Python fallback)

Tries to use the cas-offinder binary if available.
Falls back to a pure-Python genomic screen using Biopython + regex
that searches the GRCh38 genome for exact+mismatch hits up to MAX_MISMATCH.
Produces: cas_offinder_results.csv
"""

import os
import re
import csv
import gzip
import shutil
import hashlib
import subprocess
import itertools
from pathlib import Path
from typing import Iterator

# ─── Paths ───────────────────────────────────────────────────────────────────
NOTEBOOK_DIR  = Path(__file__).parent
DATASET_DIR   = NOTEBOOK_DIR.parent
GENOME_GZ     = DATASET_DIR / "GCA_000001405.15_GRCh38_no_alt_analysis_set.fna.gz"
FASTA_IN      = NOTEBOOK_DIR / "crispgen_1000_sequences.fasta"
OFFINDER_IN   = NOTEBOOK_DIR / "cas_offinder_input.txt"
OFFINDER_OUT  = NOTEBOOK_DIR / "cas_offinder_raw.txt"
RESULTS_CSV   = NOTEBOOK_DIR / "cas_offinder_results.csv"

PAM_PATTERN   = "NGG"
MAX_MISMATCH  = 3
GUIDE_LEN     = 20
# Chromosomes to scan (primary assemblies only for speed)
CHROM_ALLOWLIST = set(
    [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"]
)
CHUNK_SIZE    = 10_000_000   # 10 Mbp per chunk to keep RAM low

COMP = str.maketrans("ACGTacgt", "TGCAtgca")


# ─── FASTA loader ─────────────────────────────────────────────────────────────
def load_grnas(fasta_path: Path) -> list[dict]:
    guides = []
    with open(fasta_path) as f:
        header, seq = None, ""
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header and seq:
                    guides.append(_parse_header(header, seq))
                header, seq = line[1:], ""
            else:
                seq += line.upper()
        if header and seq:
            guides.append(_parse_header(header, seq))
    print(f"  Loaded {len(guides)} gRNA sequences from FASTA")
    return guides


def _parse_header(header: str, seq: str) -> dict:
    parts = header.split()
    rec = {"id": parts[0], "seq": seq, "eff": None, "disc": None}
    for tok in parts[1:]:
        if tok.startswith("eff="):
            try: rec["eff"] = float(tok[4:])
            except ValueError: pass
        elif tok.startswith("disc="):
            try: rec["disc"] = float(tok[5:])
            except ValueError: pass
    return rec


# ─── Hamming helper ───────────────────────────────────────────────────────────
def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


# ─── Regex pattern for NGG PAM ───────────────────────────────────────────────
NGG_RE = re.compile(r"(?=(.{20}[ACGT]GG))", re.IGNORECASE)


# ─── Pure-Python genomic screen ──────────────────────────────────────────────
def screen_genome_python(guides: list[dict]) -> list[dict]:
    """
    Stream through GRCh38 (gzipped), find all NGG PAM sites,
    compare the 20-mer protospacer to each guide, count mismatches.
    Returns per-guide hit dicts.
    """
    print(f"  Starting pure-Python genomic screen (this may take a while) …")
    print(f"  Genome: {GENOME_GZ.name}  |  Guides: {len(guides)}  |  Max MM: {MAX_MISMATCH}")

    # hit_counts[guide_seq][mm_level] = count
    guide_seqs  = [g["seq"] for g in guides]
    hit_counts  = {seq: {mm: 0 for mm in range(MAX_MISMATCH + 1)} for seq in guide_seqs}
    raw_hits    = []   # for OFFINDER_OUT

    chrom_name  = ""
    chrom_buf   = ""
    chroms_done = 0

    def _screen_chunk(chrom: str, chunk: str, offset: int):
        # Forward strand
        for m in NGG_RE.finditer(chunk):
            proto = m.group(1)[:GUIDE_LEN].upper()
            pos   = offset + m.start()
            for gs in guide_seqs:
                mm = hamming(gs, proto)
                if mm <= MAX_MISMATCH:
                    hit_counts[gs][mm] += 1
                    raw_hits.append(f"{gs}\t{chrom}\t{pos}\t{proto}GG\t+\t{mm}")
        # Reverse-complement
        rc_chunk = chunk.translate(COMP)[::-1]
        rc_len   = len(rc_chunk)
        for m in NGG_RE.finditer(rc_chunk):
            proto = m.group(1)[:GUIDE_LEN].upper()
            pos   = offset + (rc_len - m.start() - GUIDE_LEN - len(PAM_PATTERN))
            for gs in guide_seqs:
                mm = hamming(gs, proto)
                if mm <= MAX_MISMATCH:
                    hit_counts[gs][mm] += 1
                    raw_hits.append(f"{gs}\t{chrom}\t{pos}\t{proto}GG\t-\t{mm}")

    with gzip.open(GENOME_GZ, "rt", encoding="ascii", errors="ignore") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                # Process previous chromosome
                if chrom_name in CHROM_ALLOWLIST and chrom_buf:
                    _screen_chunk(chrom_name, chrom_buf, 0)
                    chroms_done += 1
                    print(f"    ✓ {chrom_name} ({len(chrom_buf)/1e6:.1f} Mbp)")

                new_name = line[1:].split()[0]
                if new_name in CHROM_ALLOWLIST:
                    chrom_name = new_name
                    chrom_buf  = ""
                else:
                    chrom_name = ""   # skip non-primary contigs
                    chrom_buf  = ""
            else:
                if chrom_name in CHROM_ALLOWLIST:
                    chrom_buf += line

        # Last chromosome
        if chrom_name in CHROM_ALLOWLIST and chrom_buf:
            _screen_chunk(chrom_name, chrom_buf, 0)
            chroms_done += 1
            print(f"    ✓ {chrom_name} ({len(chrom_buf)/1e6:.1f} Mbp)")

    print(f"  Scanned {chroms_done} primary chromosomes. Total raw hits: {len(raw_hits):,}")

    # Write raw output file (Cas-OFFinder compatible format)
    with open(OFFINDER_OUT, "w") as f:
        f.write("\n".join(raw_hits))
    print(f"  Raw hits written → {OFFINDER_OUT.name}")

    return hit_counts


# ─── Try binary, else fallback ────────────────────────────────────────────────
def run_screen(guides: list[dict]) -> dict:
    binary = shutil.which("cas-offinder")
    if binary:
        print(f"  Found cas-offinder binary: {binary}")
        return _run_binary(binary, guides)
    print("  cas-offinder binary not found → using pure-Python screen")
    return screen_genome_python(guides)


def _run_binary(binary: str, guides: list[dict]) -> dict:
    """Write input file and call cas-offinder binary."""
    query_pattern = "N" * GUIDE_LEN + PAM_PATTERN
    with open(OFFINDER_IN, "w") as f:
        f.write(str(GENOME_GZ) + "\n")
        f.write(query_pattern + "\n")
        for g in guides:
            f.write(f"{g['seq']}{PAM_PATTERN} {MAX_MISMATCH}\n")

    for device in ("G", "C"):
        try:
            result = subprocess.run(
                [binary, str(OFFINDER_IN), device, str(OFFINDER_OUT)],
                capture_output=True, text=True, timeout=7200
            )
            if result.returncode == 0:
                break
            print(f"  Device {device} failed, stderr: {result.stderr[:200]}")
        except subprocess.TimeoutExpired:
            print("  Timeout. Falling back to Python screen.")
            return screen_genome_python(guides)

    # Parse binary output
    hit_counts = {g["seq"]: {mm: 0 for mm in range(MAX_MISMATCH + 1)} for g in guides}
    guide_set  = set(g["seq"] for g in guides)
    if OFFINDER_OUT.exists():
        with open(OFFINDER_OUT) as f:
            for line in f:
                cols = line.strip().split("\t")
                if len(cols) >= 6:
                    gs = cols[0].upper()
                    mm = int(cols[5])
                    if gs in guide_set and mm <= MAX_MISMATCH:
                        hit_counts[gs][mm] += 1
    return hit_counts


# ─── Build result rows ────────────────────────────────────────────────────────
def build_rows(guides: list[dict], hit_counts: dict) -> list[dict]:
    rows = []
    for g in guides:
        h = hit_counts.get(g["seq"], {mm: 0 for mm in range(4)})
        total = sum(h[mm] for mm in range(MAX_MISMATCH + 1))
        rows.append({
            "id":             g["id"],
            "seq":            g["seq"],
            "eff":            g.get("eff", ""),
            "disc":           g.get("disc", ""),
            "hits_mm0":       h.get(0, 0),
            "hits_mm1":       h.get(1, 0),
            "hits_mm2":       h.get(2, 0),
            "hits_mm3":       h.get(3, 0),
            "total_hits":     total,
            "zero_offtarget": total == 0,
        })
    return rows


# ─── Save & summarize ─────────────────────────────────────────────────────────
def save_csv(rows: list[dict]):
    fieldnames = ["id","seq","eff","disc",
                  "hits_mm0","hits_mm1","hits_mm2","hits_mm3",
                  "total_hits","zero_offtarget"]
    with open(RESULTS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved {len(rows)} rows → {RESULTS_CSV.name}")


def print_summary(rows: list[dict]):
    n        = len(rows)
    zero_ot  = sum(1 for r in rows if r["zero_offtarget"])
    mm_totals = [sum(r[f"hits_mm{i}"] for r in rows) for i in range(4)]

    print("\n" + "="*60)
    print("  CAS-OFFINDER GENOMIC SCREEN — RESULTS")
    print("="*60)
    print(f"  Guides screened          : {n:,}")
    print(f"  Genome                   : GRCh38 (no-alt)")
    print(f"  PAM                      : {PAM_PATTERN}  |  Max MM: {MAX_MISMATCH}")
    for i, t in enumerate(mm_totals):
        print(f"  Total genomic hits MM={i}  : {t:,}  (avg {t/n:.2f}/guide)")
    print(f"  Guides with 0 off-targets: {zero_ot:,} / {n} ({100*zero_ot/n:.1f}%)")
    print(f"  Structural safety ratio  : {100*zero_ot/n:.1f}%")
    print("="*60)
    print(f"\n  Output: {RESULTS_CSV}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  CRISPGen — Cas-OFFinder Genomic Screen")
    print("="*60 + "\n")

    print("[1/4] Loading gRNA sequences …")
    guides = load_grnas(FASTA_IN)

    print("\n[2/4] Running genomic screen …")
    hit_counts = run_screen(guides)

    print("\n[3/4] Building result table …")
    rows = build_rows(guides, hit_counts)

    print("\n[4/4] Saving CSV …")
    save_csv(rows)
    print_summary(rows)


if __name__ == "__main__":
    main()
