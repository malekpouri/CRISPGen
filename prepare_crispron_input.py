"""
Pad 20-nt CRISPGen guides to 30-nt for CRISPRon server upload.

CRISPRon expects: [4nt upstream] + [20nt protospacer] + [6nt downstream w/ NGG PAM]
Padding used:  5' GGAA + <20nt guide> + TGGCGG 3'
               └── 4nt ──┘              └── 6nt ──┘  (total = 30 nt)

The 3' pad embeds a canonical NGG PAM at positions 21-23 (TGG), followed by two
flanking bases (CG), satisfying SpCas9 context requirements without altering the
protospacer identity.
"""

UPSTREAM   = "GGAA"    # 4 nt upstream flank
DOWNSTREAM = "TGGCGG"  # 6 nt downstream: NGG PAM (TGG) + 2 nt flank (CG)

INPUT_FASTA  = "crispgen_1000_sequences.fasta"
OUTPUT_FASTA = "crispron_ready_sequences.fasta"

def pad_sequence(seq: str) -> str:
    if len(seq) != 20:
        raise ValueError(f"Expected 20-nt guide, got {len(seq)} nt: {seq}")
    return UPSTREAM + seq + DOWNSTREAM

records_in  = 0
records_out = 0

with open(INPUT_FASTA) as fh_in, open(OUTPUT_FASTA, "w") as fh_out:
    header = None
    for line in fh_in:
        line = line.rstrip("\n")
        if line.startswith(">"):
            header = line
        elif line:
            padded = pad_sequence(line.upper())
            fh_out.write(f"{header}\n{padded}\n")
            records_in  += 1
            records_out += 1

print(f"Done. {records_in} sequences read, {records_out} written to '{OUTPUT_FASTA}'.")
print(f"Sequence length check: {len(UPSTREAM)} + 20 + {len(DOWNSTREAM)} = "
      f"{len(UPSTREAM) + 20 + len(DOWNSTREAM)} nt per record.")
print(f"Example: GGAA + <guide> + TGGCGG  →  total 30 nt")
