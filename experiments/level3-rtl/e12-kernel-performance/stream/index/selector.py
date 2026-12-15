"""Specialize the existing resident histogram without editing the shared source."""
from pathlib import Path
import sys


def resident(text):
    # Top-2048 keeps at most 3072 ranks at [0,0x3000). Put their IDs
    # at 0x4000, over consumed raw scores. A vector has loaded all eight
    # keys before emitting and the output count never passes the read head.
    # After compaction, 256 histogram bins fit at [0x8000,0xa000).
    replacements = {
        "HISTORY != 24576": "INDEX_KEYS(HISTORY) > 8192",
        "the 24 Ki CSA resident layout": "up to 8192 scores at offset 0x4000",
        "(CSA_K != 2048 || CSA_TOPK_12K)": "(CSA_K != 2048 || (CSA_TOPK_12K && !CSA_SMEM_SCORES))",
        "Top-2048 requires the tiled selector with space for its compaction planes":
            "Top-2048 needs the tiled selector or resident scores",
        "    .equ CompactHistogram, 0x08002000": """#if CSA_K == 2048
    .equ CompactHistogram, 0x08008000
    .equ CandidateBase, 0x08000000
    .equ IdDelta, 0x4000
    .equ MaxExcess, 1024
#else
    .equ CompactHistogram, 0x08002000""",
        "    .equ MaxExcess, 1536": "    .equ MaxExcess, 1536\n#endif",
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise ValueError(f"unexpected selector source at {old}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(resident(source.read_text()))
