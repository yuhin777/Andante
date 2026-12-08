"""Audit partner-angle transactions using untimed Triton IR and disassembly."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


def study(directory):
    layouts = Counter()
    for path in sorted(directory.glob("_normalize_rotate-*.sass")):
        ir = path.with_suffix(".ttgir").read_text()
        m = re.search(r'sizePerThread = \[(\d+)\], threadsPerWarp = \[32\], warpsPerCTA = \[4\]', ir)
        if not m:
            raise ValueError(f"unknown layout {path}")
        v = int(m[1])
        loads = re.findall(r'\bLDG\.(\S+)', path.read_text())
        if (v, tuple(loads)) not in ((4, ("E.64","E.128","E","E","E","E")),
                                     (1, ("E.U16","E","E","E")), (1, ("E.U16","E","E"))):
            raise ValueError(f"unexpected memory instructions {path}")
        layouts[v, len(loads)] += 1
    if set(layouts) != {(1,3),(1,4),(4,6)}:
        raise ValueError("incomplete set of rotation specializations")
    report = []
    for (v,n), count in sorted(layouts.items()):
        by_instruction = []
        for warp in range(4):
            for part in range(0, v, 2):
                words = {(i*v+part)%64//2 for i in range(32*warp, 32*(warp+1))}
                by_instruction.extend([len({word//8 for word in words})]*2)
        report.append(dict(width=v*128, ldg=n, variants=count, sectors_by_ldg=by_instruction,
                           bytes_per_cta=sum(by_instruction)*32))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(study(p.parse_args().directory), indent=2))
