"""Rebuild the reduced evidence in scratch space and compare it byte by byte."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import audit
import census
from design import check, sha, write
from pair_check import compare
import reduce


def compare_tree(folder, reference):
    outputs = list(folder.glob("*"))
    check({p.name for p in outputs}=={p.name for p in reference.iterdir() if p.is_file()},
          f"Unexpected outputs in {reference}")
    for p in outputs:
        check(sha(p)==sha(reference / p.name), f"Mismatch {p.name}")
    print(reference.name, len(outputs), "derived files match")


def main(root):
    root = root.resolve()
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        panels = {**census.PANELS, "paired": ("q2",30,8)}
        for panel, (tag,n,e) in panels.items():
            src, raw = root/(tag+"-source"), root/tag/"artifacts/out"
            check(json.loads((root/tag/"run.json").read_bytes())["state"]=="succeeded",
                  "Missing terminal state")
            for line in (root/(tag+"-source.sha256")).read_text().splitlines():
                digest, path = line.split("  ")
                check(sha(src/path)==digest, "Bad archived source")
            plan = scratch/panel
            reduce.main(panel, src, raw, plan, True)
            reduce.main(panel, src, raw, plan, False)
            audit.audit(raw, plan)
            check(len(audit.read(plan/"bench.csv"))==n and
                  len(audit.read(plan/"evictions.csv"))==e, "Panel coverage")
            for suffix in ("", "-source", "-source.sha256", "-early.csv"):
                p = root/(tag+suffix)
                if p.exists():
                    (scratch/p.name).symlink_to(p)
        census.main(scratch,scratch/"census")
        write(scratch/"paired/matched.csv",list(compare(scratch)))
        for panel in (*panels, "census"):
            compare_tree(scratch/panel,root/panel)
        print("All five panels regenerated from their separately archived raw inputs.")


if __name__=="__main__":
    main(Path(sys.argv[1]))
