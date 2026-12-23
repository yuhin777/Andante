"""Verify the seven full-head RTL triples before running the board experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import audit
import normalizer
from trace import audit as trace_audit, MODES, require

HERE = Path(__file__).resolve().parent


def proof(case):
    family, model, length, n, heads = (case / "shape").read_text().split()
    fixture = audit.audit(case / "input", family, int(n))
    require(fixture == json.loads((case / "images.json").read_bytes()), f"Changed program or inputs {case}")
    data = trace_audit(case)
    receipts = {}
    for mode in MODES:
        ev = case / "evidence"
        raw = case / mode
        manifest = ev / f"{mode}.sha256"
        names = [r.split("  ", 1)[1] for r in manifest.read_text().splitlines()]
        require(sorted(names) == sorted(p.name for p in raw.glob("*.bin")), "Incomplete output receipt")
        subprocess.run(["sha256sum", "--strict", "--quiet", "-c", manifest.resolve()], cwd=raw, check=True)
        subprocess.run(["sha256sum", "--strict", "--quiet", "-c", (case/"input.sha256").resolve()],
                       cwd=case / "input", check=True)
        if family != "csa":
            normalizer.verify(case, mode, normalizer.shape(case))
        receipts[mode] = dict(outputs=normalizer.sha(manifest), check=normalizer.sha(ev/f"{mode}.check"),
                              log=data["modes"][mode]["log_sha256"],
                              readback=normalizer.sha(raw/"output.bin"))
    require(receipts["mixed"]["readback"] == receipts["serial"]["readback"], "DDR mismatch")
    require(int(n) == 2 and data["heads"] == int(heads) and data["history"] == int(length),
            "Expected two full requests")
    data.update(receipts=receipts, lse="DDR" if family == "csa" else "derived from SMEM",
                ordered_ids=int(n)*4*fixture["index_topk"], head_results=int(n)*4*int(heads))
    return data


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(replay, out):
    out.mkdir()
    batches, modes = [], []
    for shape in (HERE/"rtl.txt").read_text().splitlines():
        model = shape.split()[1]
        case = replay / model
        require((case/"shape").read_text().strip() == shape, "Changed profile")
        data = proof(case.resolve())
        (out/f"{model}.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
        cfg = {k: data[k] for k in ("model", "history", "heads", "batch", "ordered_ids", "head_results", "lse")}
        ticks = {m: v["batch_cycles"] for m, v in data["modes"].items()}
        batches.append(dict(**cfg, **ticks, **data["speedup"]))
        for mode, v in data["modes"].items():
            rows = [h["counters"] for h in v["harts"]]
            phases = {f"{k}_{i}": h[k] for i, h in enumerate(rows)
                      for k in ("index_cycles", "list_transfer_cycles", "main_cycles", "join_windows")}
            metrics = {k: v[k] for k in ("batch_cycles", "batch_us", "ctas_per_hart", "scan_rows",
                       "status_cycles", "busy_main_window_union_cycles", "live_main_hart_beats")}
            modes.append(dict(**cfg, mode=mode, **metrics, **phases, **v["traffic"]))
        print("PASS", model, ticks, flush=True)
    require(len(batches) == 7 and len(modes) == 21, "Incomplete replay matrix")
    save(out/"batches.csv", batches)
    save(out/"modes.csv", modes)
    with (out/"SHA256SUMS").open("x") as f:
        for path in sorted(out.iterdir()):
            if path.name != "SHA256SUMS":
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, sep="  ", file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    verify(args.replay, args.output)
