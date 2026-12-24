"""Generate scanner predictions with no counter or concurrent timing input."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from pathlib import Path
import subprocess

MODELS = "M0 M1 M2 M3 M4 M5 fifo ways8 ways32 no_merge cap48 cap80 private aligned sample8 sample128".split()
HEADER = "case,variant,lr,dr,unique,k_reads,k_fills,k_hits,k_joined,k_retries,bg_reads,bg_fills,blocked,seconds"
FULL = {"C008q40", "C060q40", "C068q40", "C096q24", "C128q40"}


def source(r):
    return ' '.join([r[f] for f in ("key_bytes", "base_byte", "start_cycles", "half_period",
                                     "request", "cohort")] + [str(int(r["kind"] == "bg"))])


def run(engine, sources, out, workers, diagnostic, mode):
    inputs = defaultdict(list)
    with sources.open() as f:
        for r in csv.DictReader(f):
            inputs[r["case"]].append(source(r))
    if not inputs:
        raise ValueError("Empty trace")
    def execute(name):
        seq = inputs[name]
        models = [mode] if mode else ["M5"] if diagnostic else MODELS + (["full"] if name in FULL else [])
        body = "".join(f"{name} {m} {len(seq)}\n"+"\n".join(seq)+"\n" for m in models)
        proc = subprocess.run([engine.resolve()], input=body, capture_output=True, text=True)
        if proc.returncode or len(proc.stdout.splitlines()) != len(models):
            raise ValueError((name, proc.returncode, proc.stderr))
        return proc.stdout
    with out.open("x") as f, ThreadPoolExecutor(workers) as pool:
        print(HEADER, file=f)
        for lines in pool.map(execute, inputs):
            f.write(lines)
            f.flush()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for path in ("engine","sources","out"):
        a.add_argument("--"+path, type=Path, required=True)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--diagnostic", action="store_true")
    a.add_argument("--mode", choices=MODELS)
    run(**vars(a.parse_args()))
