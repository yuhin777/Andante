#!/usr/bin/env python3
"""Run one self-checking CSA image against the production cluster."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

HERE = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = f"c{args.cores}i{int(args.mode == 'idx' or args.enable_idx)}"
    sim = args.build.resolve() / cfg / "obj" / "Vtb_csa"
    host = args.build.resolve() / "fixture"
    shape = [args.history, args.rows, args.cores]
    data = shape + [int(not args.index_only), int(args.ties)]
    ctas = max(args.rows // args.cores, 1) if args.mode == "native" else 1
    flags = [f"-DREDUCE_WARPS={args.workers}", f"-DDIRECT={int(not args.staged)}",
             f"-DCSA_TOPK_COMPACT={int(not args.rescan)}", f"-DSERIAL_PIPE={int(args.serial)}",
             f"-DPREFETCH_IDX={int(not args.serial)}", f"-DFULL={int(not args.index_only)}"]
    if args.attn_batches != 4 and not args.index_only:
        flags.append(f"-DATTN_BATCHES={args.attn_batches}")
        data.append(args.attn_batches)
    commands = [
        [HERE / "image.sh", out, *shape, args.mode, *flags],
        [host, "prepare", out, *data],
        [sim, out, out, out, ctas],
        [host, args.mode, out, *data],
    ]
    manifest = dict(vars(args), config=cfg, started=time.time(), status="running",
                    commands=[shlex.join(map(str, cmd)) for cmd in commands],
                    sources={p.name: sha(p) for p in sorted(HERE.iterdir())
                             if p.suffix in {".S", ".h", ".ld", ".cpp", ".sv", ".sh"}},
                    executable=sha(sim), fixture=sha(host))
    report = out / "run.json"

    def record():
        report.write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    record()
    try:
        for cmd, logfile in zip(commands, ("build.log", "input.log", "events.log", "check.log")):
            with (out / logfile).open("w") as log:
                subprocess.run(list(map(str, cmd)), stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest.update(status="pass", hashes={name: sha(out / name)
                        for name in ("code.bin", "input.bin", "output.bin", "events.log", "check.log",
                                     *(f"{kind}{h}.bin" for h in range(args.cores)
                                       for kind in ("scores", "copies")))})
        if not args.keep_ddr:
            for name in ("input.bin", "output.bin"):
                (out / name).unlink()
    except BaseException:
        manifest["status"] = "failed"
        raise
    finally:
        manifest.update(finished=time.time())
        record()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path, help="fixture and cNiI/obj/Vtb_csa build root")
    p.add_argument("output", type=Path, help="fresh per-run directory")
    p.add_argument("mode", choices=("native", "idx"))
    p.add_argument("history", type=int)
    p.add_argument("--cores", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--rows", type=int, default=1)
    p.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--attn-batches", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument("--enable-idx", action="store_true", help="native ISA on an IDX-enabled build")
    p.add_argument("--index-only", action="store_true")
    p.add_argument("--staged", action="store_true", help="route windows through shared memory")
    p.add_argument("--rescan", action="store_true", help="disable candidate compaction")
    p.add_argument("--serial", action="store_true", help="serialize blocks or disable IDX lookahead")
    p.add_argument("--ties", action="store_true", help="zero all index weights")
    p.add_argument("--keep-ddr", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
