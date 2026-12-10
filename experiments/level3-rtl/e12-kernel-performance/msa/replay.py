#!/usr/bin/env python3
"""Run one self-checking OpenBPU4 MiniMax MSA (mode=0) image against the cluster."""
import argparse
import json
from pathlib import Path
import platform
import shlex
import subprocess
import time

from build import records, sha

HERE = Path(__file__).resolve().parent


def run(args):
    if args.jobs is None:
        args.jobs = args.cores
    if not (1 <= args.rows <= 32):
        raise ValueError(f"invalid MSA row count: {args.rows}")
    if not (0 <= args.blocks <= 128):
        raise ValueError(f"invalid MSA block count: {args.blocks}")
    if not ((args.jobs == 1 or (args.jobs >= args.cores and args.jobs % args.cores == 0))
            and args.jobs <= 16):
        raise ValueError(f"invalid MSA job count: {args.jobs} for cores={args.cores}")
    if not (1 <= args.k_sel <= 16):
        raise ValueError(f"invalid K_SEL: {args.k_sel}")

    out = args.output.resolve()
    cfg = f"c{args.cores}i{int(args.mode == 'idx' or args.enable_idx)}"
    sim = args.build.resolve() / cfg / "obj" / "Vtb_msa"
    host = args.build.resolve() / "fixture"
    provenance = records(args.build, cfg)
    out.mkdir(parents=True, exist_ok=False)
    shape = [args.blocks, args.rows, args.cores, args.jobs]
    data = [*shape, int(not args.index_only), int(args.ties), int(args.distinct_kv)]
    flags = [
        f"-DFULL={int(not args.index_only)}",
        f"-DSERIAL_PIPE={int(args.serial)}",
        f"-DDISTINCT_KV={int(args.distinct_kv)}",
    ]
    if args.k_sel != 4 and not args.index_only:
        flags.append(f"-DK_SEL={args.k_sel}")
        data.append(args.k_sel)

    commands = [
        [HERE / "image.sh", out, *shape, args.mode, *flags],
        [host, "prepare", out, *data],
        [sim, out, out, out, 1],
        [host, args.mode, out, *data],
    ]
    manifest = dict(
        vars(args),
        config=cfg,
        host=platform.node(),
        started=time.time(),
        status="running",
        commands=[shlex.join(map(str, cmd)) for cmd in commands],
        sources={
            p.name: sha(p)
            for p in sorted(HERE.iterdir())
            if p.suffix in {".S", ".h", ".ld", ".cpp", ".sv", ".sh"}
        },
        ctas_per_core=1,
        build_records=provenance,
        executable=provenance["simulator"]["executable"],
        fixture=provenance["fixture"]["executable"],
    )
    report = out / "run.json"

    def record():
        report.write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    record()
    try:
        for cmd, logfile in zip(commands, ("build.log", "input.log", "events.log", "check.log")):
            with (out / logfile).open("w") as log:
                subprocess.run(list(map(str, cmd)), stdout=log, stderr=subprocess.STDOUT, check=True)
        if records(args.build, cfg) != provenance:
            raise ValueError("build changed during replay")
        tracked = [
            "code.bin", "input.bin", "output.bin", "events.log", "check.log",
            *(f"{kind}{h}.bin" for h in range(args.cores) for kind in ("scores", "copies")),
        ]
        if (out / "copies.txt").exists():
            tracked.append("copies.txt")
        manifest.update(status="pass", hashes={name: sha(out / name) for name in tracked})
        if not args.keep_ddr:
            for name in ("input.bin", "output.bin"):
                (out / name).unlink()
    except BaseException:
        manifest["status"] = "failed"
        raise
    finally:
        manifest.update(finished=time.time())
        record()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path, help="fixture and cNiI/obj/Vtb_msa build root")
    p.add_argument("output", type=Path, help="fresh per-run directory")
    p.add_argument("mode", choices=("native", "idx"))
    p.add_argument("blocks", type=int, help="historical KV blocks (0..128; total J = 128 * blocks)")
    p.add_argument("--cores", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--rows", type=int, default=8, help="query rows per MSA job (1..32)")
    p.add_argument("--jobs", type=int, default=None, help="total MSA jobs across cores (default: cores)")
    p.add_argument("--k-sel", type=int, default=4, help="selected blocks per row including forced block")
    p.add_argument("--enable-idx", action="store_true", help="native ISA on an IDX-enabled build")
    p.add_argument("--index-only", action="store_true")
    p.add_argument("--distinct-kv", action="store_true", help="use per-core independent KV pools")
    p.add_argument("--serial", action="store_true", help="disable IDX descriptor lookahead")
    p.add_argument("--ties", action="store_true", help="repeat block-0 keys across all blocks to force ties")
    p.add_argument("--keep-ddr", action="store_true")
    return p


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
