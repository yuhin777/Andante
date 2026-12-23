"""Run the missing fixed-concurrency E5 shapes on one designated RTX 5090."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

from extension import BATCHES, NEW_SHAPES


def plan(shapes):
    available = {f"{m}-{n}": (m, n) for m, n in NEW_SHAPES}
    selected = shapes or list(available)
    if len(set(selected)) != len(selected) or set(selected) - available.keys():
        raise ValueError("Expected distinct additional profile-length pairs")
    return [dict(name=m, context=n, batch=BATCHES[n]) for m, n in (available[key] for key in selected)]


def measure(root, uuid, item):
    name, n, batch = item["name"], item["context"], item["batch"]
    bundle = root / "bundle"
    run = root / f"{name}-{n}"
    run.mkdir()
    gpu = [sys.executable, "-B", "-u", str(bundle / "benchmark.py"),
           "--uuid", uuid, "--workload", name, "--context", str(n)]
    audit = [sys.executable, "-B", str(root / "extension.py"), "--bundle", str(bundle),
             "--uuid", uuid, "--model", name, "--context", str(n), "--development", str(run)]
    frozen = run / "frozen.json"
    confirm = run / "confirm"

    def execute(tier, offset, dest, *counts):
        print(name, n, tier, offset, *counts, flush=True)
        subprocess.run([*gpu, "--tier", tier, "--offset", str(offset), "--output", str(dest),
                        "--counts", *map(str, counts)], check=True)

    execute("check", 100000, run / "check", 1)
    execute("pilot", 0, run / "pilot", 1, batch)
    frozen.write_bytes(subprocess.check_output(audit))
    frozen.chmod(0o444)
    pins = (frozen, root / "plan.json", root / "extension.py", bundle / "manifest.json")

    def checksums():
        return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in pins}

    seal = checksums()
    (run / "freeze.json").write_text(json.dumps(seal, indent=2) + "\n")
    for offset in (200000, 300000, 400000):
        if checksums() != seal:
            raise ValueError("Frozen E5 configuration changed")
        execute("confirm", offset, confirm / str(offset), 1, batch)
        report = subprocess.check_output([*audit, "--freeze", str(frozen), "--confirm", str(confirm),
                                          "--through", str(offset)])
        (run / f"{offset}-audit.json").write_bytes(report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--uuid")
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--shapes", nargs="+", help="Run a subset, e.g. ax-131072 glm-1048576")
    args = cli.parse_args()
    items = plan(args.shapes)
    if args.plan:
        print(json.dumps(items, indent=2))
        return
    if not (args.bundle and args.output and args.uuid and __debug__):
        cli.error("Supply --bundle, --output and --uuid with Python assertions enabled")
    root = args.output.resolve()
    if root.is_relative_to(args.bundle.resolve()):
        cli.error("Store outputs outside the immutable bundle")
    root.mkdir()
    shutil.copytree(args.bundle, root / "bundle")
    shutil.copy2(Path(__file__).with_name("extension.py"), root)
    shutil.copy2(__file__, root)
    sys.path.insert(0, str(root / "bundle"))
    import suite
    manifest = suite.validate(root / "bundle")
    # Release the CUDA context before starting the timed subprocesses.
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys, suite; suite.check_board(sys.argv[1])", args.uuid],
                   cwd=root / "bundle", check=True)
    config = dict(shapes=items, uuid=args.uuid, manifest=manifest, steady="pipeline", stages="serial",
                  offsets=suite.OFFSETS, spare="one")
    (root / "plan.json").write_text(json.dumps(config, indent=2) + "\n")
    failures = []
    for item in items:
        try:
            measure(root, args.uuid, item)
        except (subprocess.CalledProcessError, ValueError) as exc:
            failures.append(dict(**item, error=str(exc)))
            (root / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
            print("Failed", item, exc, file=sys.stderr, flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} E5 shapes failed. See failures.json.")


if __name__ == "__main__":
    main()
