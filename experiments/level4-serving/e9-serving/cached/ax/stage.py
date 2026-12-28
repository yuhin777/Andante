"""Stage one A.X-K2 kit from the tracked Native driver and local E4 request fingerprints.

Run with --sglang FILE --operators E4_RESULTS --output NEW_KIT. The common and
Native captures use separate PyTorch environments and the same physical GPU.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[3] / "level2-sm120/e4-operator/native"


def references(operators, destination):
    sys.path.insert(0, str(NATIVE))
    import batched
    import benchmark
    import prepared

    anchors = operators / "20261221-native-batched/matrixa/reference"
    sweep = operators / "20261221-serial-sweep/fetch-fill-ax/artifacts/data"
    destination.mkdir()
    for offset in benchmark.HOLDOUT:
        for length in (131072, 262144):
            key = Path(str(offset)) / str(length) / "ax"
            previous = json.loads((anchors / key / "requests.json").read_bytes())
            if len(previous) != prepared.counts(length)[-1]:
                raise ValueError(f"Missing reference requests for {key}")
            # At the shorter length only a prefix was recorded by the four-arm study.
            requests = []
            for i in range(8):
                row = json.loads((sweep / key / f"request{i}.json").read_bytes())["record"]
                if (row["workload"], row["context"], row["rows"], row["seed"]) != (
                    "ax", length, 1024, 20261210 + offset + 97 * i
                ):
                    raise ValueError(f"Unexpected request {key}/{i}")
                requests.append({k: row[k] for k in batched.MATCH})
            batched.confirm_identity(requests[:len(previous)], previous)
            batched.confirm_identity(requests, requests)
            (destination / f"{length}-{offset}.json").write_text(json.dumps(requests, indent=2))


def stage(sglang, operators, output):
    output.mkdir(parents=True)
    references(operators, output / "refs")
    subprocess.run([sys.executable, "-B", NATIVE / "batched.py", "stage", sglang, output / "bundle"],
                   check=True)
    for name in ("ax_common.py", "ax_fp8.py", "convert.py", "worker.py", "run.sh"):
        shutil.copy2(HERE / name, output / name)
    files = sorted(p for p in output.rglob("*") if p.is_file())
    with (output / "inputs.sha256").open("x") as manifest:
        for path in files:
            print(sha256(path.read_bytes()).hexdigest(), path.relative_to(output), sep="  ", file=manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sglang", type=Path, required=True, help="Pinned upstream source for Native staging")
    cli.add_argument("--operators", type=Path, required=True, help="Archived E4 operator results directory")
    cli.add_argument("--output", type=Path, required=True, help="Unused directory for the GPU kit")
    args = cli.parse_args()
    stage(args.sglang, args.operators, args.output)
