"""Stage the SM120 kernels and a verified upstream SGLang source file."""

import argparse
import hashlib
import json
from pathlib import Path

SGLANG_SHA256 = "81e96c4a21c609ad55f97e3238c8ef8bb28b877a16a11617fb69c6518a08fce1"


def stage(sglang, output):
    here = Path(__file__).resolve().parent
    kernels = here.parents[4] / "sm120/kernels"
    inputs = [kernels / "dsa" / name for name in ("dsa.py", "dsa_native.py", "dsa_sglang.py")]
    inputs.extend(kernels / "csa" / name for name in ("batch.py", "prep.py", "reference.py"))
    inputs.append(here / "capture.py")
    blobs = {path.name: path.read_bytes() for path in inputs}
    blobs["dsa_sglang_upstream.py"] = sglang.read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()}
    if hashes["dsa_sglang_upstream.py"] != SGLANG_SHA256:
        raise ValueError("SGLang source mismatch")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in blobs.items():
        (output / name).write_bytes(data)
    (output / "sources.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sglang", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    stage(args.sglang, args.output)
