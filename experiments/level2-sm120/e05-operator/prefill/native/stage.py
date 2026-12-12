"""Stage a single immutable source directory from the E01 driver and this checkout."""

import argparse
import hashlib
import json
from pathlib import Path

E01 = {
    "bench_common.py": "bfaf8b970238bc3ce2f7e28cc3408d9f1894ca47726b98a454ae92058ffd55bf",
    "dsa.py": "951a6d83b3cab16c23446a295da82c758f05417dc2606b1b72847265e1b66dbf",
    "dsa_native.py": "fe2e6d6e380693935723b1546e87e0e2d47f617074726a9e3c9a1c7821359d9a",
    "dsa_sglang.py": "6a60b402ed89d1379e125207cc47accc25706a9c798ec40c0559614118f49467",
    "dsa_sglang_upstream.py": "81e96c4a21c609ad55f97e3238c8ef8bb28b877a16a11617fb69c6518a08fce1",
}


def stage(driver, output):
    here = Path(__file__).resolve().parent
    csa = here.parents[3] / "level1-rtx5090/shared-baseline"
    inputs = [driver / name for name in E01]
    inputs.extend(csa / name for name in ("batch.py", "prep.py", "reference.py"))
    inputs.append(here / "capture.py")
    blobs = {path.name: path.read_bytes() for path in inputs}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()}
    for name, digest in E01.items():
        if hashes[name] != digest:
            raise ValueError(f"E01 source mismatch for {name}")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in blobs.items():
        (output / name).write_bytes(data)
    (output / "sources.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--driver", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    stage(args.driver, args.output)
