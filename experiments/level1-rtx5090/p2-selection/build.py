"""Compile isolated experiment variants using the installed FlashInfer SM120 JIT's Ninja flags."""

import argparse
import hashlib
from pathlib import Path
import subprocess

ROLE = {"stock": 0, "bypass": 1, "trace": 2, "replay": 3, "read": 4, "dump": 5,
        "stock_sink": 6, "replay_sink": 7, "paced_read": 4, "paced_selector": 7}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csrc", type=Path)
    parser.add_argument("stock_build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("role", choices=ROLE)
    args = parser.parse_args()
    out = (args.output / args.role).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, checksum in [
        ("binding.cu", "9e1cb04e0892bc1d0e67cf2d941ae4de0f364926708739437527ca76b0e80204"),
        ("sm120_dsa_indexer.cuh", "94d4f8eaffed51dd165b0c9dcc1f62c5e565691d673974ac982408deca752361"),
    ]:
        source = (args.csrc / name).read_bytes()
        assert hashlib.sha256(source).hexdigest() == checksum, name
        (out / name).write_bytes(source)
    subprocess.run(["patch", "-s", "-p1", "-i", str(Path(__file__).with_name("indexer.patch").resolve())],
                   cwd=out, check=True)
    if args.role.startswith("paced_"):
        subprocess.run(["patch", "-s", "-p1", "-i", str(Path(__file__).with_name("rate.patch").resolve())],
                       cwd=out, check=True)
    # Compile the stock score kernels byte-for-byte from the installed header.
    if args.role == "stock":
        (out / "sm120_dsa_indexer.cuh").write_bytes((args.csrc / "sm120_dsa_indexer.cuh").read_bytes())
    ninja = (args.stock_build / "build.ninja").read_text()
    ninja = ninja.replace(str(args.stock_build.resolve()), str(out))
    ninja = ninja.replace(str(args.csrc.resolve() / "binding.cu"), str(out / "binding.cu"))
    ninja = ninja.replace("cuda_post_cflags =", f"cuda_post_cflags = -DP2_ROLE={ROLE[args.role]}")
    (out / "build.ninja").write_text(ninja)
    subprocess.run(["ninja", "-C", str(out)], check=True)


if __name__ == "__main__":
    main()
