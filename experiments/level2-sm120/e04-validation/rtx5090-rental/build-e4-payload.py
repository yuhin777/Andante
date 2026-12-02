"""Assemble the portable query-zero replay from the verified ProArt captures."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


MANIFESTS = {
    713: "c4b96c16049ada76a318a64b6db9db04960d77cb3839c5b55dcccd6751ca73fc",
    714: "55fb150e2d92a0fc5517f1178a182f572c58abab16b42e223dc8efa380782c25",
}
# Byte counts read by attention_row.cu, including both complete KV pools.
PREFIX_BYTES = {
    "query": 64 * 512 * 2,
    "pool_main": 18 * 64 * 584,
    "pool_extra": 512 * 64 * 584,
    "local": 128 * 4,
    "extra": 512 * 4,
    "lens": 4,
    "counts": 4,
    "sink": 64 * 4,
    "out": 64 * 512 * 2,
}


def sha256(path):
    with path.open("rb") as reader:
        digest = hashlib.sha256()
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def assemble(replay, timing, destination):
    destination.mkdir(parents=True)
    sources = destination / "relink"
    sources.mkdir()
    for origin, target, expected in (
        (timing / "native-713/attention_row", destination / "attention_row",
         "b8a95939acac12a6378fe2048f0d3c94ae62fab832040e1024004e1e7d5ab9b8"),
        (replay / "bin-sink/attention.o", sources / "attention.o",
         "da53c06a11971931fc81f7a7bc4ffce280bce1b5948cb6f961d0ec7e20658fcb"),
        (replay / "replay/attention_row.cu", sources / "attention_row.cu",
         "265f0f7558fdc0c921c2d2f244d4d3630788c7372b35724eb24f720a01f66223"),
        (timing / "time_row.cu", sources / "time_row.cu",
         "9d66d9f4a00644dc0a1c6b41d13a3119d2affd5160c776edf1500aab67195d61"),
    ):
        verify(origin, expected)
        shutil.copy2(origin, target)
    shutil.copy2(timing / "extract_trace.py", destination)
    shutil.copy2(timing / "native-713/compiler.txt", sources)
    for seed, expected_manifest in MANIFESTS.items():
        capture = replay / f"captures/seed-{seed}"
        manifest_path = capture / "manifest.json"
        verify(manifest_path, expected_manifest)
        manifest = json.loads(manifest_path.read_text())
        if manifest["shape"]["seed"] != seed:
            raise ValueError(f"Unexpected capture seed in {manifest_path}")
        folder = destination / capture.name
        folder.mkdir()
        for name, size in PREFIX_BYTES.items():
            entry = manifest["tensors"][name]
            origin = capture / entry["file"]
            verify(origin, entry["sha256"])
            with origin.open("rb") as reader:
                prefix = reader.read(size)
            if len(prefix) != size:
                raise ValueError(f"Short input {origin}")
            (folder / f"{name}.bin").write_bytes(prefix)
        (folder / "source-manifest.sha256").write_text(expected_manifest + "\n")
    checks = [f"{sha256(path)}  {path.relative_to(destination)}\n"
              for path in sorted(destination.rglob("*")) if path.is_file()]
    (destination / "SHA256SUMS").write_text("".join(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Replay root with captures/ and bin-sink/")
    parser.add_argument("timing", type=Path, help="Calibration root with native-713/ and time_row.cu")
    parser.add_argument("destination", type=Path, help="New payload/e4 directory")
    args = parser.parse_args()
    assemble(args.replay, args.timing, args.destination)
