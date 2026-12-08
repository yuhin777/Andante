"""Check the archived tensor and Triton input identities before E4 replay."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def verify(directory):
    manifest = directory / "manifest.json"
    data = json.loads(manifest.read_text())
    shape = data["shape"]
    if tuple(shape[key] for key in ("batch", "length", "rows", "top_k")) != (1, 131072, 1024, 512):
        raise ValueError(f"Wrong replay shape: {shape}")
    if data["first"] != 130048 or data["endian"] != "little":
        raise ValueError("Wrong causal origin or byte order")
    # The C++ adapter constructs these three small metadata arrays from the
    # fixed shape, as in the FlashInfer call. Confirm the captured bytes agree.
    for name, packed in (("qb", struct.pack("<ii", 0, 1024)),
                         ("kb", struct.pack("<ii", 0, 32768)),
                         ("offset", struct.pack("<q", 130048))):
        if (directory / data["tensors"][name]["file"]).read_bytes() != packed:
            raise ValueError(f"Wrong row metadata for {name}")
    entries = dict(data["tensors"])
    for name, shared in (("count_ids", 16), ("map_batch", 0)):
        kernel = data["kernels"][name]
        if (kernel["grid"], kernel["threads_per_block"], kernel["shared_bytes"]) != ([1024], 128, shared):
            raise ValueError(f"Wrong {name} launch")
        for kind in ("ptx", "cubin"):
            entries[f"{name}.{kind}"] = kernel[kind]
    for entry in entries.values():
        path = directory / entry["file"]
        if "bytes" in entry and path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Wrong byte count for {path}")
        if digest(path) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
    return {"seed": shape["seed"], "verified_files": len(entries), "manifest_sha256": digest(manifest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    print(json.dumps(verify(parser.parse_args().capture), indent=2))
