#!/usr/bin/env python3
"""Audit materialized E1 request files and the request-local to batch-global address mapping."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify_files(directory, entries):
    for name, spec in entries.items():
        path = directory / name
        if path.stat().st_size != spec["bytes"]:
            raise ValueError(f"Size mismatch for {path}")
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != spec["sha256"]:
            raise ValueError(f"Digest mismatch for {path}")


def verify_request(directory, manifest, b):
    m = json.loads((directory / "meta.json").read_text())
    if (m["request"], m["batch"], m["length"], m["seed"], m["Q"], m["N_c"]) != (
            b, manifest["batch"], manifest["length"], manifest["seed"], 1024, manifest["length"] // 4):
        raise ValueError(f"Unexpected request or shape in {directory}")
    verify_files(directory, m["tensors"])
    checked = manifest["validation"][b]
    if checked["rows"] != 1024 or checked["attention"]["fp8_weight_bound_violations"]:
        raise ValueError(f"Missing E1 numerical coverage in {directory}")
    for name, key in (("ref_ids.bin", "ids_sha256"), ("native_out.bin", "output_sha256")):
        if checked[key] != m["tensors"][name]["sha256"]:
            raise ValueError(f"Native replay changed {directory / name}")

    def read(name):
        return np.fromfile(directory / (name + ".bin"), dtype="<i4")

    ends = np.arange(m["length"] - 1023, m["length"] + 1, dtype="<i4")
    np.testing.assert_array_equal(read("n_visible"), ends // 4)
    np.testing.assert_array_equal(read("local_cnt"), np.full(1024, 128))
    ids = read("ref_ids").reshape(1024, 512)
    if (np.diff(ids, axis=1) <= 0).any() or (ids < 0).any() or (ids >= ends[:, None] // 4).any():
        raise ValueError(f"Invalid or noncausal Top-512 in {directory}")
    for kind, logical, pages in (("main", ends[:, None] - np.arange(128, 0, -1), 18),
                                 ("extra", ids, m["N_c"] // 64)):
        table = read("table_" + kind)
        np.testing.assert_array_equal(table[:-pages], np.full(len(table) - pages, -1))
        np.testing.assert_array_equal(np.sort(table[-pages:]), np.arange(pages))
        slot = table[logical // 64] * 64 + logical % 64
        if (slot < 0).any() or (slot >= 64 * pages).any():
            raise ValueError(f"Out-of-pool access in {directory}")
        if kind == "main":
            np.testing.assert_array_equal(read("ref_local"), slot.ravel())
            np.testing.assert_array_equal(read("local_map"), slot.ravel() + m["N_c"])
        else:
            np.testing.assert_array_equal(read("ref_extra"), slot.ravel())
            np.testing.assert_array_equal(read("token_map")[ids], slot)
            # The E1 batch kernel reports a slot relative to the entire compressed pool.
            global_slots = (slot + b * m["N_c"]).astype("<i4")
            if hashlib.sha256(global_slots).hexdigest() != checked["slots_sha256"]:
                raise ValueError(f"Batch-global slot mismatch in {directory}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--require-archive-match", action="store_true")
    a = p.parse_args()
    manifest = json.loads((a.root / "manifest.json").read_text())
    if manifest["status"] not in ("ok", "diagnostic") or manifest["emitted"] == "none":
        raise ValueError("Incomplete or non-materialized bundle")
    if a.require_archive_match and not (
            manifest.get("archive_input_match") and manifest.get("archive_replay_match")):
        raise ValueError("Archive input or replay mismatch")
    prep = a.root / "prep"
    if prep.exists():
        verify_files(prep, json.loads((prep / "meta.json").read_text()))
    n = manifest["batch"] if manifest["emitted"] == "all" else 1
    for b in range(n):
        verify_request(a.root / f"request-{b:03d}", manifest, b)
    print(json.dumps(dict(root=str(a.root), verified_requests=n, ids=n * 1024 * 512,
                          local_slots=n * 1024 * 128, archive_status=manifest["status"])))


if __name__ == "__main__":
    main()
