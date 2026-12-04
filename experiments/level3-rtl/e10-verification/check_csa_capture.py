"""Check the finite 128 Ki CSA fixture against an independent exact score oracle."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_array(directory, manifest, name, dtype):
    entry = manifest[name]
    data = (directory / entry["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Checksum mismatch for {name}")
    return np.frombuffer(data, dtype=dtype).reshape(entry["shape"])


def doubled_vectors(packed, scales):
    # Twice each E2M1 coordinate, including its scale, is an exact integer here.
    if not np.isin(scales, [127, 128]).all():
        raise ValueError("Fixture requires UE8M0 factors of one or two")
    magnitude = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.int8)
    decode = np.concatenate((magnitude, -magnitude))
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*packed.shape[:-1], 128)
    factors = (scales - 126).repeat(32, axis=-1)
    return decode[codes].astype(np.float32) * factors


def physical_slots(ids, pages):
    page, offset = np.divmod(ids, 64)
    return pages[page] * 64 + offset


def check_capture(trace_path):
    directory = trace_path.with_suffix(".inputs")
    manifest = json.loads((directory / "manifest.json").read_text())

    def array(name, dtype):
        return load_array(directory, manifest, name, dtype)

    keys = doubled_vectors(array("k", "u1"), array("k_scales", "u1"))
    queries = doubled_vectors(array("q", "u1"), array("q_scales", "u1"))
    weights = 2 * array("weights", "<f4")
    if not np.isin(weights, [-2, -1, 0, 1, 2]).all():
        raise ValueError("Fixture requires signed half-integer weights of magnitude at most one")
    ids, counts = array("ids", "<i4"), array("counts", "<i4")
    global_pages, local_pages = array("extra_pages", "<i4"), array("main_pages", "<i4")
    rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
    if queries.shape != (128, 64, 128) or keys.shape != (32768, 128) or len(rows) != 128:
        raise ValueError("Expected the h128k capture with 128 query rows")

    first_query = 4 * len(keys) - len(rows)
    verified = 0
    for row, item in enumerate(rows):
        end = first_query + row + 1
        if item["absolute_q"] != end - 1:
            raise ValueError(f"Unexpected query position in row {row}")
        visible = min(end // 4, len(keys))
        # Scores are scaled by eight. Even the largest possible absolute sum,
        # 64 * 2 * 128 * 24**2, fits in 24 bits, so binary32 preserves every
        # integer term and partial. This shortcut applies only to this fixture.
        dots = np.maximum(queries[row] @ keys[:visible].T, 0)
        scores = (weights[row, :, None] * dots).sum(axis=0)
        # Stable descending sort over reversed IDs gives the larger ID on ties.
        order = np.argsort(-scores[::-1], kind="stable")
        winners = np.sort(visible - 1 - order[:512])
        local_ids = np.arange(max(0, end - 128), end)
        if (item["query_row"], item["visible_compressed"], item["valid_count"], counts[row]) != (
            row, visible, len(winners), len(winners)
        ):
            raise ValueError(f"Visibility or count mismatch in row {row}")
        np.testing.assert_array_equal(winners, ids[row, :len(winners)], err_msg=f"ID buffer row {row}")
        np.testing.assert_array_equal(winners, item["global_ids"], err_msg=f"Logical IDs row {row}")
        np.testing.assert_array_equal(physical_slots(winners, global_pages), item["global_slots"],
                                      err_msg=f"Global slots row {row}")
        np.testing.assert_array_equal(physical_slots(local_ids, local_pages), item["local_slots"],
                                      err_msg=f"Local slots row {row}")
        verified += len(winners)
    print(f"Checked {len(rows)} rows, {verified} winners and both page maps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="h128k.jsonl with sibling h128k.inputs/")
    check_capture(parser.parse_args().trace)
