"""Check causal Top-K against dense Lite scores and persist the original token IDs."""

import hashlib
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


def check_topk(scores, ids):
    """The lowest-ranked selected (score, ID) must have exactly K-1 better pairs."""
    if (
        scores.ndim != 2
        or ids.ndim != 2
        or scores.shape[0] != ids.shape[0]
        or not ids.size
        or scores.dtype != np.float32
        or ids.dtype != np.int32
    ):
        raise ValueError("Expected FP32 scores and matching int32 IDs")
    rows, length = scores.shape
    for i, (row, chosen) in enumerate(zip(scores, ids, strict=True)):
        end = length - rows + i + 1
        if (
            not np.isfinite(row).all()
            or chosen[0] < 0
            or chosen[-1] >= end
            or (chosen[1:] <= chosen[:-1]).any()
        ):
            raise ValueError(f"Invalid scores or shortlist at row {i}")
        # IDs increase, so the first minimum loses ties against all later minima.
        worst = chosen[row[chosen].argmin()]
        cutoff = row[worst]
        better = np.count_nonzero(row[:end] > cutoff) + np.count_nonzero(
            row[worst + 1 : end] == cutoff
        )
        if better != len(chosen) - 1:
            raise ValueError(f"Wrong Top-K at row {i}")


def save_ids(file, data):
    # Deltas can exceed 65535 at 128 Ki. Avoid any narrowing there.
    delta = np.diff(data, axis=1, prepend=np.zeros((len(data), 1), dtype=np.int32))
    assert delta.min() >= 0
    delta = delta.astype("<u4" if delta.max() > 65535 else "<u2")
    assert np.array_equal(delta.cumsum(axis=1, dtype=np.int32), data)
    with (
        ZipFile(file, "x", compression=ZIP_DEFLATED, compresslevel=1) as z,
        z.open("delta.npy", "w") as f,
    ):
        np.save(f, delta, allow_pickle=False)
    return {
        "file": file.name,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "dtype": delta.dtype.str,
    }
