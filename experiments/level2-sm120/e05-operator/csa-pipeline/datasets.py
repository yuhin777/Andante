#!/usr/bin/env python3
"""Unified dataset generator for the SM120 CSA producer-consumer overlap suite.

Materializes uniform binary fixture directories directly loadable by C++/CUDA
`driver.cu` across three suites:
  1. `real_checkpoint`: DeepSeek-V4-Flash Layer 2 on Alice (4096-token capture).
  2. `seeded_long_history`: V4-Flash long-context prefill with 64-slot page-permuted
     compact KV pools matching `level1-rtx5090/shared-baseline/batch.py`.
  3. `edge_gate`: Deterministic multi-shard tie, tail, underfill, and slot-wrap gate.

Holdout fixtures (`split == "holdout"`) are strictly guarded and refuse to materialize
unless `--unlock-holdout` is explicitly passed on the command line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

H_IDX = 64
D_IDX = 128
K_TOPK = 512
H_Q = 64
D_QK = 512
WINDOW = 128
PAGE = 64
SM_SCALE = 512 ** -0.5  # 0.04419417382415922
PAD_ID = 0xFFFFFFFF

BIN_FILES = (
    "q_idx.bin",
    "k_idx.bin",
    "weights.bin",
    "n_visible.bin",
    "local_cnt.bin",
    "aq.bin",
    "ak.bin",
    "token_map.bin",
    "local_map.bin",
    "sink.bin",
    "ref_ids.bin",
    "ref_out_fp32.bin",
)

WORKLOAD_SPECS: dict[str, dict[str, Any]] = {
    # --- Suite 1: Real Checkpoint + Real Text (Dev) ---
    "rc-q1-pos4095": {
        "suite": "real_checkpoint",
        "split": "dev",
        "kind": "rc_slice",
        "row_start": 127,
        "row_stop": 128,
        "description": "Single-query negative control at pos=4095 (matches 20261205-b-b20-sim/fixtures/v4).",
    },
    "rc-q4-pos4092": {
        "suite": "real_checkpoint",
        "split": "dev",
        "kind": "rc_slice",
        "row_start": 124,
        "row_stop": 128,
        "description": "Shared-history 4-row batch at pos=4092..4095 (matches 20261205-b-b20-sim/batch/inputs).",
    },
    "rc-q4-priv": {
        "suite": "real_checkpoint",
        "split": "dev",
        "kind": "rc_priv4",
        "description": "Private-history 4-row batch control with invariant MXFP4 sign flips and cyclic KV shifts.",
    },
    "rc-q64-dev": {
        "suite": "real_checkpoint",
        "split": "dev",
        "kind": "rc_slice",
        "row_start": 64,
        "row_stop": 128,
        "description": "Continuous 64-row real-checkpoint prefill chunk at pos=4032..4095.",
    },
    # --- Suite 1: Real Checkpoint + Real Text (Sealed Holdout) ---
    "rc-q64-holdout": {
        "suite": "real_checkpoint",
        "split": "holdout",
        "kind": "rc_slice",
        "row_start": 0,
        "row_stop": 64,
        "description": "Disjoint 64-row real-checkpoint holdout chunk at pos=3968..4031.",
    },
    "rc-q128-holdout": {
        "suite": "real_checkpoint",
        "split": "holdout",
        "kind": "rc_slice",
        "row_start": 0,
        "row_stop": 128,
        "description": "Full 128-row real-checkpoint holdout chunk at pos=3968..4095.",
    },
    "rc-q53-ragged-holdout": {
        "suite": "real_checkpoint",
        "split": "holdout",
        "kind": "rc_slice",
        "row_start": 0,
        "row_stop": 53,
        "description": "Prime-length 53-row ragged holdout chunk at pos=3968..4020.",
    },
    "rc-q8-underfill-holdout": {
        "suite": "real_checkpoint",
        "split": "holdout",
        "kind": "rc_underfill",
        "row_indices": [0, 1, 2, 3, 4, 5, 6, 7],
        "pos_eff": [0, 3, 15, 124, 127, 128, 1020, 2044],
        "description": "Early causal underfill holdout (N_vis = [0, 1, 4, 31, 32, 32, 255, 511] < 512).",
    },
    # --- Suite 2: Seeded Long-History CSA Prefill (Dev) ---
    "lh-32k-q64-dev": {
        "suite": "seeded_long_history",
        "split": "dev",
        "kind": "long_history",
        "length": 32768,
        "rows": 64,
        "seed": 713,
        "description": "Seeded 32K long-history CSA prefill (N_c=8192, Q=64, seed=713).",
    },
    "lh-128k-q64-dev": {
        "suite": "seeded_long_history",
        "split": "dev",
        "kind": "long_history",
        "length": 131072,
        "rows": 64,
        "seed": 713,
        "description": "Seeded 128K long-history CSA prefill (N_c=32768, Q=64, seed=713).",
    },
    # --- Suite 2: Seeded Long-History CSA Prefill (Sealed Holdout) ---
    "lh-64k-q64-holdout": {
        "suite": "seeded_long_history",
        "split": "holdout",
        "kind": "long_history",
        "length": 65536,
        "rows": 64,
        "seed": 92741,
        "description": "Seeded 64K holdout CSA prefill (N_c=16384, Q=64, unseen seed=92741).",
    },
    "lh-128k-q64-holdout": {
        "suite": "seeded_long_history",
        "split": "holdout",
        "kind": "long_history",
        "length": 131072,
        "rows": 64,
        "seed": 92741,
        "description": "Seeded 128K holdout CSA prefill (N_c=32768, Q=64, unseen seed=92741).",
    },
    "lh-256k-q64-holdout": {
        "suite": "seeded_long_history",
        "split": "holdout",
        "kind": "long_history",
        "length": 262144,
        "rows": 64,
        "seed": 92741,
        "description": "Seeded 256K holdout CSA prefill (N_c=65536, Q=64, unseen seed=92741).",
    },
    # --- Suite 3: Edge-Case Functional Gate ---
    "edge-ties-wraparound": {
        "suite": "edge_gate",
        "split": "dev",
        "kind": "edge_ties",
        "seed": 20261206,
        "description": "Engineered Q=20, N_c=2048 cross-shard FP32 score ties, tail traps, underfill, and slot wraparound.",
    },
}


def default_checkpoint_dir() -> Path:
    """Resolve the canonical v4-layer2-4096 checkpoint capture directory."""
    here = Path(__file__).resolve()
    # Check main Andante checkout relative to workspace/<wt>/experiments/... or Andante/experiments/...
    candidates = [
        here.parents[6]
        / "Andante/experiments/level2-sm120/e07-design-space/results/20261205-sm120-placement/checkpoint-control/v4-layer2-4096",
        here.parents[4]
        / "experiments/level2-sm120/e07-design-space/results/20261205-sm120-placement/checkpoint-control/v4-layer2-4096",
    ]
    for path in candidates:
        if (path / "trace.json").is_file():
            return path
    return candidates[0]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype("<u4") << 16).view("<f4")


def f32_to_bf16_bits_rne(values: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 raw uint16 conversion."""
    u32 = np.asarray(values, dtype="<f4").view("<u4")
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    lsb = (u32 >> 16) & 1
    rounded = u32 + 0x7FFF + lsb
    out = np.where(is_nan, (u32 >> 16) | 0x0040, rounded >> 16)
    return out.astype("<u2")


def pack_mxfp4_cpu(values: np.ndarray) -> np.ndarray:
    """Pack [..., 128] float values into [..., 68] uint8 MXFP4 records (cvt.rn.satfinite.e2m1x2.f32)."""
    orig_shape = values.shape[:-1]
    assert values.shape[-1] == D_IDX
    groups = values.astype(np.float64).reshape(-1, 4, 32)
    amax = np.abs(groups).max(axis=-1)
    exp = np.ceil(np.log2(np.maximum(amax, 6.0 * (2.0 ** -126)) / 6.0))
    scales = (exp + 127.0).astype(np.uint8)
    mag = np.abs(groups / np.exp2(exp)[..., None])
    code = np.zeros(mag.shape, dtype=np.uint8)
    for idx, threshold in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        if idx % 2:
            code += (mag >= threshold).astype(np.uint8)
        else:
            code += (mag > threshold).astype(np.uint8)
    code |= np.signbit(groups).astype(np.uint8) << 3
    code = code.reshape(-1, 128)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return np.concatenate([packed, scales], axis=-1).reshape(*orig_shape, 68)


def dequant_mxfp4_cpu(packed68: np.ndarray) -> np.ndarray:
    """Dequantize [..., 68] uint8 MXFP4 records to [..., 128] float64."""
    assert packed68.shape[-1] == 68
    data = packed68[..., :64]
    scales = packed68[..., 64:]
    code = np.stack((data & 0x0F, data >> 4), axis=-1).reshape(*packed68.shape[:-1], 128)
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    vals = lut[code & 7] * np.where(code < 8, 1.0, -1.0)
    scale_f64 = np.repeat(np.exp2(scales.astype(np.float64) - 127.0), 32, axis=-1)
    return vals * scale_f64


def sm120_select_cpu(
    q_idx: np.ndarray,
    k_idx: np.ndarray,
    weights: np.ndarray,
    n_visible: np.ndarray,
    key_stride_rows: int = 0,
    topk: int = K_TOPK,
) -> np.ndarray:
    """Exact SM120 MXFP4 scoring and top-K selector (higher ID wins ties, ascending output)."""
    q_rows = q_idx.shape[0]
    out_ids = np.full((q_rows, topk), PAD_ID, dtype="<u4")
    shared_k_dq = dequant_mxfp4_cpu(k_idx) if key_stride_rows == 0 else None

    for r in range(q_rows):
        nv = int(n_visible[r])
        cnt = min(topk, nv)
        if cnt == 0:
            continue
        k_dq = (
            shared_k_dq[:nv]
            if shared_k_dq is not None
            else dequant_mxfp4_cpu(k_idx[r, :nv])
        )
        q_dq = dequant_mxfp4_cpu(q_idx[r])  # [64, 128]
        dots = np.maximum(q_dq @ k_dq.T, 0.0)  # [64, nv] exact in FP32/FP64
        prods = (dots * weights[r, :, None].astype(np.float64)).reshape(8, 4, 2, nv)
        even = prods[:, :, 0]
        odd = prods[:, :, 1].astype(np.float32).astype(np.float64)
        pairs = (even + odd).astype(np.float32)
        partial = np.zeros_like(pairs[0], dtype=np.float32)
        for tile in range(8):
            partial = partial + pairs[tile]
        score = (partial[0] + partial[1]) + (partial[2] + partial[3])
        order = np.lexsort((-np.arange(nv, dtype=np.int64), -score))
        winners = np.sort(order[:cnt]).astype("<u4")
        out_ids[r, :cnt] = winners
    return out_ids


def attention_oracle_cpu(
    aq: np.ndarray,
    ak: np.ndarray,
    token_map: np.ndarray,
    local_map: np.ndarray,
    n_visible: np.ndarray,
    local_cnt: np.ndarray,
    ref_ids: np.ndarray,
    sink: np.ndarray,
    kv_rows: int,
    kv_stride_rows: int = 0,
    sm_scale: float = SM_SCALE,
) -> np.ndarray:
    """Exact FP64 sink-softmax attention reference cast to FP32 (`[Q, 64, 512]`).

    Matches `paired/prepare_fixtures.py:oracle` byte-for-byte on real-checkpoint cases:
    physical token sequence is `[token_map[valid_ids], local_map[:local_cnt]]`.
    """
    q_rows = aq.shape[0]
    ak_2d = ak.reshape(-1, D_QK)
    tmap_2d = token_map.reshape(q_rows, -1) if kv_stride_rows > 0 else None
    out = np.empty((q_rows, H_Q, D_QK), dtype="<f4")

    for r in range(q_rows):
        valid_k = min(K_TOPK, int(n_visible[r]))
        valid_l = int(local_cnt[r])
        assert 1 <= valid_l <= WINDOW, f"row {r} invalid local_cnt={valid_l}"
        tmap_r = tmap_2d[r] if tmap_2d is not None else token_map
        ak_r = (
            ak_2d[r * kv_stride_rows : r * kv_stride_rows + kv_rows]
            if kv_stride_rows > 0
            else ak_2d
        )
        comp_slots = (
            tmap_r[ref_ids[r, :valid_k].astype(np.int64)]
            if valid_k > 0
            else np.empty(0, dtype="<i4")
        )
        loc_slots = local_map[r, :valid_l]
        assert (loc_slots >= 0).all() and (loc_slots < kv_rows).all()
        if valid_k > 0:
            assert (comp_slots >= 0).all() and (comp_slots < kv_rows).all()
        phys = np.concatenate([comp_slots, loc_slots]).astype(np.int64)

        q_f64 = bf16_bits_to_f32(aq[r]).astype(np.float64)  # [64, 512]
        kv_f64 = bf16_bits_to_f32(ak_r[phys]).astype(np.float64)  # [T, 512]
        for h in range(H_Q):
            logits = kv_f64 @ q_f64[h] * sm_scale
            sink_h = float(sink[h])
            mx = max(float(logits.max()), sink_h)
            w = np.exp(logits - mx)
            denom = w.sum() + math.exp(sink_h - mx)
            out[r, h] = (w @ kv_f64 / denom).astype("<f4")
    return out


def write_fixture(
    dest: Path,
    *,
    name: str,
    suite: str,
    split: str,
    q_idx: np.ndarray,
    k_idx: np.ndarray,
    weights: np.ndarray,
    n_visible: np.ndarray,
    local_cnt: np.ndarray,
    aq: np.ndarray,
    ak: np.ndarray,
    token_map: np.ndarray,
    local_map: np.ndarray,
    sink: np.ndarray,
    ref_ids: np.ndarray,
    ref_out_fp32: np.ndarray,
    n_c: int,
    kv_rows: int,
    key_stride_rows: int = 0,
    kv_stride_rows: int = 0,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate shapes/dtypes and write all binary artifacts + `meta.json`."""
    dest.mkdir(parents=True, exist_ok=True)
    q_rows = int(q_idx.shape[0])

    expected_k_shape = (q_rows, n_c, 68) if key_stride_rows > 0 else (n_c, 68)
    expected_ak_rows = q_rows * kv_rows if kv_stride_rows > 0 else kv_rows
    expected_tmap_shape = (q_rows, n_c) if kv_stride_rows > 0 else (n_c,)

    arrays: dict[str, tuple[np.ndarray, str, tuple[int, ...]]] = {
        "q_idx.bin": (np.ascontiguousarray(q_idx, dtype=np.uint8), "u1", (q_rows, H_IDX, 68)),
        "k_idx.bin": (np.ascontiguousarray(k_idx, dtype=np.uint8), "u1", expected_k_shape),
        "weights.bin": (np.ascontiguousarray(weights, dtype="<f4"), "<f4", (q_rows, H_IDX)),
        "n_visible.bin": (np.ascontiguousarray(n_visible, dtype="<u4"), "<u4", (q_rows,)),
        "local_cnt.bin": (np.ascontiguousarray(local_cnt, dtype="<u4"), "<u4", (q_rows,)),
        "aq.bin": (np.ascontiguousarray(aq, dtype="<u2"), "<u2", (q_rows, H_Q, D_QK)),
        "ak.bin": (np.ascontiguousarray(ak, dtype="<u2"), "<u2", (expected_ak_rows, D_QK)),
        "token_map.bin": (np.ascontiguousarray(token_map, dtype="<i4"), "<i4", expected_tmap_shape),
        "local_map.bin": (np.ascontiguousarray(local_map, dtype="<i4"), "<i4", (q_rows, WINDOW)),
        "sink.bin": (np.ascontiguousarray(sink, dtype="<f4"), "<f4", (H_Q,)),
        "ref_ids.bin": (np.ascontiguousarray(ref_ids, dtype="<u4"), "<u4", (q_rows, K_TOPK)),
        "ref_out_fp32.bin": (
            np.ascontiguousarray(ref_out_fp32, dtype="<f4"),
            "<f4",
            (q_rows, H_Q, D_QK),
        ),
    }

    digests: dict[str, str] = {}
    for fname in BIN_FILES:
        arr, _, exp_shape = arrays[fname]
        if arr.shape != exp_shape:
            raise ValueError(f"{name}/{fname}: shape {arr.shape} != expected {exp_shape}")
        fpath = dest / fname
        arr.tofile(fpath)
        digests[fname] = sha256_file(fpath)

    meta: dict[str, Any] = {
        "name": name,
        "suite": suite,
        "split": split,
        "Q": q_rows,
        "N_c": int(n_c),
        "K": K_TOPK,
        "H_idx": H_IDX,
        "D_idx": D_IDX,
        "H_q": H_Q,
        "D_qk": D_QK,
        "kv_rows": int(kv_rows),
        "key_stride_rows": int(key_stride_rows),
        "kv_stride_rows": int(kv_stride_rows),
        "sm_scale": SM_SCALE,
    }
    if provenance:
        meta["provenance"] = provenance
    meta["sha256"] = digests

    (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _load_checkpoint_capture(ckpt_dir: Path) -> dict[str, Any]:
    trace_path = ckpt_dir / "trace.json"
    trace = json.loads(trace_path.read_text())

    def read_tensor(key: str) -> np.ndarray:
        spec = trace["tensors"][key]
        raw = (ckpt_dir / spec["file"]).read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != spec["sha256"]:
            raise ValueError(f"Checkpoint tensor {key} SHA-256 mismatch: {actual_sha}")
        dtype = "<u2" if spec["dtype"] == "torch.bfloat16" else "<f4"
        return np.frombuffer(raw, dtype=dtype).reshape(spec["shape"])

    q_bf16 = read_tensor("q")[0]  # [128, 64, 128] u16
    k_bf16 = read_tensor("k")[0]  # [1024, 128] u16
    w_bf16 = read_tensor("weights")[0]  # [128, 64] u16
    aq_bf16 = read_tensor("attention_q")[0]  # [128, 64, 512] u16
    ak_bf16 = read_tensor("attention_kv")[0]  # [5120, 512] u16
    sink_f32 = read_tensor("attention_sink")  # [64] f32

    native_raw = (ckpt_dir / "native-ids.bin").read_bytes()
    native_meta = json.loads((ckpt_dir / "native.json").read_text())
    if hashlib.sha256(native_raw).hexdigest() != native_meta["ids_sha256"]:
        raise ValueError("native-ids.bin SHA-256 mismatch against native.json")
    native_ids = np.frombuffer(native_raw, dtype="<u4").reshape(128, K_TOPK)

    q_packed = pack_mxfp4_cpu(bf16_bits_to_f32(q_bf16))  # [128, 64, 68]
    k_packed = pack_mxfp4_cpu(bf16_bits_to_f32(k_bf16))  # [1024, 68]
    weights_f32 = bf16_bits_to_f32(w_bf16).astype("<f4")  # [128, 64]

    return {
        "trace": trace,
        "q_packed": q_packed,
        "k_packed": k_packed,
        "weights_f32": weights_f32,
        "aq_bf16": aq_bf16,
        "ak_bf16": ak_bf16,
        "sink_f32": sink_f32,
        "native_ids": native_ids,
    }


def build_rc_slice(name: str, spec: dict[str, Any], dest: Path, ckpt_dir: Path) -> dict[str, Any]:
    cap = _load_checkpoint_capture(ckpt_dir)
    lo, hi = int(spec["row_start"]), int(spec["row_stop"])
    q_rows = hi - lo
    n_c = 1024
    kv_rows = 5120

    q_idx = cap["q_packed"][lo:hi]
    k_idx = cap["k_packed"]
    weights = cap["weights_f32"][lo:hi]
    aq = cap["aq_bf16"][lo:hi]
    ak = cap["ak_bf16"]
    sink = cap["sink_f32"]

    positions = [3968 + r for r in range(lo, hi)]
    n_visible = np.array([(pos + 1) // 4 for pos in positions], dtype="<u4")
    local_cnt = np.full((q_rows,), WINDOW, dtype="<u4")
    token_map = np.arange(4096, 5120, dtype="<i4")
    local_map = np.asarray([np.arange(pos - 127, pos + 1, dtype="<i4") for pos in positions])

    ref_ids = sm120_select_cpu(q_idx, k_idx, weights, n_visible)
    if not np.array_equal(ref_ids, cap["native_ids"][lo:hi]):
        raise AssertionError(f"{name}: computed SM120 IDs diverge from saved native-ids.bin")

    ref_out = attention_oracle_cpu(
        aq, ak, token_map, local_map, n_visible, local_cnt, ref_ids, sink, kv_rows
    )
    return write_fixture(
        dest,
        name=name,
        suite=spec["suite"],
        split=spec["split"],
        q_idx=q_idx,
        k_idx=k_idx,
        weights=weights,
        n_visible=n_visible,
        local_cnt=local_cnt,
        aq=aq,
        ak=ak,
        token_map=token_map,
        local_map=local_map,
        sink=sink,
        ref_ids=ref_ids,
        ref_out_fp32=ref_out,
        n_c=n_c,
        kv_rows=kv_rows,
        provenance={
            "model_revision": cap["trace"]["model_revision"],
            "trace_row_range": [lo, hi],
            "positions": [positions[0], positions[-1]],
        },
    )


def build_rc_priv4(name: str, spec: dict[str, Any], dest: Path, ckpt_dir: Path) -> dict[str, Any]:
    """Reproduce the 4-row private-history batch control (`independent-batch/prepare.py`)."""
    cap = _load_checkpoint_capture(ckpt_dir)
    rows = 4
    n_c = 1024
    kv_rows = 5120

    base_q4 = cap["q_packed"][124:128]
    base_w4 = cap["weights_f32"][124:128]
    base_aq4 = cap["aq_bf16"][124:128]
    base_ids4 = cap["native_ids"][124:128]
    base_k = cap["k_packed"]
    base_kv = cap["ak_bf16"]
    base_map = np.arange(4096, 5120, dtype="<i4")
    base_local4 = np.asarray(
        [np.arange(pos - 127, pos + 1, dtype="<i4") for pos in range(4092, 4096)]
    )

    order = [3, 0, 1, 2]
    q_list, k_list, w_list, aq_list, ak_list, tmap_list, lmap_list = [], [], [], [], [], [], []
    positions, shifts, seeds = [], [], []

    for i in range(rows):
        q_index = order[i % 4]
        pos = 4092 + q_index
        positions.append(pos)
        mask = np.zeros(68, dtype=np.uint8)
        seed_i = None
        if i > 0:
            seed_i = 20261205 + i
            m = np.random.default_rng(seed_i).integers(0, 4, 64, dtype=np.uint8)
            mask[:64] = (m % 2) * 8 + (m // 2) * 128
        seeds.append(seed_i)
        shift = (128 * i) % kv_rows
        shifts.append(shift)

        q_list.append(np.bitwise_xor(base_q4[q_index], mask))
        k_list.append(np.bitwise_xor(base_k, mask))
        w_list.append(base_w4[q_index])
        aq_list.append(base_aq4[q_index])
        ak_list.append(np.roll(base_kv, shift, axis=0))
        tmap_list.append((base_map + shift) % kv_rows)
        lmap_list.append((base_local4[q_index] + shift) % kv_rows)

    q_idx = np.stack(q_list, axis=0)
    k_idx = np.stack(k_list, axis=0)
    weights = np.stack(w_list, axis=0)
    aq = np.stack(aq_list, axis=0)
    ak = np.concatenate(ak_list, axis=0)  # [4 * 5120, 512]
    token_map = np.stack(tmap_list, axis=0)  # [4, 1024]
    local_map = np.stack(lmap_list, axis=0)  # [4, 128]
    n_visible = np.array([(pos + 1) // 4 for pos in positions], dtype="<u4")
    local_cnt = np.full((rows,), WINDOW, dtype="<u4")

    ref_ids = sm120_select_cpu(q_idx, k_idx, weights, n_visible, key_stride_rows=n_c)
    expected_ids = np.stack([base_ids4[order[i % 4]] for i in range(rows)], axis=0)
    if not np.array_equal(ref_ids, expected_ids):
        raise AssertionError(f"{name}: sign-toggled MXFP4 IDs do not match invariant checkpoint IDs")

    ref_out = attention_oracle_cpu(
        aq,
        ak,
        token_map,
        local_map,
        n_visible,
        local_cnt,
        ref_ids,
        cap["sink_f32"],
        kv_rows=kv_rows,
        kv_stride_rows=kv_rows,
    )
    return write_fixture(
        dest,
        name=name,
        suite=spec["suite"],
        split=spec["split"],
        q_idx=q_idx,
        k_idx=k_idx,
        weights=weights,
        n_visible=n_visible,
        local_cnt=local_cnt,
        aq=aq,
        ak=ak,
        token_map=token_map,
        local_map=local_map,
        sink=cap["sink_f32"],
        ref_ids=ref_ids,
        ref_out_fp32=ref_out,
        n_c=n_c,
        kv_rows=kv_rows,
        key_stride_rows=n_c,
        kv_stride_rows=kv_rows,
        provenance={
            "model_revision": cap["trace"]["model_revision"],
            "positions": positions,
            "kv_shift_rows": shifts,
            "qk_random_sign_seeds": seeds,
        },
    )


def build_rc_underfill(
    name: str, spec: dict[str, Any], dest: Path, ckpt_dir: Path
) -> dict[str, Any]:
    cap = _load_checkpoint_capture(ckpt_dir)
    row_indices = [int(x) for x in spec["row_indices"]]
    pos_eff = [int(x) for x in spec["pos_eff"]]
    assert len(row_indices) == len(pos_eff)
    q_rows = len(row_indices)
    n_c = 1024
    kv_rows = 5120

    q_idx = cap["q_packed"][row_indices]
    k_idx = cap["k_packed"]
    weights = cap["weights_f32"][row_indices]
    aq = cap["aq_bf16"][row_indices]
    ak = cap["ak_bf16"]
    sink = cap["sink_f32"]

    n_visible = np.array([(p + 1) // 4 for p in pos_eff], dtype="<u4")
    assert (n_visible < K_TOPK).all()
    local_cnt_list = []
    local_map = np.full((q_rows, WINDOW), -1, dtype="<i4")
    for r, p in enumerate(pos_eff):
        end = p + 1
        lcnt = min(end, WINDOW)
        local_cnt_list.append(lcnt)
        local_map[r, :lcnt] = np.arange(end - lcnt, end, dtype="<i4")
    local_cnt = np.array(local_cnt_list, dtype="<u4")
    token_map = np.arange(4096, 5120, dtype="<i4")

    ref_ids = sm120_select_cpu(q_idx, k_idx, weights, n_visible)
    ref_out = attention_oracle_cpu(
        aq, ak, token_map, local_map, n_visible, local_cnt, ref_ids, sink, kv_rows
    )
    return write_fixture(
        dest,
        name=name,
        suite=spec["suite"],
        split=spec["split"],
        q_idx=q_idx,
        k_idx=k_idx,
        weights=weights,
        n_visible=n_visible,
        local_cnt=local_cnt,
        aq=aq,
        ak=ak,
        token_map=token_map,
        local_map=local_map,
        sink=sink,
        ref_ids=ref_ids,
        ref_out_fp32=ref_out,
        n_c=n_c,
        kv_rows=kv_rows,
        provenance={
            "model_revision": cap["trace"]["model_revision"],
            "source_row_indices": row_indices,
            "pos_eff": pos_eff,
            "n_visible": n_visible.tolist(),
            "local_cnt": local_cnt.tolist(),
        },
    )


def build_edge_ties(name: str, spec: dict[str, Any], dest: Path) -> dict[str, Any]:
    """Deterministic Q=20, N_c=2048 edge-case gate with cross-shard ties, tail traps, and underfill."""
    rng = np.random.default_rng(int(spec["seed"]))
    q_rows = 20
    n_c = 2048
    local_pool_rows = 256
    kv_rows = local_pool_rows + n_c  # 2304

    n_visible = np.array(
        [
            2048, 2045, 1537, 1025,  # 0..3: cross-shard rank-512 cutoff tie + OOB tail traps
            1999, 1777, 1234, 777,   # 4..7: multi-plateau cross-shard dyadic ties + non-divisible tails
            2048, 1600, 999, 513,    # 8..11: ReLU-clamped 0.0f tie -> exact [n_vis-512 .. n_vis-1]
            512, 333, 129, 31,       # 12..15: exact-K and <K underfill + partial local_cnt
            2048, 2047, 1535, 1023,  # 16..19: post-underfill slot-wrap reuse + cross-shard ties
        ],
        dtype="<u4",
    )
    local_cnt = np.array(
        [
            128, 128, 128, 128,
            128, 128, 111, 128,
            128, 128, 85, 128,
            128, 97, 64, 19,
            128, 128, 127, 128,
        ],
        dtype="<u4",
    )

    # Construct exact representable MXFP4 vectors in 4 scale groups of 32:
    # Group 0 (0..31): scale 2^0 (1.0), Group 1 (32..63): scale 2^1 (2.0),
    # Group 2 (64..95): scale 2^-1 (0.5), Group 3 (96..127): scale 2^0 (1.0).
    k_vals = np.zeros((n_c, D_IDX), dtype=np.float64)
    c_idx = np.arange(n_c)

    # Group 0 features + out-of-bounds candidate traps
    k_vals[c_idx % 16 < 3, 0] = 2.0  # 384 candidates across 2048 (96 per 512-shard)
    k_vals[c_idx % 2 == 0, 1] = 1.0  # 1024 even candidates across all 4 shards
    k_vals[:, 2] = 1.0               # constant positive coord for ReLU zero-clamp queries
    k_vals[((c_idx // 64) % 4) == (c_idx % 4), 3] = 1.5
    k_vals[((c_idx // 64) % 4) != (c_idx % 4), 3] = 0.5
    k_vals[:, 31] = 6.0              # anchor Group 0 UE8M0 exponent to 0 (max=6.0)

    trap_thresholds = [
        2047, 2045, 1999, 1777, 1600, 1537, 1535, 1234,
        1025, 1023, 999, 777, 513, 512, 333, 129, 31,
    ]
    trap_coord_of: dict[int, int] = {}
    for idx_t, thresh in enumerate(trap_thresholds):
        coord = 4 + idx_t
        assert coord < 31
        trap_coord_of[thresh] = coord
        k_vals[thresh:, coord] = 6.0

    # Group 1 (32..63): scale 2^1 -> exact levels {0, 1, 2, 3, 4, 6, 8, 12}
    for b in range(8):
        k_vals[(c_idx % 8) == b, 32 + b] = 4.0
    k_vals[:, 63] = 12.0  # anchor Group 1 UE8M0 exponent to +1

    # Group 2 (64..95): scale 2^-1 -> exact levels {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0}
    for b in range(8):
        k_vals[((c_idx // 32) % 8) == b, 64 + b] = 1.5
    k_vals[:, 95] = 3.0  # anchor Group 2 UE8M0 exponent to -1

    # Group 3 (96..127): scale 2^0 -> exact levels {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    for b in range(16):
        k_vals[((c_idx * 7) % 16) == b, 96 + b] = 2.0
    k_vals[:, 127] = 6.0  # anchor Group 3 UE8M0 exponent to 0

    q_vals = np.zeros((q_rows, H_IDX, D_IDX), dtype=np.float64)
    weights = np.ones((q_rows, H_IDX), dtype="<f4")

    # Anchor scale groups in Q so every coordinate stays exact in MXFP4
    q_vals[:, :, 30] = 0.0  # unused in K (K[:, 30] == 0); keep group scales exact via unused anchor coords:
    # Note: K[:, 30]=0, K[:, 62]=0, K[:, 94]=0, K[:, 126]=0!
    q_vals[:, :, 30] = 6.0
    q_vals[:, :, 62] = 12.0
    q_vals[:, :, 94] = 3.0
    q_vals[:, :, 126] = 6.0

    for r in range(q_rows):
        nv = int(n_visible[r])
        if nv in trap_coord_of:
            q_vals[r, :, trap_coord_of[nv]] = 6.0

        if r in (0, 1, 2, 3):
            q_vals[r, :, 0] = 2.0
            q_vals[r, :, 1] = 1.0
            weights[r, :] = 1.0
        elif r in (4, 5, 6, 7):
            q_vals[r, :32, 32 + (r % 4)] = 2.0
            q_vals[r, :32, 32 + ((r + 2) % 8)] = 2.0
            q_vals[r, 32:, 64 + (r % 4)] = 1.0
            q_vals[r, 32:, 64 + ((r + 3) % 8)] = 0.5
            weights[r, ::2] = 1.0
            weights[r, 1::2] = 0.5
        elif r in (8, 9, 10, 11):
            q_vals[r, :, 2] = -6.0
            weights[r, :] = 1.0
        elif r in (12, 13, 14, 15):
            q_vals[r, :, 0] = 1.5
            q_vals[r, :, 1] = 0.5
            q_vals[r, :, 96 + (r - 12)] = 2.0
            weights[r, :] = np.where(np.arange(H_IDX) % 4 == 0, -0.5, 1.0).astype("<f4")
        else:  # 16..19 wraparound rows
            q_vals[r, :32, 3] = 2.0
            q_vals[r, 32:, 1] = 1.0
            q_vals[r, :, 32 + (r - 16)] = 2.0
            weights[r, :] = 0.5

    q_idx = pack_mxfp4_cpu(q_vals)
    k_idx = pack_mxfp4_cpu(k_vals)
    if not np.array_equal(dequant_mxfp4_cpu(q_idx), q_vals):
        raise AssertionError("edge-ties-wraparound: Q MXFP4 roundtrip not exact")
    if not np.array_equal(dequant_mxfp4_cpu(k_idx), k_vals):
        raise AssertionError("edge-ties-wraparound: K MXFP4 roundtrip not exact")

    ref_ids = sm120_select_cpu(q_idx, k_idx, weights, n_visible)

    # Verify engineered properties:
    # 1) Rows 8..11 (ReLU zero-clamp ties) select exact tail [nv - 512 .. nv - 1]
    for r in (8, 9, 10, 11):
        nv = int(n_visible[r])
        expected_tail = np.arange(nv - K_TOPK, nv, dtype="<u4")
        if not np.array_equal(ref_ids[r], expected_tail):
            raise AssertionError(f"Row {r} zero-tie expected {expected_tail[:4]}.. got {ref_ids[r, :4]}")
    # 2) Underfill rows 13..15 pad with 0xffffffff
    for r in (13, 14, 15):
        nv = int(n_visible[r])
        assert (ref_ids[r, :nv] < nv).all() and (ref_ids[r, nv:] == PAD_ID).all()

    # Deterministic page-permuted physical KV pool and BF16 Q/KV tensors
    aq_f32 = (rng.standard_normal((q_rows, H_Q, D_QK), dtype=np.float32) * 0.25)
    ak_f32 = (rng.standard_normal((kv_rows, D_QK), dtype=np.float32) * 0.25)
    aq = f32_to_bf16_bits_rne(aq_f32)
    ak = f32_to_bf16_bits_rne(ak_f32)
    sink = (rng.standard_normal((H_Q,), dtype=np.float32) * 0.5).astype("<f4")

    extra_pages = rng.permutation(n_c // PAGE).astype("<i4")
    token_map = (
        local_pool_rows
        + extra_pages[np.arange(n_c) // PAGE] * PAGE
        + (np.arange(n_c, dtype="<i4") % PAGE)
    ).astype("<i4")

    local_pages = rng.permutation(local_pool_rows // PAGE).astype("<i4")
    local_map = np.full((q_rows, WINDOW), -1, dtype="<i4")
    for r in range(q_rows):
        lcnt = int(local_cnt[r])
        tok = np.arange(r * 4, r * 4 + lcnt, dtype="<i4") % local_pool_rows
        local_map[r, :lcnt] = local_pages[tok // PAGE] * PAGE + (tok % PAGE)

    ref_out = attention_oracle_cpu(
        aq, ak, token_map, local_map, n_visible, local_cnt, ref_ids, sink, kv_rows
    )
    return write_fixture(
        dest,
        name=name,
        suite=spec["suite"],
        split=spec["split"],
        q_idx=q_idx,
        k_idx=k_idx,
        weights=weights,
        n_visible=n_visible,
        local_cnt=local_cnt,
        aq=aq,
        ak=ak,
        token_map=token_map,
        local_map=local_map,
        sink=sink,
        ref_ids=ref_ids,
        ref_out_fp32=ref_out,
        n_c=n_c,
        kv_rows=kv_rows,
        provenance={
            "seed": int(spec["seed"]),
            "n_visible": n_visible.tolist(),
            "local_cnt": local_cnt.tolist(),
        },
    )


def build_long_history_gpu(name: str, spec: dict[str, Any], dest: Path) -> dict[str, Any]:
    """Generate seeded long-history CSA prefill fixture on SM120 GPU matching `shared-baseline/batch.py`."""
    import torch
    import triton
    import triton.language as tl

    if not torch.cuda.is_available():
        raise RuntimeError(f"{name} requires CUDA + Triton on SM120 (RTX 5080) for bit-exact RNG & PTX packing.")

    @triton.jit
    def _normalize_rotate(
        x, weight, cosine, sine, output, width: tl.constexpr, heads: tl.constexpr, rows: tl.constexpr, norm: tl.constexpr
    ):
        row = tl.program_id(0)
        lane = tl.arange(0, width)
        ptr = x + row * width
        value = tl.load(ptr + lane).to(tl.float32)
        if norm:
            scale = tl.rsqrt(tl.sum(value * value, axis=0) / width + 1e-6)
            factor = tl.load(weight + lane).to(tl.float32) * scale
            value = (value * factor).to(tl.bfloat16).to(tl.float32)
        partner = tl.gather(value, lane ^ 1, axis=0)
        angle = (row // heads % rows) * 32 + (lane % 64) // 2
        rotated = value * tl.load(cosine + angle) + tl.where(lane % 2 == 0, -partner, partner) * tl.load(
            sine + angle
        )
        tl.store(output + row * width + lane, tl.where(lane >= width - 64, rotated, value))

    @triton.jit
    def _pool(projected, previous, bias, output, groups: tl.constexpr, width: tl.constexpr):
        group = tl.program_id(0)
        batch = tl.program_id(1)
        token = tl.arange(0, 8)[:, None]
        lane = tl.program_id(2) * 32 + tl.arange(0, 32)[None, :]
        half = tl.where(token < 4, 0, width)
        position = group * 4 + token - 4
        offset = (batch * groups * 4 + position) * 4 * width + half + lane
        prior = (batch * 4 + token % 4) * 4 * width + half + lane
        kv = tl.load(projected + offset, position >= 0, 0.0) + tl.load(previous + prior, position < 0, 0.0)
        gate = tl.load(projected + offset + 2 * width, position >= 0, 0.0) + tl.load(
            previous + prior + 2 * width, position < 0, 0.0
        )
        gate += tl.load(bias + (token % 4) * 2 * width + half + lane)
        p = tl.exp(gate - tl.max(gate, axis=0)[None, :])
        result = tl.sum(p * kv, axis=0) / tl.sum(p, axis=0)
        tl.store(output + (batch * groups + group) * width + lane, result)

    @triton.jit
    def _pack_index(
        source, packed, scales, per_request: tl.constexpr, stride: tl.constexpr, first: tl.constexpr
    ):
        row = tl.program_id(0)
        dst = row // per_request * stride + first + row % per_request
        lane = tl.arange(0, 128)
        x = tl.load(source + row * 128 + lane).to(tl.float32)
        group = tl.reshape(x, (4, 32))
        maximum = tl.max(tl.abs(group), 1)
        exponent = tl.ceil(tl.log2(tl.maximum(maximum, 6.0 * (2.0 ** -126)) / 6.0))
        tl.store(scales + dst * 4 + tl.arange(0, 4), (exponent + 127).to(tl.uint8))
        value = tl.reshape(group * tl.exp2(-exponent[:, None]), (128,))
        lo, hi = tl.split(tl.reshape(value, (64, 2)))
        byte = tl.inline_asm_elementwise(
            asm="{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a, $2, $1; mov.b32 $0, {a,0,0,0}; }",
            constraints="=r,f,f",
            args=[lo, hi],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        tl.store(packed + dst * 64 + tl.arange(0, 64), byte.to(tl.uint8))

    def gen(s: int) -> torch.Generator:
        return torch.Generator(device="cuda").manual_seed(s)

    def angles(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base, original, factor = 160000.0, 65536, 16.0

        def correction(rotations: float) -> float:
            return 64 * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low, high = math.floor(correction(32)), math.ceil(correction(1))
        index = torch.arange(32, device="cuda", dtype=torch.float32)
        ramp = ((index - low) / (high - low)).clamp(0, 1)
        frequency = (1 - ramp + ramp / factor) / (base ** (index / 32))
        phase = positions[:, None] * frequency
        return phase.cos().contiguous(), phase.sin().contiguous()

    def rounded_cache(value: torch.Tensor) -> torch.Tensor:
        groups = value[..., :448].float().reshape(*value.shape[:-1], 7, 64)
        scale = (groups.abs().amax(-1, keepdim=True).clamp_min(1.0e-4) / 448.0).log2().ceil().exp2()
        fp = (groups / scale).to(torch.float8_e4m3fn)
        return torch.cat(((fp.float() * scale).flatten(-2).bfloat16(), value[..., 448:]), -1)

    def build_cache_pool(nitems: int, pool_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        page_map = torch.randperm(
            math.ceil(nitems / PAGE), dtype=torch.int32, device="cuda", generator=gen(pool_seed)
        )
        pages = page_map.numel()
        logical_ref = torch.empty((pages, PAGE, 512), device="cpu", dtype=torch.bfloat16)
        stream = gen(pool_seed + 1)
        for p in range(0, pages, 64):
            sl = slice(p, min(p + 64, pages))
            size = sl.stop - sl.start
            raw = torch.randn(size, PAGE, 512, dtype=torch.float32, device="cuda", generator=stream).mul_(0.25).bfloat16()
            groups = raw[..., :448].float().reshape(size, PAGE, 7, 64)
            exp = (groups.abs().amax(-1).clamp_min(1e-4) / 448.0).log2().ceil()
            scale = torch.exp2(exp)
            fp8 = (groups / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            rounded = torch.empty((size, PAGE, 512), device="cuda", dtype=torch.bfloat16)
            rounded[..., :448] = (fp8.float() * scale[..., None]).flatten(-2)
            rounded[..., 448:] = raw[..., 448:]
            logical_ref[sl] = rounded.cpu()
        return page_map.cpu(), logical_ref.flatten(0, 1)

    def digest_tensors(*tensors: torch.Tensor) -> str:
        h = hashlib.sha256()
        for t in tensors:
            h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return h.hexdigest()

    length = int(spec["length"])
    rows = int(spec["rows"])
    seed = int(spec["seed"])
    first = length - rows
    n_c = length // 4
    earliest = max(0, first + 1 - WINDOW)
    main_start = (earliest // PAGE) * PAGE

    # Exact `Prepared(batch=1, rows=rows, first=first, seed=seed, model_seed=seed + 1_000_000)`
    model_rng = gen(seed + 1_000_000)

    def rand_tensor(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16, g: torch.Generator = model_rng) -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=torch.float32, generator=g).to(dtype)

    def matrix(in_dim: int, out_dim: int) -> torch.Tensor:
        return (rand_tensor((out_dim, in_dim)) * (in_dim ** -0.5)).contiguous()

    req_stream = gen(seed)
    hidden = rand_tensor((rows, 4096), g=req_stream)
    previous = rand_tensor((4, 4096), g=req_stream)
    req0_prev_clone = previous.clone()

    q_a, q_b = matrix(4096, 1024), matrix(1024, 64 * 512)
    w_kv, w_q_index = matrix(4096, 512), matrix(1024, 64 * 128)
    head_weights = matrix(4096, 64)
    sink = rand_tensor((64,), torch.float32)
    gains = {w: torch.ones(w, device="cuda") for w in (128, 512, 1024)}
    positions = torch.arange(first, first + rows, device="cuda")
    rope = angles(positions)
    group_rope = angles(positions[::4])
    had = torch.ones((1, 1), device="cuda")
    for _ in range(7):
        had = torch.cat((torch.cat((had, had), 1), torch.cat((had, -had), 1)), 0)
    hadamard = (had / math.sqrt(128)).bfloat16()

    compressors: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for width in (128, 512):
        cw = matrix(4096, 4 * width)
        prev_kv_gate = torch.mm(previous, cw.T, out_dtype=torch.float32)
        cbias = rand_tensor((4, 2 * width), torch.float32)
        compressors[width] = (cw, prev_kv_gate, cbias)

    model_list = [q_a, q_b, w_kv, w_q_index, head_weights, sink, *gains.values()]
    for cw, _, cbias in compressors.values():
        model_list.extend((cw, cbias))
    model_sha256 = digest_tensors(*model_list)
    hidden_sha256 = digest_tensors(hidden)
    prev_sha256 = digest_tensors(req0_prev_clone)

    def rotate(val: torch.Tensor, width: int, heads: int, rcnt: int, rp: tuple[torch.Tensor, torch.Tensor], norm: bool) -> torch.Tensor:
        out = torch.empty_like(val)
        _normalize_rotate[(val.numel() // width,)](val, gains[width], *rp, out, width, heads, rcnt, norm)
        return out

    def compress(width: int) -> torch.Tensor:
        cw, prev_g, cbias = compressors[width]
        vals = torch.mm(hidden, cw.T, out_dtype=torch.float32)
        out = torch.empty((1, rows // 4, width), device="cuda", dtype=torch.bfloat16)
        _pool[(rows // 4, 1, width // 32)](vals, prev_g, cbias, out, rows // 4, width)
        return rotate(out, width, 1, rows // 4, group_rope, True)

    latent = torch.nn.functional.rms_norm(hidden @ q_a.T, (1024,), eps=1e-6)
    q_attn = rotate(latent @ q_b.T, 512, 64, rows, rope, True).view(rows, 64, 512)
    local_new = rotate(hidden @ w_kv.T, 512, 1, rows, rope, True).view(rows, 512)
    extra_new = compress(512).view(rows // 4, 512)
    index_q = (rotate(latent @ w_q_index.T, 128, 64, rows, rope, False).reshape(-1, 128) @ hadamard).view(rows, 64, 128)
    new_k = (compress(128) @ hadamard).view(rows // 4, 128)
    weights = ((hidden @ head_weights.T) * ((128 * 64) ** -0.5)).float()

    # Release large projection weights before allocating key/history buffers
    del q_a, q_b, w_kv, w_q_index, head_weights, compressors, model_list, latent, hidden, previous
    torch.cuda.empty_cache()

    k_data = torch.empty((n_c, 64), device="cuda", dtype=torch.uint8)
    k_scales = torch.empty((n_c, 4), device="cuda", dtype=torch.uint8)
    hist_keys = torch.randn((1, n_c, 128), device="cuda", dtype=torch.bfloat16, generator=gen(seed + 101))
    _pack_index[(n_c,)](hist_keys, k_data, k_scales, n_c, n_c, 0)
    del hist_keys
    hist_index_sha256 = digest_tensors(k_data[: first // 4], k_scales[: first // 4])

    q_data = torch.empty((rows, 64, 64), device="cuda", dtype=torch.uint8)
    q_scales = torch.empty((rows, 64, 4), device="cuda", dtype=torch.uint8)
    _pack_index[(rows * 64,)](index_q, q_data, q_scales, rows * 64, rows * 64, 0)
    _pack_index[(rows // 4,)](new_k, k_data, k_scales, rows // 4, n_c, first // 4)

    # Cross-check Triton PTX packing against CPU RNE reference on incoming q & k
    q_idx_np = torch.cat((q_data, q_scales), dim=-1).cpu().numpy()
    k_idx_np = torch.cat((k_data, k_scales), dim=-1).cpu().numpy()
    q_ref_pack = pack_mxfp4_cpu(index_q.float().cpu().numpy())
    k_new_ref_pack = pack_mxfp4_cpu(new_k.float().cpu().numpy())
    if not np.array_equal(q_idx_np, q_ref_pack):
        raise AssertionError(f"{name}: PTX MXFP4 Q packing mismatch against threshold reference")
    if not np.array_equal(k_idx_np[first // 4 :], k_new_ref_pack):
        raise AssertionError(f"{name}: PTX MXFP4 K packing mismatch against threshold reference")
    del index_q, new_k

    # GPU SM120 exact selector (identical arithmetic to `reference.py:ordered_head_scores`)
    def dequant_gpu(data_u8: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
        code = torch.stack((data_u8 & 15, data_u8 >> 4), dim=-1).flatten(-2)
        mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64, device="cuda")
        vals = mag[(code & 7).long()] * torch.where(code < 8, 1.0, -1.0)
        return vals * torch.exp2(scales_u8.double() - 127.0).repeat_interleave(32, dim=-1)

    keys_dq = dequant_gpu(k_data, k_scales)  # [N_c, 128] float64
    n_visible = np.array([min(n_c, (first + r + 1) // 4) for r in range(rows)], dtype="<u4")
    ref_ids = np.full((rows, K_TOPK), PAD_ID, dtype="<u4")

    for lo in range(0, rows, 4):
        sl = slice(lo, min(lo + 4, rows))
        q_dq = dequant_gpu(q_data[sl], q_scales[sl])  # [chunk, 64, 128]
        dots = (q_dq @ keys_dq.T).clamp_min_(0.0)
        prods = (dots * weights[sl, :, None].double()).reshape(sl.stop - sl.start, 8, 4, 2, n_c)
        pairs = (prods[:, :, :, 0] + prods[:, :, :, 1].float().double()).float()
        part = torch.zeros_like(pairs[:, 0])
        for tile in range(8):
            part = part + pairs[:, tile]
        scores_chunk = (part[:, 0] + part[:, 1]) + (part[:, 2] + part[:, 3])
        for i, r in enumerate(range(sl.start, sl.stop)):
            vis = int(n_visible[r])
            cnt = min(K_TOPK, vis)
            if cnt > 0:
                order = torch.argsort(scores_chunk[i, :vis].flip((0,)), descending=True, stable=True)
                selected = torch.sort(vis - 1 - order[:cnt]).values
                ref_ids[r, :cnt] = selected.cpu().numpy().astype("<u4")
    del keys_dq, q_data, q_scales, k_data, k_scales
    torch.cuda.empty_cache()

    # Spot-check rows 0 and -1 with independent CPU selector
    spot_ids = sm120_select_cpu(
        q_idx_np[[0, rows - 1]],
        k_idx_np,
        weights[[0, rows - 1]].cpu().numpy().astype("<f4"),
        n_visible[[0, rows - 1]],
    )
    if not np.array_equal(spot_ids, ref_ids[[0, rows - 1]]):
        raise AssertionError(f"{name}: GPU vs CPU SM120 selector spot-check mismatch")

    # Build 64-slot page-permuted compact SWA and compressed KV pools
    page_map_main, logical_main = build_cache_pool(length - main_start, seed + 11)
    page_map_extra, logical_extra = build_cache_pool(n_c, seed + 13)

    logical_main[first - main_start : first - main_start + rows] = rounded_cache(local_new).cpu()
    logical_extra[first // 4 : first // 4 + rows // 4] = rounded_cache(extra_new).cpu()

    main_pages = page_map_main.numel()
    extra_pages = page_map_extra.numel()
    main_phys_rows = main_pages * PAGE
    kv_rows = main_phys_rows + extra_pages * PAGE

    ak_main = torch.empty((main_pages, PAGE, 512), dtype=torch.bfloat16)
    ak_main[page_map_main.long()] = logical_main.view(main_pages, PAGE, 512)
    ak_extra = torch.empty((extra_pages, PAGE, 512), dtype=torch.bfloat16)
    ak_extra[page_map_extra.long()] = logical_extra.view(extra_pages, PAGE, 512)
    ak_all_u16 = torch.cat((ak_main.flatten(0, 1), ak_extra.flatten(0, 1)), dim=0).view(torch.uint16).numpy()

    page_map_main_np = page_map_main.numpy().astype("<i4")
    page_map_extra_np = page_map_extra.numpy().astype("<i4")

    cid = np.arange(n_c, dtype="<i4")
    token_map = (main_phys_rows + page_map_extra_np[cid // PAGE] * PAGE + (cid % PAGE)).astype("<i4")

    local_cnt = np.empty((rows,), dtype="<u4")
    local_map = np.full((rows, WINDOW), -1, dtype="<i4")
    for r in range(rows):
        end = first + r + 1
        lcnt = min(end, WINDOW)
        local_cnt[r] = lcnt
        tok = np.arange(end - lcnt, end, dtype="<i4")
        rel_page = (tok - main_start) // PAGE
        local_map[r, :lcnt] = page_map_main_np[rel_page] * PAGE + (tok % PAGE)

    aq_u16 = q_attn.contiguous().view(torch.uint16).cpu().numpy()
    weights_np = weights.contiguous().cpu().numpy().astype("<f4")
    sink_np = sink.contiguous().cpu().numpy().astype("<f4")

    ref_out = attention_oracle_cpu(
        aq_u16, ak_all_u16, token_map, local_map, n_visible, local_cnt, ref_ids, sink_np, kv_rows
    )
    prop = torch.cuda.get_device_properties(0)
    return write_fixture(
        dest,
        name=name,
        suite=spec["suite"],
        split=spec["split"],
        q_idx=q_idx_np,
        k_idx=k_idx_np,
        weights=weights_np,
        n_visible=n_visible,
        local_cnt=local_cnt,
        aq=aq_u16,
        ak=ak_all_u16,
        token_map=token_map,
        local_map=local_map,
        sink=sink_np,
        ref_ids=ref_ids,
        ref_out_fp32=ref_out,
        n_c=n_c,
        kv_rows=kv_rows,
        provenance={
            "seed": seed,
            "model_seed": seed + 1_000_000,
            "sequence_length": length,
            "first_query_pos": first,
            "main_start_pos": main_start,
            "main_phys_rows": main_phys_rows,
            "gpu_name": prop.name,
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "fingerprints": {
                "model_sha256": model_sha256,
                "request0_hidden_sha256": hidden_sha256,
                "request0_previous_hidden_sha256": prev_sha256,
                "request0_historical_index_sha256": hist_index_sha256,
            },
        },
    )


def generate_one(name: str, out_root: Path, ckpt_dir: Path, unlock_holdout: bool) -> dict[str, Any]:
    if name not in WORKLOAD_SPECS:
        raise KeyError(f"Unknown workload {name!r}; choose from {sorted(WORKLOAD_SPECS)}")
    spec = WORKLOAD_SPECS[name]
    if spec["split"] == "holdout" and not unlock_holdout:
        raise PermissionError(
            f"Refusing to materialize sealed holdout workload {name!r} without --unlock-holdout!"
        )
    dest = out_root / name
    kind = spec["kind"]
    if kind == "rc_slice":
        return build_rc_slice(name, spec, dest, ckpt_dir)
    if kind == "rc_priv4":
        return build_rc_priv4(name, spec, dest, ckpt_dir)
    if kind == "rc_underfill":
        return build_rc_underfill(name, spec, dest, ckpt_dir)
    if kind == "edge_ties":
        return build_edge_ties(name, spec, dest)
    if kind == "long_history":
        return build_long_history_gpu(name, spec, dest)
    raise ValueError(f"Unsupported workload kind: {kind}")


def write_manifest(out_root: Path) -> Path:
    entries = []
    for meta_path in sorted(out_root.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        fdir = meta_path.parent
        sizes = {fname: (fdir / fname).stat().st_size for fname in BIN_FILES if (fdir / fname).exists()}
        entries.append(
            {
                "name": meta["name"],
                "suite": meta["suite"],
                "split": meta["split"],
                "Q": meta["Q"],
                "N_c": meta["N_c"],
                "kv_rows": meta["kv_rows"],
                "key_stride_rows": meta["key_stride_rows"],
                "kv_stride_rows": meta["kv_stride_rows"],
                "meta_sha256": sha256_file(meta_path),
                "total_bytes": sum(sizes.values()),
                "sha256": meta["sha256"],
            }
        )
    manifest = {"count": len(entries), "fixtures": entries}
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List registered workloads and exit.")
    parser.add_argument("--out-dir", type=Path, help="Output root directory holding <name>/ subdirectories.")
    parser.add_argument("--names", nargs="+", help="Explicit workload names to generate.")
    parser.add_argument(
        "--all-local-dev",
        action="store_true",
        help="Generate all CPU-buildable dev fixtures (real_checkpoint dev + edge_gate).",
    )
    parser.add_argument(
        "--all-lh-dev",
        action="store_true",
        help="Generate seeded long-history dev fixtures (requires CUDA + Triton on SM120).",
    )
    parser.add_argument(
        "--all-holdout",
        action="store_true",
        help="Generate all holdout fixtures (requires --unlock-holdout).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=default_checkpoint_dir(),
        help="Path to v4-layer2-4096 checkpoint capture directory.",
    )
    parser.add_argument(
        "--unlock-holdout",
        action="store_true",
        help="Explicitly unlock sealed holdout fixture generation after code freeze.",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Write/refresh manifest.json across all fixtures present in --out-dir.",
    )
    args = parser.parse_args()

    if args.list:
        print(json.dumps(WORKLOAD_SPECS, indent=2))
        return

    if args.out_dir is None:
        parser.error("--out-dir is required unless --list is specified.")

    selected: list[str] = []
    if args.names:
        selected.extend(args.names)
    if args.all_local_dev:
        selected.extend(
            k
            for k, v in WORKLOAD_SPECS.items()
            if v["split"] == "dev" and v["suite"] in ("real_checkpoint", "edge_gate")
        )
    if args.all_lh_dev:
        selected.extend(
            k
            for k, v in WORKLOAD_SPECS.items()
            if v["split"] == "dev" and v["suite"] == "seeded_long_history"
        )
    if args.all_holdout:
        selected.extend(k for k, v in WORKLOAD_SPECS.items() if v["split"] == "holdout")

    # Preserve order while deduplicating
    seen: set[str] = set()
    ordered = [x for x in selected if not (x in seen or seen.add(x))]

    # Check holdout guard upfront before touching filesystem
    for name in ordered:
        if name not in WORKLOAD_SPECS:
            raise SystemExit(f"ERROR: Unknown workload {name!r}")
        if WORKLOAD_SPECS[name]["split"] == "holdout" and not args.unlock_holdout:
            raise SystemExit(
                f"LOCKED HOLDOUT ERROR: {name!r} has split='holdout'. "
                "Holdout fixtures are sealed during development; pass --unlock-holdout only after freezing kernels."
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for name in ordered:
        meta = generate_one(name, args.out_dir, args.checkpoint_dir, args.unlock_holdout)
        generated.append(meta["name"])
        print(
            f"[OK] {meta['name']} (suite={meta['suite']}, split={meta['split']}, "
            f"Q={meta['Q']}, N_c={meta['N_c']}, kv_rows={meta['kv_rows']})",
            flush=True,
        )

    if generated or args.update_manifest:
        mpath = write_manifest(args.out_dir)
        print(f"[MANIFEST] {mpath}", flush=True)


if __name__ == "__main__":
    main()
