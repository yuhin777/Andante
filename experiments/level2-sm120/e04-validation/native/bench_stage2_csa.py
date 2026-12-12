#!/usr/bin/env python3
"""Self-contained native RTX 5090 Stage 2 CSA consumer benchmark driver.

Generates deterministic Stage 2 CSA consumer inputs (neighboring-grid sweep and
fixed-useful-bytes locality controls matching eval_stage2_csa.py), compiles
and verifies the registered attention.o launchers, captures untimed hardware
reference outputs, collects alternating-block Nsight Systems (nsys) CUDA
graph-node timings preceded by 192 MiB L2 sweeps alongside nvidia-smi telemetry,
and exports lightweight SHA-256-sealed capture_meta/ arrays for offline model
prediction and scoring.

Pure Python 3.10+ stdlib; strict ASCII; no hardcoded measured timings, empirical
values, or run identifiers.
"""

from __future__ import annotations

import argparse
import array
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import sqlite3
from statistics import median
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable, Mapping, Sequence

BENCH_TIMINGS_SCHEMA = "andante.sm120.stage2-csa-native-timings.v1"
BENCH_META_SCHEMA = "andante.sm120.stage2-csa-capture-meta.v1"
BENCH_ENV_SCHEMA = "andante.sm120.stage2-csa-native-env.v1"

DEFAULT_SWEEP_ROWS = (1, 80, 82, 84, 85, 86, 88, 128, 170, 171)
DEFAULT_LOCALITY_ROWS = (84, 86)
LOCALITY_LAYOUTS = ("shared", "contiguous", "permuted", "disjoint")

HEADS = 64
HEAD_DIM = 512
NOPE_DIMS = 448
ROPE_DIMS = 64
SLOT_BYTES = 576
SCALE_BYTES = 8
TOKEN_STRIDE_BYTES = SLOT_BYTES + SCALE_BYTES  # 584
PAGE_TOKENS = 64
PAGE_BYTES = PAGE_TOKENS * TOKEN_STRIDE_BYTES  # 37376
WINDOW = 128
TOP_K = 512
RATIO = 4
CAPACITY_QUERIES = 1024
SWEEP_BYTES = 192 * 1024 * 1024
SWEEP_BLOCKS = SWEEP_BYTES // 4 // 1024  # 49152
ATTN_THREADS = 384
ATTN_SMEM = 97936
GRAPH_REPLAYS = 21

_RESOLVED_FILE = Path(__file__).resolve()
_REPO_ROOT = _RESOLVED_FILE.parents[4] if len(_RESOLVED_FILE.parents) > 4 else _RESOLVED_FILE.parent
_DEFAULT_SPARSE_DIR = (
    _RESOLVED_FILE.parents[1] / "rtx5090" / "sparse"
    if len(_RESOLVED_FILE.parents) > 1
    else _RESOLVED_FILE.parent / "sparse"
)


def _pick_int32_code() -> str:
    for code in ("i", "l"):
        if array.array(code).itemsize == 4:
            return code
    raise RuntimeError("Host Python array module lacks a signed 4-byte integer typecode")


_INT32_CODE = _pick_int32_code()


# Derived from experiments/level2-sm120/e04-validation/rtx5090/sparse/attention_row.cu
# with dynamic pool_main/pool_extra sizing (validated as multiples of 64 * 584 bytes),
# index bounds validation, reference finiteness/non-zero checks, and strict
# bitwise (unequal_bits == 0) enforcement in the timed build.
_HOST_ROW_CU = r"""// Host harness for registered SM120 sparse MLA attention_o binaries.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

void csa_launch_attention(__nv_bfloat16*, uint8_t*, int32_t*, uint8_t*, int32_t*,
                          int32_t*, int32_t*, const float*, __nv_bfloat16*, float*);

namespace {
constexpr unsigned captured_queries = 1024;
constexpr size_t page_tokens = 64;
constexpr size_t page_bytes = page_tokens * 584;
unsigned queries = 1;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

size_t file_byte_size(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open " + path);
    const std::streamoff size = file.tellg();
    if (size <= 0) throw std::runtime_error("empty or unreadable " + path);
    return static_cast<size_t>(size);
}

template<class T>
std::vector<T> read_prefix(const std::string& dir, const char* name, size_t n) {
    const std::string path = dir + "/" + name + ".bin";
    std::ifstream file(path, std::ios::binary);
    std::vector<T> data(n);
    if (!file.read(reinterpret_cast<char*>(data.data()), n * sizeof(T)))
        throw std::runtime_error(std::string("read failed: ") + name);
    return data;
}

template<class T>
T* upload_vec(const std::vector<T>& data, size_t capacity = 0) {
    T* ptr = nullptr;
    const size_t alloc_n = capacity ? capacity : data.size();
    check(cudaMalloc(&ptr, alloc_n * sizeof(T)));
    check(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

template<class T>
T* upload(const std::string& dir, const char* name, size_t n, size_t capacity = 0) {
    return upload_vec(read_prefix<T>(dir, name, n), capacity);
}

uint8_t* upload_pool(const std::string& dir, const char* name, size_t& out_pages) {
    const std::string path = dir + "/" + name + ".bin";
    const size_t nbytes = file_byte_size(path);
    if (nbytes % page_bytes != 0)
        throw std::runtime_error(std::string(name) + " size not aligned to page_bytes");
    out_pages = nbytes / page_bytes;
    return upload<uint8_t>(dir, name, nbytes);
}

void validate_slots(const std::vector<int32_t>& slots, const std::vector<int32_t>& lengths,
                    size_t width, size_t max_slots, const char* label) {
    if (lengths.size() != queries || slots.size() != queries * width)
        throw std::runtime_error(std::string("shape mismatch for ") + label);
    for (size_t r = 0; r < queries; ++r) {
        const int32_t len = lengths[r];
        if (len < 0 || static_cast<size_t>(len) > width)
            throw std::runtime_error(std::string("invalid length in ") + label);
        for (size_t c = 0; c < static_cast<size_t>(len); ++c) {
            const int32_t s = slots[r * width + c];
            if (s < 0 || static_cast<size_t>(s) >= max_slots)
                throw std::runtime_error(std::string("out-of-bounds active slot in ") + label);
        }
    }
}

float decode(uint16_t value) {
    uint32_t raw = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &raw, sizeof(result));
    return result;
}
}

extern "C" unsigned attention_prefix_ctas() { return 2 * queries; }

extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* kernel, dim3 grid, dim3 block,
                                               void** args, size_t shared, cudaStream_t stream) {
    if (grid.x != 2048 || grid.y != 1 || grid.z != 1 || block.x != 384 ||
        block.y != 1 || block.z != 1 || shared != 97936) return cudaErrorInvalidConfiguration;
    if (queries == 1) std::puts("First-query probe launches 2 of 2048 CTAs with the original cold descriptor");
    else std::printf("Query-prefix probe launches %u of 2048 CTAs with the original cold descriptor\n",
                     attention_prefix_ctas());
    return __real_cudaLaunchKernel(kernel, dim3(attention_prefix_ctas()), block, args, shared, stream);
}

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3) throw std::runtime_error("usage: attention_row CAPTURE [QUERIES]");
    if (argc == 3) {
        const char* end = argv[2] + std::strlen(argv[2]);
        const auto parsed = std::from_chars(argv[2], end, queries);
        if (parsed.ec != std::errc{} || parsed.ptr != end || queries < 1 || queries > captured_queries)
            throw std::runtime_error("QUERIES must be an integer in [1, 1024]");
    }
    const size_t capacity = argc == 3 ? captured_queries : 1;
    const size_t elements = size_t(queries) * 64 * 512;
    const size_t output_capacity = capacity * 64 * 512;
    const std::string dir = argv[1];

    size_t main_pages = 0, extra_pages = 0;
    auto* q = upload<__nv_bfloat16>(dir, "query", elements, output_capacity);
    auto* main_pool = upload_pool(dir, "pool_main", main_pages);
    auto* extra_pool = upload_pool(dir, "pool_extra", extra_pages);

    auto local_vec = read_prefix<int32_t>(dir, "local", queries * 128);
    auto extra_vec = read_prefix<int32_t>(dir, "extra", queries * 512);
    auto lens_vec = read_prefix<int32_t>(dir, "lens", queries);
    auto counts_vec = read_prefix<int32_t>(dir, "counts", queries);
    validate_slots(local_vec, lens_vec, 128, main_pages * page_tokens, "local");
    validate_slots(extra_vec, counts_vec, 512, extra_pages * page_tokens, "extra");

    auto* local_slots = upload_vec(local_vec, capacity * 128);
    auto* extra_slots = upload_vec(extra_vec, capacity * 512);
    auto* lens = upload_vec(lens_vec, capacity);
    auto* counts = upload_vec(counts_vec, capacity);
    auto* sink = upload<float>(dir, "sink", 64);

    __nv_bfloat16* out = nullptr;
    float* lse = nullptr;
    check(cudaMalloc(&out, output_capacity * sizeof(*out)));
    check(cudaMemset(out, 0xff, elements * sizeof(*out)));
    check(cudaMalloc(&lse, capacity * 64 * sizeof(*lse)));

    csa_launch_attention(q, main_pool, local_slots, extra_pool, extra_slots, lens, counts, sink, out, lse);
    check(cudaDeviceSynchronize());

    std::vector<uint16_t> got(elements);
    check(cudaMemcpy(got.data(), out, elements * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    std::vector<float> lse_out(queries * 64);
    check(cudaMemcpy(lse_out.data(), lse, lse_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::ofstream("bf16.bin", std::ios::binary).write(
            reinterpret_cast<const char*>(got.data()), got.size() * sizeof(uint16_t)) ||
        !std::ofstream("lse.bin", std::ios::binary).write(
            reinterpret_cast<const char*>(lse_out.data()), lse_out.size() * sizeof(float)))
        throw std::runtime_error("cannot write comparison outputs");

#ifdef ANDANTE_CAPTURE_NATIVE_REFERENCE
    size_t nonzero = 0;
    double sum2 = 0.0;
    for (size_t i = 0; i < elements; ++i) {
        if ((got[i] & 0x7F80u) == 0x7F80u)
            throw std::runtime_error("nonfinite BF16 in reference output");
        const float val = decode(got[i]);
        if (!std::isfinite(val))
            throw std::runtime_error("nonfinite decoded BF16 in reference output");
        if ((got[i] & 0x7FFFu) != 0) ++nonzero;
        sum2 += double(val) * double(val);
    }
    for (float lval : lse_out) {
        if (!std::isfinite(lval))
            throw std::runtime_error("nonfinite LSE in reference output");
    }
    if (nonzero == 0 || !(sum2 > 0.0))
        throw std::runtime_error("degenerate all-zero BF16 reference output");
    std::printf("PASS native_reference queries=%u elements=%zu nonzero=%zu rms=%.9g\n",
                queries, elements, nonzero, std::sqrt(sum2 / double(elements)));
    return 0;
#else
    const auto expected = read_prefix<uint16_t>(dir, "out", elements);
    size_t outside = 0, changed = 0;
    double error2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < elements; ++i) {
        const double x = decode(got[i]), ref = decode(expected[i]);
        if (!std::isfinite(x) || !std::isfinite(ref)) throw std::runtime_error("nonfinite head output");
        const double e = std::abs(x - ref);
        changed += got[i] != expected[i];
        outside += e > 0.005 + 0.03 * std::abs(ref);
        max_abs = std::max(max_abs, e);
        error2 += e * e;
        ref2 += ref * ref;
    }
    const double rel = std::sqrt(ref2 ? error2 / ref2 : error2);
    if (queries == 1) std::printf("First query");
    else std::printf("First %u queries", queries);
    std::printf(" BF16 elements=%zu unequal_bits=%zu max_abs=%.9g relative_rms=%.9g outside_tolerance=%zu\n",
                elements, changed, max_abs, rel, outside);
    if (changed || outside || rel >= 0.05) throw std::runtime_error("attention bitwise or numerical mismatch");
    if (queries == 1) std::puts("PASS all 64 heads of the first query");
    else std::printf("PASS all 64 heads of each of the first %u queries\n", queries);
    return 0;
#endif
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
"""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any, *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if overwrite:
        path.write_text(text, encoding="utf-8")
    else:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)


def _archive_sources(args: argparse.Namespace) -> dict[str, str]:
    """Preserve the exact driver, including uncommitted changes, with each local run."""
    sources = {_RESOLVED_FILE.name: _RESOLVED_FILE.read_bytes(),
               "attention_row_bench.cu": _HOST_ROW_CU.encode("utf-8")}
    evaluator = _RESOLVED_FILE.with_name("eval_stage2_csa.py")
    if args.suite != "sweep" and evaluator.is_file():
        sources[evaluator.name] = evaluator.read_bytes()
    if not args.generate_only:
        for name in ("time_row.cu", "registered.sha256"):
            sources[name] = (args.sparse_dir / name).read_bytes()
    root = args.out_dir / "sources"
    root.mkdir(exist_ok=True)
    for name, data in sources.items():
        with (root / name).open("wb" if args.overwrite else "xb") as f:
            f.write(data)
    return {name: _sha256_bytes(data) for name, data in sources.items()}


def _prepare_out_dir(out_dir: Path, *, overwrite: bool) -> None:
    if out_dir.exists() and not overwrite:
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory already exists and is non-empty: {out_dir} "
                "(pass --overwrite to allow writing into an existing directory)"
            )
    out_dir.mkdir(parents=True, exist_ok=True)


def _parse_int_csv(raw: str, name: str, *, min_val: int = 1, max_val: int | None = None) -> list[int]:
    vals: list[int] = []
    seen: set[int] = set()
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        val = int(tok)
        if val < min_val or (max_val is not None and val > max_val):
            bound = f"[{min_val}, {max_val}]" if max_val is not None else f">= {min_val}"
            raise ValueError(f"Invalid {name}={val}; expected integer {bound}")
        if val not in seen:
            seen.add(val)
            vals.append(val)
    if not vals:
        raise ValueError(f"{name} must specify at least one integer")
    return vals


def _i32_bytes(values: Sequence[int] | array.array) -> bytes:
    if isinstance(values, array.array) and values.typecode == _INT32_CODE:
        arr = values
    else:
        arr = array.array(_INT32_CODE, values)
    if sys.byteorder != "little":
        swapped = array.array(_INT32_CODE, arr)
        swapped.byteswap()
        return swapped.tobytes()
    return arr.tobytes()


def _write_binary_entry(
    directory: Path,
    name: str,
    raw: bytes,
    *,
    shape: list[int],
    dtype: str,
    write_file: bool = True,
) -> dict[str, Any]:
    filename = f"{name}.bin"
    if write_file:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / filename).write_bytes(raw)
    return {
        "file": filename,
        "shape": list(shape),
        "dtype": dtype,
        "bytes": len(raw),
        "sha256": _sha256_bytes(raw),
    }


def _build_locality_slots_fallback(
    *,
    num_rows: int,
    width: int,
    page_tokens: int,
    seed: int,
) -> tuple[int, dict[str, array.array]]:
    """Bit-identical fallback matching eval_stage2_csa.build_locality_control_slots."""
    if num_rows < 2:
        raise ValueError(f"locality-controls requires num_rows >= 2, got {num_rows}")
    if width < 1 or page_tokens < 1:
        raise ValueError(f"width ({width}) and page_tokens ({page_tokens}) must be positive")

    pages_per_row = (width + page_tokens - 1) // page_tokens
    active_pages = num_rows * pages_per_row
    stride = 2
    pool_pages = active_pages * stride

    rng = random.Random(seed)
    perm_pages = list(range(active_pages))
    rng.shuffle(perm_pages)

    def _expand_pages(row_page_fn: Callable[[int, int], int]) -> array.array:
        out = array.array(_INT32_CODE)
        for r in range(num_rows):
            row_pages = [row_page_fn(r, p) for p in range(pages_per_row)]
            for col in range(width):
                p_idx, off = divmod(col, page_tokens)
                out.append(row_pages[p_idx] * page_tokens + off)
        return out

    controls = {
        "shared": _expand_pages(lambda _r, p: p),
        "contiguous": _expand_pages(lambda r, p: r * pages_per_row + p),
        "permuted": _expand_pages(lambda r, p: perm_pages[r * pages_per_row + p]),
        "disjoint": _expand_pages(lambda r, p: (p * num_rows + r) * stride),
    }
    return pool_pages, controls


def _resolve_locality_slot_builder() -> tuple[Callable[..., tuple[int, dict[str, array.array]]], str]:
    """Import build_locality_control_slots from eval_stage2_csa.py when available."""
    eval_path = Path(__file__).resolve().with_name("eval_stage2_csa.py")
    if eval_path.is_file():
        try:
            spec = importlib.util.spec_from_file_location("stage2_eval_csa_ref", eval_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                fn = getattr(mod, "build_locality_control_slots", None)
                if fn is None:
                    fn = getattr(mod, "_build_locality_control_arrays", None)
                if fn is not None:
                    return fn, "eval_stage2_csa.build_locality_control_slots"
        except Exception:
            pass
    return _build_locality_slots_fallback, "stdlib_mirror"


def _float_to_bf16_u16(val: float) -> int:
    raw = struct.pack("<f", val)
    return struct.unpack("<H", raw[2:4])[0]


def _make_bf16_palette(rng: random.Random, count: int, scale: float) -> list[int]:
    palette: list[int] = []
    for _ in range(count):
        val = (rng.random() * 2.0 - 1.0) * scale
        if abs(val) < 0.05 * scale:
            val = scale if rng.random() >= 0.5 else -scale
        u16 = _float_to_bf16_u16(val)
        if (u16 & 0x7F80) == 0x7F80:
            u16 = _float_to_bf16_u16(0.25 * scale)
        palette.append(u16)
    return palette


def _make_fp8_e4m3_palette(rng: random.Random, count: int) -> bytes:
    """Return valid finite E4M3FN bytes with modest magnitudes (~0.125..1.875)."""
    valid_codes: list[int] = []
    for exp in (4, 5, 6, 7):
        for mant in range(8):
            code = (exp << 3) | mant
            valid_codes.append(code)
            valid_codes.append(code | 0x80)
    return bytes(rng.choice(valid_codes) for _ in range(count))


def _generate_payload_tensors(
    *,
    max_rows: int,
    pool_main_pages: int,
    pool_extra_pages: int,
    seed: int,
    out_dir: Path | None,
) -> dict[str, dict[str, Any]]:
    """Generate deterministic valid BF16 query, FP8+BF16+UE8M0 KV pools, and FP32 sink.

    When out_dir is provided, streams binary arrays to disk and returns metadata
    with sha256 digests without retaining full pool buffers in Python memory.
    """
    rng = random.Random(seed ^ 0x5A17_C5A1)

    sink_vals = [
        (rng.random() * 2.0 - 1.0) * 0.5 for _ in range(HEADS)
    ]
    sink_bytes = struct.pack(f"<{HEADS}f", *sink_vals)

    # Pre-build a bank of deterministic 512-element BF16 query head rows (1024 bytes each).
    bank_size = 512
    bf16_palette = _make_bf16_palette(rng, bank_size * HEAD_DIM, scale=0.35)
    q_bank: list[bytes] = []
    for i in range(bank_size):
        chunk = bf16_palette[i * HEAD_DIM : (i + 1) * HEAD_DIM]
        q_bank.append(struct.pack(f"<{HEAD_DIM}H", *chunk))

    q_meta: dict[str, Any]
    q_shape = [max_rows, 1, HEADS, HEAD_DIM]
    q_nbytes = max_rows * HEADS * HEAD_DIM * 2
    q_hasher = hashlib.sha256()
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        q_path = out_dir / "query.bin"
        q_fh = q_path.open("wb")
    else:
        q_fh = None
    try:
        idx = 0
        for r in range(max_rows):
            row_chunks = []
            for h in range(HEADS):
                sel = (r * 67 + h * 19 + idx) % bank_size
                row_chunks.append(q_bank[sel])
                idx += 1
            row_bytes = b"".join(row_chunks)
            q_hasher.update(row_bytes)
            if q_fh is not None:
                q_fh.write(row_bytes)
    finally:
        if q_fh is not None:
            q_fh.close()
    q_meta = {
        "file": "query.bin",
        "shape": q_shape,
        "dtype": "bfloat16",
        "bytes": q_nbytes,
        "sha256": q_hasher.hexdigest(),
    }

    # Pre-build deterministic 576-byte KV token payloads (448 E4M3FN + 64 BF16 RoPE).
    tok_bank_size = 1024
    nope_bytes_pool = _make_fp8_e4m3_palette(rng, tok_bank_size * NOPE_DIMS)
    rope_u16_pool = _make_bf16_palette(rng, tok_bank_size * ROPE_DIMS, scale=0.35)
    tok_bank: list[bytes] = []
    for i in range(tok_bank_size):
        nope = nope_bytes_pool[i * NOPE_DIMS : (i + 1) * NOPE_DIMS]
        rope_u16 = rope_u16_pool[i * ROPE_DIMS : (i + 1) * ROPE_DIMS]
        rope = struct.pack(f"<{ROPE_DIMS}H", *rope_u16)
        tok_bank.append(nope + rope)

    # Unit UE8M0 block scales (0x7F = 2^0 = 1.0) for the 7 Nope groups, 0 for byte 7.
    page_footer = (b"\x7f" * 7 + b"\x00") * PAGE_TOKENS

    def _emit_pool(name: str, pages: int, salt: int) -> dict[str, Any]:
        shape = [pages, 1, PAGE_TOKENS, TOKEN_STRIDE_BYTES]
        nbytes = pages * PAGE_BYTES
        hasher = hashlib.sha256()
        fh = (out_dir / f"{name}.bin").open("wb") if out_dir is not None else None
        try:
            for p in range(pages):
                base = (p * 131 + salt) % tok_bank_size
                page_toks = [tok_bank[(base + t * 17) % tok_bank_size] for t in range(PAGE_TOKENS)]
                page_raw = b"".join(page_toks) + page_footer
                hasher.update(page_raw)
                if fh is not None:
                    fh.write(page_raw)
        finally:
            if fh is not None:
                fh.close()
        return {
            "file": f"{name}.bin",
            "shape": shape,
            "dtype": "uint8",
            "bytes": nbytes,
            "sha256": hasher.hexdigest(),
        }

    pool_main_meta = _emit_pool("pool_main", pool_main_pages, salt=11)
    pool_extra_meta = _emit_pool("pool_extra", pool_extra_pages, salt=53)
    sink_meta = _write_binary_entry(
        out_dir if out_dir is not None else Path("."),
        "sink",
        sink_bytes,
        shape=[HEADS],
        dtype="float32",
        write_file=out_dir is not None,
    )
    return {
        "query": q_meta,
        "pool_main": pool_main_meta,
        "pool_extra": pool_extra_meta,
        "sink": sink_meta,
    }


def _generate_sweep_index_arrays(
    *,
    max_rows: int,
    capacity_rows: int,
    window: int,
    top_k: int,
    page_tokens: int,
    pool_main_pages: int,
    pool_extra_pages: int,
    seed: int,
) -> dict[str, Any]:
    """Build deterministic causal local/extra slot arrays and page tables."""
    if window != WINDOW or top_k != TOP_K or page_tokens != PAGE_TOKENS:
        raise ValueError(
            f"Registered attention.o requires window={WINDOW}, top_k={TOP_K}, page_tokens={PAGE_TOKENS}; "
            f"got ({window}, {top_k}, {page_tokens})"
        )
    if max_rows < 1 or max_rows > capacity_rows or capacity_rows > CAPACITY_QUERIES:
        raise ValueError(
            f"Expected 1 <= max_rows ({max_rows}) <= capacity_rows ({capacity_rows}) <= {CAPACITY_QUERIES}"
        )

    rng = random.Random(seed)
    nkeys = pool_extra_pages * page_tokens
    if nkeys < top_k:
        raise ValueError(f"pool_extra capacity ({nkeys} slots) < top_k ({top_k})")

    # Build sliding-window causal main cache mapping identical in structure to E1 compact layout.
    total_tokens_target = 131072
    first = total_tokens_target - capacity_rows
    earliest = max(0, first + 1 - window)
    last_tok = first + max_rows - 1
    first_needed_page = earliest // page_tokens
    last_needed_page = last_tok // page_tokens
    needed_pages = last_needed_page - first_needed_page + 1
    if pool_main_pages < needed_pages:
        raise ValueError(
            f"pool_main_pages ({pool_main_pages}) too small for window={window}, max_rows={max_rows} "
            f"(requires >= {needed_pages} pages)"
        )
    total_main_logical_pages = last_needed_page + 1
    if pool_main_pages == 18 and capacity_rows == 1024:
        total_main_logical_pages = total_tokens_target // page_tokens
    resident_start_page = max(0, total_main_logical_pages - pool_main_pages)
    if first_needed_page < resident_start_page:
        resident_start_page = first_needed_page
        total_main_logical_pages = resident_start_page + pool_main_pages

    perm_main = list(range(pool_main_pages))
    rng.shuffle(perm_main)
    table_main = array.array(_INT32_CODE, [-1] * total_main_logical_pages)
    for offset, ppage in enumerate(perm_main):
        table_main[resident_start_page + offset] = ppage

    local_slots = array.array(_INT32_CODE)
    lens = array.array(_INT32_CODE, [window] * max_rows)
    for r in range(max_rows):
        end = first + r + 1
        win_start = end - window
        for tok in range(win_start, end):
            lp, off = divmod(tok, page_tokens)
            ppage = table_main[lp]
            if ppage < 0:
                raise RuntimeError(f"Non-resident main page {lp} at row {r}")
            local_slots.append(ppage * page_tokens + off)

    # Extra page table and causal sparse selection with realistic cross-row overlap.
    table_extra = array.array(_INT32_CODE, range(pool_extra_pages))
    rng.shuffle(table_extra)

    # Construct shared heavy-hitter anchors + drifting sparse working set over logical keys
    # so cross-row overlap and touched page counts mirror realistic CSA selections.
    max_init_visible = min(nkeys, max(top_k, first // RATIO))
    anchor_keys: list[int] = []
    anchor_pages = rng.sample(
        range(max(1, max_init_visible // page_tokens)),
        min(48, max(1, max_init_visible // page_tokens)),
    )
    for ap in anchor_pages:
        base = ap * page_tokens
        for off in rng.sample(range(page_tokens), min(4, page_tokens)):
            cand = base + off
            if cand < max_init_visible:
                anchor_keys.append(cand)

    extra_slots = array.array(_INT32_CODE)
    counts = array.array(_INT32_CODE, [top_k] * max_rows)
    prev_ids: list[int] = rng.sample(range(max_init_visible), top_k)

    for r in range(max_rows):
        visible = min(nkeys, max(top_k, (first + r + 1) // RATIO))
        if r == 0:
            row_set = set(prev_ids)
        else:
            # Retain ~6% directly from prior row + ~5% from shared heavy hitters (~10% adjacent overlap).
            keep_prev = max(1, top_k // 16)
            row_set = set(rng.sample(prev_ids, keep_prev))
            anchor_keep = min(len(anchor_keys), max(8, top_k // 16))
            for ak in rng.sample(anchor_keys, anchor_keep):
                if len(row_set) >= top_k:
                    break
                if ak < visible:
                    row_set.add(ak)
            recent_lo = max(0, visible - 512)
            while len(row_set) < top_k:
                if rng.random() < 0.15:
                    cand = rng.randrange(recent_lo, visible)
                else:
                    cand = rng.randrange(0, visible)
                row_set.add(cand)
            prev_ids = list(row_set)

        mapped = [table_extra[lid // page_tokens] * page_tokens + (lid % page_tokens) for lid in row_set]
        mapped.sort()
        if len(mapped) != top_k or len(set(mapped)) != top_k:
            raise RuntimeError(f"Generated duplicate extra slots at row {r}")
        extra_slots.extend(mapped)

    return {
        "first": first,
        "local": local_slots,
        "extra": extra_slots,
        "lens": lens,
        "counts": counts,
        "table_main": table_main,
        "table_extra": table_extra,
        "table_main_shape": [1, total_main_logical_pages],
        "table_extra_shape": [1, pool_extra_pages],
    }


def _export_capture_meta(
    *,
    meta_dir: Path,
    case_label: str,
    suite: str,
    manifest_shape: dict[str, Any],
    first: int | None,
    seed: int,
    max_rows: int,
    window: int,
    top_k: int,
    page_tokens: int,
    pool_main_pages: int,
    pool_extra_pages: int,
    local_slots: array.array,
    extra_slots: array.array,
    lens: array.array,
    counts: array.array,
    table_main: array.array,
    table_main_shape: list[int],
    table_extra: array.array,
    table_extra_shape: list[int],
    payload_meta: Mapping[str, Any],
    ref_out_meta: Mapping[str, Any] | None = None,
    ref_lse_sha256: str | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Write lightweight capture_meta/ compatible with eval_stage2_csa.py predict-archived."""
    if meta_dir.exists() and not overwrite and any(meta_dir.iterdir()):
        raise FileExistsError(f"capture_meta directory non-empty: {meta_dir}")
    meta_dir.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, Any] = {}
    small_specs = [
        ("local", _i32_bytes(local_slots), [max_rows, window]),
        ("extra", _i32_bytes(extra_slots), [max_rows, top_k]),
        ("lens", _i32_bytes(lens), [max_rows]),
        ("counts", _i32_bytes(counts), [max_rows]),
        ("table_main", _i32_bytes(table_main), table_main_shape),
        ("table_extra", _i32_bytes(table_extra), table_extra_shape),
    ]
    for name, raw, shape in small_specs:
        tensors[name] = _write_binary_entry(
            meta_dir, name, raw, shape=shape, dtype="int32", write_file=True
        )

    for name in ("pool_main", "pool_extra", "query", "sink"):
        entry = dict(payload_meta[name])
        entry["omitted_in_capture_meta"] = True
        tensors[name] = entry

    if ref_out_meta is not None:
        out_entry = dict(ref_out_meta)
        out_entry["omitted_in_capture_meta"] = True
        tensors["out"] = out_entry

    manifest: dict[str, Any] = {
        "schema": BENCH_META_SCHEMA,
        "suite": suite,
        "case": case_label,
        "seed": seed,
        "endian": "little",
        # Both CUDA launchers allocate 1024 rows even for a shorter prefix.
        # Keep the index generation geometry independent of this allocation.
        "shape": {**manifest_shape, "capacity_rows": CAPACITY_QUERIES},
        "layout": {
            "page_tokens": page_tokens,
            "window": window,
            "top_k": top_k,
            "slot_bytes": SLOT_BYTES,
            "scale_bytes": SCALE_BYTES,
            "pool_main_pages": pool_main_pages,
            "pool_extra_pages": pool_extra_pages,
        },
        "tensors": tensors,
    }
    if first is not None:
        manifest["first"] = first
    if ref_lse_sha256 is not None:
        manifest["reference_lse_sha256"] = ref_lse_sha256
    if extra_meta:
        manifest.update(extra_meta)

    manifest_path = meta_dir / "manifest.json"
    _write_json(manifest_path, manifest, overwrite=overwrite)
    return manifest_path


def _find_tool(explicit: Path | None, env_var: str, candidates: Sequence[str | Path]) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Requested tool path does not exist: {explicit}")
        return explicit.resolve()
    env_val = os.environ.get(env_var)
    if env_val:
        p = Path(env_val)
        if p.is_file():
            return p.resolve()
    for cand in candidates:
        if isinstance(cand, str):
            found = shutil.which(cand)
            if found:
                return Path(found).resolve()
        else:
            if cand.is_file():
                return cand.resolve()
    raise FileNotFoundError(f"Could not discover required binary ({env_var}); candidates={candidates}")


def _discover_nvcc(explicit: Path | None) -> Path:
    candidates: list[str | Path] = ["nvcc"]
    for env_key in ("CUDA_INSTALL_PATH", "CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base:
            candidates.append(Path(base) / "bin" / "nvcc")
    candidates.extend([Path("/usr/local/cuda/bin/nvcc"), Path("/usr/local/cuda-13.0/bin/nvcc")])
    return _find_tool(explicit, "NVCC", candidates)


def _discover_nsys(explicit: Path | None) -> Path:
    candidates: list[str | Path] = ["nsys", Path("/usr/local/cuda/bin/nsys"), Path("/usr/bin/nsys")]
    opt_nsys = Path("/opt/nvidia/nsight-systems")
    if opt_nsys.is_dir():
        candidates.extend(sorted(opt_nsys.glob("*/bin/nsys"), reverse=True))
    return _find_tool(explicit, "NSYS", candidates)


def _read_registered_attention_sha256(sparse_dir: Path) -> str:
    reg_file = sparse_dir / "registered.sha256"
    if not reg_file.is_file():
        raise FileNotFoundError(f"Missing registered.sha256 at {reg_file}")
    for line in reg_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1] == "attention.o":
            return parts[0]
    raise ValueError(f"registered.sha256 missing attention.o entry: {reg_file}")


def _discover_attention_o(explicit: Path | None, expected_sha: str, build_dir: Path) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    elif os.environ.get("ANDANTE_ATTENTION_O"):
        candidates.append(Path(os.environ["ANDANTE_ATTENTION_O"]))
    else:
        candidates.extend([
            build_dir / "attention.o",
            _DEFAULT_SPARSE_DIR / "attention.o",
            Path.cwd() / "attention.o",
        ])
        if len(_DEFAULT_SPARSE_DIR.parents) > 1:
            results_root = _DEFAULT_SPARSE_DIR.parents[1] / "results"
            if results_root.is_dir():
                for match in sorted(results_root.glob("*/inputs/attention.o")):
                    candidates.append(match)
        main_roots: list[Path] = [_REPO_ROOT.parent]
        if len(_REPO_ROOT.parents) >= 2:
            main_roots.append(_REPO_ROOT.parents[1])
        for root in main_roots:
            main_results = root / "Andante" / "experiments" / "level2-sm120" / "e04-validation" / "results"
            if main_results.is_dir():
                for match in sorted(main_results.glob("*/inputs/attention.o")):
                    candidates.append(match)

    for cand in candidates:
        if cand.is_file() and _sha256_file(cand) == expected_sha:
            return cand.resolve()

    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"attention.o not found: {explicit}")
        actual = _sha256_file(explicit)
        raise ValueError(
            f"SHA-256 mismatch for {explicit}: got {actual}, expected registered {expected_sha}"
        )
    raise FileNotFoundError(
        "Could not find registered attention.o matching rtx5090/sparse/registered.sha256; "
        "pass --attention-o PATH"
    )


def _cuda_runtime_env(nvcc_bin: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["TZ"] = "UTC"
    cuda_lib = nvcc_bin.resolve().parent.parent / "lib64"
    if cuda_lib.is_dir():
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{prev}" if prev else str(cuda_lib)
    return env


def _build_launchers(
    *,
    nvcc_bin: Path,
    sparse_dir: Path,
    attention_o_src: Path,
    registered_sha: str,
    build_dir: Path,
    arch: str,
    rebuild: bool,
) -> dict[str, Any]:
    time_row_cu = sparse_dir / "time_row.cu"
    if not time_row_cu.is_file():
        raise FileNotFoundError(f"Missing time_row.cu at {time_row_cu}")

    build_dir.mkdir(parents=True, exist_ok=True)
    host_cu = build_dir / "attention_row_bench.cu"
    attn_o_copy = build_dir / "attention.o"
    ref_bin = build_dir / "attention_ref"
    timed_bin = build_dir / "attention_timed"
    stamp_path = build_dir / "build_stamp.json"

    host_src_sha = _sha256_bytes(_HOST_ROW_CU.encode("utf-8"))
    time_src_sha = _sha256_file(time_row_cu)
    nvcc_ver = subprocess.check_output([str(nvcc_bin), "--version"], text=True).strip()

    expected_stamp = {
        "attention_o_sha256": registered_sha,
        "host_cu_sha256": host_src_sha,
        "time_row_cu_sha256": time_src_sha,
        "arch": arch,
        "nvcc": str(nvcc_bin),
        "nvcc_version": nvcc_ver,
    }

    if (
        not rebuild
        and stamp_path.is_file()
        and ref_bin.is_file()
        and timed_bin.is_file()
        and attn_o_copy.is_file()
        and _sha256_file(attn_o_copy) == registered_sha
    ):
        try:
            cur_stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cur_stamp = None
        if cur_stamp == {**expected_stamp, "ref_sha256": _sha256_file(ref_bin),
                         "timed_sha256": _sha256_file(timed_bin)}:
            ldd_out = subprocess.check_output(["ldd", str(timed_bin)], text=True)
            return {
                "build_dir": str(build_dir),
                "reused": True,
                "nvcc": str(nvcc_bin),
                "nvcc_version": nvcc_ver,
                "arch": arch,
                "attention_o_sha256": registered_sha,
                "attention_ref": str(ref_bin),
                "attention_ref_sha256": _sha256_file(ref_bin),
                "attention_timed": str(timed_bin),
                "attention_timed_sha256": _sha256_file(timed_bin),
                "ldd_timed": ldd_out,
            }

    if _sha256_file(attention_o_src) != registered_sha:
        raise ValueError(f"attention.o checksum failed for {attention_o_src}")
    if attn_o_copy.resolve() != attention_o_src.resolve():
        shutil.copy2(attention_o_src, attn_o_copy)
    host_cu.write_text(_HOST_ROW_CU, encoding="utf-8")

    flags = ["-std=c++17", "-O3", f"-arch={arch}", "-cudart", "shared"]
    link_flags = [str(attn_o_copy), "-Xlinker", "--wrap=cudaLaunchKernel"]

    subprocess.run(
        [str(nvcc_bin), *flags, "-DANDANTE_CAPTURE_NATIVE_REFERENCE", str(host_cu), *link_flags, "-o", str(ref_bin)],
        check=True,
    )
    row_o = build_dir / "row_timed.o"
    subprocess.run(
        [str(nvcc_bin), *flags, "-D__real_cudaLaunchKernel=measure_cudaLaunchKernel", "-c", str(host_cu), "-o", str(row_o)],
        check=True,
    )
    subprocess.run(
        [str(nvcc_bin), *flags, str(time_row_cu), str(row_o), *link_flags, "-o", str(timed_bin)],
        check=True,
    )

    _write_json(stamp_path, {**expected_stamp, "ref_sha256": _sha256_file(ref_bin),
                             "timed_sha256": _sha256_file(timed_bin)}, overwrite=True)
    ldd_out = subprocess.check_output(["ldd", str(timed_bin)], text=True)
    return {
        "build_dir": str(build_dir),
        "reused": False,
        "nvcc": str(nvcc_bin),
        "nvcc_version": nvcc_ver,
        "arch": arch,
        "attention_o_sha256": registered_sha,
        "attention_ref": str(ref_bin),
        "attention_ref_sha256": _sha256_file(ref_bin),
        "attention_timed": str(timed_bin),
        "attention_timed_sha256": _sha256_file(timed_bin),
        "ldd_timed": ldd_out,
    }


def _extract_nsys_durations_ns(sqlite_path: Path, rows: int) -> list[int]:
    """Extract all 21 (sweep, sparse_mla_prefill_mg_dual_kernel) pairs from nsys sqlite."""
    with sqlite3.connect(sqlite_path.as_uri() + "?mode=ro", uri=True) as db:
        kernels = db.execute(
            """
            SELECT n.value, k.start, k.end, k.gridX, k.gridY, k.gridZ,
                   k.blockX, k.blockY, k.blockZ, k.dynamicSharedMemory, k.streamId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds n ON k.demangledName = n.id
            ORDER BY k.start
            """
        ).fetchall()

    expected_pairs = GRAPH_REPLAYS
    if len(kernels) != expected_pairs * 2:
        raise RuntimeError(
            f"Expected {expected_pairs * 2} kernel records in {sqlite_path}, got {len(kernels)}"
        )

    durations: list[int] = []
    for idx, (sweep_k, target_k) in enumerate(zip(kernels[::2], kernels[1::2])):
        if "sweep(" not in sweep_k[0] or sweep_k[3:10] != (SWEEP_BLOCKS, 1, 1, 256, 1, 1, 0):
            raise RuntimeError(f"Unexpected L2 sweep kernel at pair {idx}: {sweep_k}")
        if "sparse_mla_prefill_mg_dual_kernel<" not in target_k[0]:
            raise RuntimeError(f"Unexpected target kernel name at pair {idx}: {target_k[0]}")
        if target_k[3:10] != (2 * rows, 1, 1, ATTN_THREADS, 1, 1, ATTN_SMEM):
            raise RuntimeError(
                f"Unexpected target launch config at pair {idx} for rows={rows}: {target_k[3:10]}"
            )
        if sweep_k[10] != target_k[10]:
            raise RuntimeError(f"Sweep/target stream mismatch at pair {idx}: {sweep_k[10]} vs {target_k[10]}")
        if not (sweep_k[1] < sweep_k[2] <= target_k[1] < target_k[2]):
            raise RuntimeError(f"Non-monotonic timestamps at pair {idx}: sweep={sweep_k[1:3]}, target={target_k[1:3]}")
        durations.append(int(target_k[2] - target_k[1]))
    return durations


def _parse_clock_csv(
    csv_path: Path,
    window_us: tuple[int, int] | None,
    *,
    suite: str,
    case_label: str,
    block: int,
    rows: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    text = csv_path.read_text(encoding="utf-8").strip()
    if not text:
        return all_rows, window_rows
    for raw in csv.reader(text.splitlines()):
        if len(raw) < 5:
            continue
        stamp_s, sm_s, mem_s, pwr_s, util_s = [c.strip() for c in raw[:5]]
        try:
            dt = datetime.strptime(stamp_s, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        ts_us = dt.timestamp() * 1_000_000.0
        sm_mhz = int(float(sm_s)) if sm_s and sm_s != "[N/A]" else None
        mem_mhz = int(float(mem_s)) if mem_s and mem_s != "[N/A]" else None
        power_w = float(pwr_s) if pwr_s and pwr_s != "[N/A]" else None
        util_pct = int(float(util_s)) if util_s and util_s != "[N/A]" else None
        in_win = bool(window_us is not None and window_us[0] <= ts_us <= window_us[1])
        rec = {
            "suite": suite,
            "case": case_label,
            "block": block,
            "rows": rows,
            "in_sample_window": in_win,
            "timestamp_utc": dt.isoformat(),
            "sm_mhz": sm_mhz,
            "mem_mhz": mem_mhz,
            "power_w": power_w,
            "util_gpu_pct": util_pct,
        }
        all_rows.append(rec)
        if in_win:
            window_rows.append(rec)
    return all_rows, window_rows


def _capture_reference_output(
    *,
    ref_bin: Path,
    capture_dir: Path,
    rows: int,
    env: dict[str, str],
    ref_work_dir: Path,
    write_out_bin: bool = True,
) -> tuple[dict[str, Any], str]:
    ref_work_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(ref_bin), str(capture_dir), str(rows)],
        cwd=str(ref_work_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"attention_ref failed for rows={rows} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if "PASS native_reference" not in proc.stdout:
        raise RuntimeError(f"attention_ref output missing PASS marker:\n{proc.stdout}")

    bf16_path = ref_work_dir / "bf16.bin"
    lse_path = ref_work_dir / "lse.bin"
    exp_bf16_bytes = rows * HEADS * HEAD_DIM * 2
    exp_lse_bytes = rows * HEADS * 4
    if bf16_path.stat().st_size != exp_bf16_bytes:
        raise RuntimeError(f"Unexpected bf16.bin size: {bf16_path.stat().st_size} != {exp_bf16_bytes}")
    if lse_path.stat().st_size != exp_lse_bytes:
        raise RuntimeError(f"Unexpected lse.bin size: {lse_path.stat().st_size} != {exp_lse_bytes}")

    bf16_sha = _sha256_file(bf16_path)
    lse_sha = _sha256_file(lse_path)
    if write_out_bin:
        shutil.copy2(bf16_path, capture_dir / "out.bin")
    out_meta = {
        "file": "out.bin",
        "shape": [rows, 1, HEADS, HEAD_DIM],
        "dtype": "bfloat16",
        "bytes": exp_bf16_bytes,
        "sha256": bf16_sha,
    }
    return out_meta, lse_sha


def _measure_single_block(
    *,
    nsys_bin: Path,
    timed_bin: Path,
    capture_dir: Path,
    rows: int,
    suite: str,
    case_label: str,
    block: int,
    env: dict[str, str],
    run_dir: Path,
    expected_bf16_prefix_sha: str | None,
    expected_lse_prefix_sha: str | None,
    keep_traces: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_base = run_dir / "trace"
    nsys_rep = run_dir / "trace.nsys-rep"
    sqlite_path = run_dir / "trace.sqlite"
    clocks_csv = run_dir / "clocks.csv"
    log_path = run_dir / "run.log"

    run_env = {**env, "TRACE_ROW": "1", "TZ": "UTC"}
    target_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    with clocks_csv.open("w", encoding="utf-8") as clk_fh, log_path.open("w", encoding="utf-8") as log_fh:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                target_gpu,
                "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "10",
            ],
            stdout=clk_fh,
            stderr=subprocess.DEVNULL,
            env=run_env,
        )
        try:
            subprocess.run(
                [
                    str(nsys_bin),
                    "profile",
                    "--trace=cuda",
                    "--sample=none",
                    "--cpuctxsw=none",
                    "--cuda-graph-trace=node",
                    "--capture-range=cudaProfilerApi",
                    "--capture-range-end=stop",
                    "-o",
                    str(trace_base),
                    str(timed_bin),
                    str(capture_dir),
                    str(rows),
                ],
                cwd=str(run_dir),
                env=run_env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                check=True,
            )
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)

    output = log_path.read_text(encoding="utf-8")
    for required in ("PASS L2 sweep checksums", "unequal_bits=0 ", "PASS all 64 heads"):
        if required not in output:
            raise RuntimeError(
                f"Timed verification failed for {case_label} block={block}; missing {required!r}\n{output}"
            )

    bf16_file = run_dir / "bf16.bin"
    lse_file = run_dir / "lse.bin"
    if bf16_file.stat().st_size != rows * HEADS * HEAD_DIM * 2:
        raise RuntimeError(f"bf16.bin size mismatch for {case_label} block={block}")
    if lse_file.stat().st_size != rows * HEADS * 4:
        raise RuntimeError(f"lse.bin size mismatch for {case_label} block={block}")

    bf16_sha = _sha256_file(bf16_file)
    lse_sha = _sha256_file(lse_file)
    if expected_bf16_prefix_sha is not None and bf16_sha != expected_bf16_prefix_sha:
        raise RuntimeError(f"bf16.bin SHA-256 mismatch vs reference for {case_label} block={block}")
    if expected_lse_prefix_sha is not None and lse_sha != expected_lse_prefix_sha:
        raise RuntimeError(f"lse.bin SHA-256 mismatch vs reference for {case_label} block={block}")

    subprocess.run(
        [str(nsys_bin), "export", "--type", "sqlite", "-o", str(sqlite_path), str(nsys_rep)],
        cwd=str(run_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    nsys_stats = subprocess.run(
        [str(nsys_bin), "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", str(sqlite_path)],
        cwd=str(run_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    durations_ns = _extract_nsys_durations_ns(sqlite_path, rows)
    m_begin = re.search(r"samples_begin_unix_us=(\d+)", output)
    m_end = re.search(r"samples_end_unix_us=(\d+)", output)
    window_us = (int(m_begin.group(1)), int(m_end.group(1))) if (m_begin and m_end) else None

    all_clk_rows, win_clk_rows = _parse_clock_csv(
        clocks_csv, window_us, suite=suite, case_label=case_label, block=block, rows=rows
    )
    clk_source = win_clk_rows if win_clk_rows else all_clk_rows
    sm_vals = [c["sm_mhz"] for c in clk_source if c["sm_mhz"] is not None]
    mem_vals = [c["mem_mhz"] for c in clk_source if c["mem_mhz"] is not None]
    pwr_vals = [c["power_w"] for c in clk_source if c["power_w"] is not None]

    if not keep_traces:
        for tmp_file in (nsys_rep, sqlite_path, bf16_file, lse_file):
            if tmp_file.exists():
                tmp_file.unlink()

    record: dict[str, Any] = {
        "suite": suite,
        "case": case_label,
        "block": block,
        "rows": rows,
        "ns": durations_ns,
        "median_us": float(median(durations_ns)) / 1000.0,
        "bf16_sha256": bf16_sha,
        "lse_sha256": lse_sha,
        "window_us": list(window_us) if window_us is not None else None,
        "sm_mhz_samples": sm_vals,
        "mem_mhz_samples": mem_vals,
        "power_w_samples": pwr_vals,
        "nsys_kern_sum_csv": nsys_stats.stdout.strip() if nsys_stats.returncode == 0 else None,
    }
    return record, (all_clk_rows if all_clk_rows else win_clk_rows)


def _mad(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    med = float(median(values))
    return float(median([abs(v - med) for v in values]))


def _summarize_case(
    *,
    suite: str,
    case_label: str,
    rows: int,
    records: Sequence[dict[str, Any]],
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ordered_recs = sorted(records, key=lambda rec: int(rec["block"]))
    blk_medians_us = [float(median(r["ns"])) / 1000.0 for r in ordered_recs]
    all_samples_us = [ns / 1000.0 for r in ordered_recs for ns in r["ns"]]
    sm_all = [x for r in ordered_recs for x in r["sm_mhz_samples"]]
    mem_all = [x for r in ordered_recs for x in r["mem_mhz_samples"]]
    pwr_all = [x for r in ordered_recs for x in r["power_w_samples"]]

    sorted_blk = sorted(blk_medians_us)
    out: dict[str, Any] = {
        "case": case_label,
        "suite": suite,
        "rows": rows,
        "ctas": 2 * rows,
        "blocks": len(ordered_recs),
        "samples_per_block": len(ordered_recs[0]["ns"]),
        "total_samples": len(all_samples_us),
        "measured_us": float(median(blk_medians_us)),
        "mad_block_median_us": _mad(blk_medians_us),
        "all_samples_median_us": float(median(all_samples_us)),
        "all_samples_mad_us": _mad(all_samples_us),
        "min_block_median_us": sorted_blk[0],
        "max_block_median_us": sorted_blk[-1],
        "block_medians_us": blk_medians_us,
        "sm_mhz_median": float(median(sm_all)) if sm_all else None,
        "mem_mhz_median": float(median(mem_all)) if mem_all else None,
        "power_w_median": float(median(pwr_all)) if pwr_all else None,
    }
    if extra_fields:
        out.update(extra_fields)
    return out


def _collect_env_metadata(
    *,
    launcher_info: Mapping[str, Any],
    nsys_bin: Path,
    out_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    nsys_ver = subprocess.check_output([str(nsys_bin), "--version"], text=True).strip()
    smi_query = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,pci.bus_id,clocks.max.sm,clocks.max.mem,"
            "clocks.gr,clocks.mem,power.limit,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    smi_q_full = subprocess.check_output(["nvidia-smi", "-q"], text=True)
    smi_q_path = out_dir / "nvidia_smi_q.txt"
    if overwrite:
        smi_q_path.write_text(smi_q_full, encoding="utf-8")
    else:
        with smi_q_path.open("x", encoding="utf-8") as fh:
            fh.write(smi_q_full)

    return {
        "schema": BENCH_ENV_SCHEMA,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "node": platform.node(),
            "platform": platform.platform(),
            "python": sys.version,
        },
        "gpu_query_csv": smi_query,
        "nsys": str(nsys_bin),
        "nsys_version": nsys_ver,
        "launchers": dict(launcher_info),
    }


def _write_clock_log_csv(path: Path, clock_rows: Sequence[Mapping[str, Any]], *, overwrite: bool) -> None:
    fields = [
        "suite",
        "case",
        "block",
        "rows",
        "in_sample_window",
        "timestamp_utc",
        "sm_mhz",
        "mem_mhz",
        "power_w",
        "util_gpu_pct",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in clock_rows:
            writer.writerow({k: row.get(k) for k in fields})


def _write_samples_jsonl(path: Path, records: Sequence[Mapping[str, Any]], *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")


def _run_sweep_suite(
    *,
    args: argparse.Namespace,
    out_dir: Path,
    work_root: Path,
    rows_list: list[int],
    build_info: dict[str, Any] | None,
    nsys_bin: Path | None,
    env: dict[str, str] | None,
) -> None:
    max_rows = max(rows_list)
    idx_data = _generate_sweep_index_arrays(
        max_rows=max_rows,
        capacity_rows=args.capacity_rows,
        window=args.window,
        top_k=args.top_k,
        page_tokens=args.page_tokens,
        pool_main_pages=args.pool_main_pages,
        pool_extra_pages=args.pool_extra_pages,
        seed=args.seed,
    )

    manifest_shape = {
        "batch": 1,
        "length": 131072,
        "rows": args.capacity_rows,
        "prefix": max_rows,
        "top_k": args.top_k,
        "seed": args.seed,
    }
    meta_dir = out_dir / "capture_meta"

    cap_dir = work_root / "sweep"
    payload_meta = _generate_payload_tensors(
        max_rows=max_rows,
        pool_main_pages=args.pool_main_pages,
        pool_extra_pages=args.pool_extra_pages,
        seed=args.seed,
        out_dir=None if args.generate_only else cap_dir,
    )
    if args.generate_only:
        _export_capture_meta(
            meta_dir=meta_dir,
            case_label=f"sweep_q{max_rows}",
            suite="sweep",
            manifest_shape=manifest_shape,
            first=idx_data["first"],
            seed=args.seed,
            max_rows=max_rows,
            window=args.window,
            top_k=args.top_k,
            page_tokens=args.page_tokens,
            pool_main_pages=args.pool_main_pages,
            pool_extra_pages=args.pool_extra_pages,
            local_slots=idx_data["local"],
            extra_slots=idx_data["extra"],
            lens=idx_data["lens"],
            counts=idx_data["counts"],
            table_main=idx_data["table_main"],
            table_main_shape=idx_data["table_main_shape"],
            table_extra=idx_data["table_extra"],
            table_extra_shape=idx_data["table_extra_shape"],
            payload_meta=payload_meta,
            extra_meta={"requested_rows": rows_list},
            overwrite=args.overwrite,
        )
        return

    assert build_info is not None and nsys_bin is not None and env is not None
    for name, arr in (
        ("local", idx_data["local"]),
        ("extra", idx_data["extra"]),
        ("lens", idx_data["lens"]),
        ("counts", idx_data["counts"]),
        ("table_main", idx_data["table_main"]),
        ("table_extra", idx_data["table_extra"]),
    ):
        (cap_dir / f"{name}.bin").write_bytes(_i32_bytes(arr))

    ref_bin = Path(build_info["attention_ref"])
    timed_bin = Path(build_info["attention_timed"])
    out_meta, full_lse_sha = _capture_reference_output(
        ref_bin=ref_bin,
        capture_dir=cap_dir,
        rows=max_rows,
        env=env,
        ref_work_dir=work_root / "sweep_ref_max",
    )

    full_bf16_bytes = (cap_dir / "out.bin").read_bytes()
    full_lse_bytes = (work_root / "sweep_ref_max" / "lse.bin").read_bytes()
    prefix_bf16_sha: dict[int, str] = {}
    prefix_lse_sha: dict[int, str] = {}
    for r in rows_list:
        bf16_slice = full_bf16_bytes[: r * HEADS * HEAD_DIM * 2]
        lse_slice = full_lse_bytes[: r * HEADS * 4]
        prefix_bf16_sha[r] = _sha256_bytes(bf16_slice)
        prefix_lse_sha[r] = _sha256_bytes(lse_slice)
        # Also verify untimed reference output for prefix r matches prefix slice byte-for-byte.
        if r != max_rows:
            p_out_meta, p_lse_sha = _capture_reference_output(
                ref_bin=ref_bin,
                capture_dir=cap_dir,
                rows=r,
                env=env,
                ref_work_dir=work_root / f"sweep_ref_q{r}",
                write_out_bin=False,
            )
            if p_out_meta["sha256"] != prefix_bf16_sha[r] or p_lse_sha != prefix_lse_sha[r]:
                raise RuntimeError(f"Prefix causality check failed at rows={r} vs max_rows={max_rows}")

    _export_capture_meta(
        meta_dir=meta_dir,
        case_label=f"sweep_q{max_rows}",
        suite="sweep",
        manifest_shape=manifest_shape,
        first=idx_data["first"],
        seed=args.seed,
        max_rows=max_rows,
        window=args.window,
        top_k=args.top_k,
        page_tokens=args.page_tokens,
        pool_main_pages=args.pool_main_pages,
        pool_extra_pages=args.pool_extra_pages,
        local_slots=idx_data["local"],
        extra_slots=idx_data["extra"],
        lens=idx_data["lens"],
        counts=idx_data["counts"],
        table_main=idx_data["table_main"],
        table_main_shape=idx_data["table_main_shape"],
        table_extra=idx_data["table_extra"],
        table_extra_shape=idx_data["table_extra_shape"],
        payload_meta=payload_meta,
        ref_out_meta=out_meta,
        ref_lse_sha256=full_lse_sha,
        extra_meta={
            "requested_rows": rows_list,
            "prefix_reference_sha256": {
                f"q{r}": {"bf16": prefix_bf16_sha[r], "lse": prefix_lse_sha[r]} for r in rows_list
            },
        },
        overwrite=args.overwrite,
    )

    sample_records: list[dict[str, Any]] = []
    clock_rows: list[dict[str, Any]] = []
    by_row: dict[int, list[dict[str, Any]]] = {r: [] for r in rows_list}

    runs_root = out_dir / "traces" if args.keep_traces else (work_root / "sweep_runs")
    for block in range(1, args.blocks + 1):
        order = rows_list if (block % 2 == 1) else list(reversed(rows_list))
        for r in order:
            rec, clks = _measure_single_block(
                nsys_bin=nsys_bin,
                timed_bin=timed_bin,
                capture_dir=cap_dir,
                rows=r,
                suite="sweep",
                case_label=f"q{r}",
                block=block,
                env=env,
                run_dir=runs_root / f"block_{block:02d}_q{r}",
                expected_bf16_prefix_sha=prefix_bf16_sha[r],
                expected_lse_prefix_sha=prefix_lse_sha[r],
                keep_traces=args.keep_traces,
            )
            sample_records.append(rec)
            clock_rows.extend(clks)
            by_row[r].append(rec)

    case_summaries = [
        _summarize_case(suite="sweep", case_label=f"q{r}", rows=r, records=by_row[r])
        for r in rows_list
    ]
    pair_rows: list[dict[str, Any]] = []
    sorted_rows = sorted(rows_list)
    by_row_med = {c["rows"]: c["measured_us"] for c in case_summaries}
    for r_a, r_b in zip(sorted_rows[:-1], sorted_rows[1:]):
        pair_rows.append(
            {
                "pair": [r_a, r_b],
                "ratio": by_row_med[r_b] / by_row_med[r_a],
            }
        )

    timings_doc = {
        "schema": BENCH_TIMINGS_SCHEMA,
        "suite": "sweep",
        "seed": args.seed,
        "blocks": args.blocks,
        "graph_replays_per_block": GRAPH_REPLAYS,
        "window": args.window,
        "top_k": args.top_k,
        "page_tokens": args.page_tokens,
        "pool_main_pages": args.pool_main_pages,
        "pool_extra_pages": args.pool_extra_pages,
        "capacity_rows": args.capacity_rows,
        "capture_meta_dir": str(meta_dir.relative_to(out_dir)),
        "cases": case_summaries,
        "adjacent_pairs": pair_rows,
    }
    _write_json(out_dir / "native_timings.json", timings_doc, overwrite=args.overwrite)
    _write_samples_jsonl(out_dir / "samples.jsonl", sample_records, overwrite=args.overwrite)
    _write_clock_log_csv(out_dir / "clock_log.csv", clock_rows, overwrite=args.overwrite)


def _run_locality_suite(
    *,
    args: argparse.Namespace,
    out_dir: Path,
    work_root: Path,
    locality_rows: list[int],
    build_info: dict[str, Any] | None,
    nsys_bin: Path | None,
    env: dict[str, str] | None,
) -> None:
    if args.window != WINDOW or args.top_k != TOP_K or args.page_tokens != PAGE_TOKENS:
        raise ValueError(
            f"Registered attention.o requires window={WINDOW}, top_k={TOP_K}, page_tokens={PAGE_TOKENS}; "
            f"got ({args.window}, {args.top_k}, {args.page_tokens})"
        )
    slot_builder, slot_source = _resolve_locality_slot_builder()
    meta_root = out_dir / "capture_meta"

    cases_spec: list[dict[str, Any]] = []
    for r in locality_rows:
        if r < 2 or r > CAPACITY_QUERIES:
            raise ValueError(f"Locality control rows={r} out of valid range [2, {CAPACITY_QUERIES}]")
        pool_main_pages, main_controls = slot_builder(
            num_rows=r, width=args.window, page_tokens=args.page_tokens, seed=args.locality_seed
        )
        pool_extra_pages, extra_controls = slot_builder(
            num_rows=r, width=args.top_k, page_tokens=args.page_tokens, seed=args.locality_seed + 1
        )
        lens = array.array(_INT32_CODE, [args.window] * r)
        counts = array.array(_INT32_CODE, [args.top_k] * r)
        table_main = array.array(_INT32_CODE, range(pool_main_pages))
        table_extra = array.array(_INT32_CODE, range(pool_extra_pages))

        for layout in LOCALITY_LAYOUTS:
            case_label = f"q{r}_{layout}"
            cases_spec.append(
                {
                    "case": case_label,
                    "rows": r,
                    "layout": layout,
                    "pool_main_pages": pool_main_pages,
                    "pool_extra_pages": pool_extra_pages,
                    "local": main_controls[layout],
                    "extra": extra_controls[layout],
                    "lens": lens,
                    "counts": counts,
                    "table_main": table_main,
                    "table_extra": table_extra,
                }
            )

    # Hash each distinct payload once. Offline mode does not persist large buffers.
    shared_payload_meta_by_r = {}
    for spec in cases_spec:
        r = spec["rows"]
        if r not in shared_payload_meta_by_r:
            shared_payload_meta_by_r[r] = _generate_payload_tensors(
                max_rows=r,
                pool_main_pages=spec["pool_main_pages"],
                pool_extra_pages=spec["pool_extra_pages"],
                seed=args.seed + r * 31,
                out_dir=None if args.generate_only else work_root / f"locality_payload_q{r}",
            )
    if args.generate_only:
        for spec in cases_spec:
            r = spec["rows"]
            layout = spec["layout"]
            _export_capture_meta(
                meta_dir=meta_root / spec["case"],
                case_label=spec["case"],
                suite="locality",
                manifest_shape={"batch": 1, "rows": r, "prefix": r, "window": args.window, "top_k": args.top_k},
                first=None,
                seed=args.locality_seed,
                max_rows=r,
                window=args.window,
                top_k=args.top_k,
                page_tokens=args.page_tokens,
                pool_main_pages=spec["pool_main_pages"],
                pool_extra_pages=spec["pool_extra_pages"],
                local_slots=spec["local"],
                extra_slots=spec["extra"],
                lens=spec["lens"],
                counts=spec["counts"],
                table_main=spec["table_main"],
                table_main_shape=[1, spec["pool_main_pages"]],
                table_extra=spec["table_extra"],
                table_extra_shape=[1, spec["pool_extra_pages"]],
                payload_meta=shared_payload_meta_by_r[r],
                extra_meta={
                    "locality_layout": layout,
                    "locality_seed": args.locality_seed,
                    "slot_builder_source": slot_source,
                },
                overwrite=args.overwrite,
            )
        return

    assert build_info is not None and nsys_bin is not None and env is not None
    ref_bin = Path(build_info["attention_ref"])
    timed_bin = Path(build_info["attention_timed"])

    for spec in cases_spec:
        r = spec["rows"]

        cdir = work_root / f"locality_{spec['case']}"
        cdir.mkdir(parents=True, exist_ok=True)
        for fname in ("query.bin", "pool_main.bin", "pool_extra.bin", "sink.bin"):
            src = work_root / f"locality_payload_q{r}" / fname
            dst = cdir / fname
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                dst.symlink_to(src)
        for name in ("local", "extra", "lens", "counts", "table_main", "table_extra"):
            (cdir / f"{name}.bin").write_bytes(_i32_bytes(spec[name]))

        out_meta, lse_sha = _capture_reference_output(
            ref_bin=ref_bin,
            capture_dir=cdir,
            rows=r,
            env=env,
            ref_work_dir=work_root / f"locality_ref_{spec['case']}",
        )
        spec["cap_dir"] = cdir
        spec["out_bf16_sha256"] = out_meta["sha256"]
        spec["out_lse_sha256"] = lse_sha

        _export_capture_meta(
            meta_dir=meta_root / spec["case"],
            case_label=spec["case"],
            suite="locality",
            manifest_shape={"batch": 1, "rows": r, "prefix": r, "window": args.window, "top_k": args.top_k},
            first=None,
            seed=args.locality_seed,
            max_rows=r,
            window=args.window,
            top_k=args.top_k,
            page_tokens=args.page_tokens,
            pool_main_pages=spec["pool_main_pages"],
            pool_extra_pages=spec["pool_extra_pages"],
            local_slots=spec["local"],
            extra_slots=spec["extra"],
            lens=spec["lens"],
            counts=spec["counts"],
            table_main=spec["table_main"],
            table_main_shape=[1, spec["pool_main_pages"]],
            table_extra=spec["table_extra"],
            table_extra_shape=[1, spec["pool_extra_pages"]],
            payload_meta=shared_payload_meta_by_r[r],
            ref_out_meta=out_meta,
            ref_lse_sha256=lse_sha,
            extra_meta={
                "locality_layout": spec["layout"],
                "locality_seed": args.locality_seed,
                "slot_builder_source": slot_source,
            },
            overwrite=args.overwrite,
        )

    sample_records: list[dict[str, Any]] = []
    clock_rows: list[dict[str, Any]] = []
    by_case: dict[str, list[dict[str, Any]]] = {s["case"]: [] for s in cases_spec}

    runs_root = out_dir / "traces" if args.keep_traces else (work_root / "locality_runs")
    for block in range(1, args.blocks + 1):
        order = cases_spec if (block % 2 == 1) else list(reversed(cases_spec))
        for spec in order:
            rec, clks = _measure_single_block(
                nsys_bin=nsys_bin,
                timed_bin=timed_bin,
                capture_dir=spec["cap_dir"],
                rows=spec["rows"],
                suite="locality",
                case_label=spec["case"],
                block=block,
                env=env,
                run_dir=runs_root / f"block_{block:02d}_{spec['case']}",
                expected_bf16_prefix_sha=spec["out_bf16_sha256"],
                expected_lse_prefix_sha=spec["out_lse_sha256"],
                keep_traces=args.keep_traces,
            )
            rec["layout"] = spec["layout"]
            sample_records.append(rec)
            clock_rows.extend(clks)
            by_case[spec["case"]].append(rec)

    case_summaries = [
        _summarize_case(
            suite="locality",
            case_label=spec["case"],
            rows=spec["rows"],
            records=by_case[spec["case"]],
            extra_fields={
                "layout": spec["layout"],
                "pool_main_pages": spec["pool_main_pages"],
                "pool_extra_pages": spec["pool_extra_pages"],
                "capture_meta_dir": str((meta_root / spec["case"]).relative_to(out_dir)),
            },
        )
        for spec in cases_spec
    ]

    comparison: dict[str, dict[str, Any]] = {}
    for r in locality_rows:
        group = {c["layout"]: c for c in case_summaries if c["rows"] == r}
        base_contig = group["contiguous"]["measured_us"]
        base_shared = group["shared"]["measured_us"]
        comparison[f"q{r}"] = {
            layout: {
                "measured_us": group[layout]["measured_us"],
                "mad_block_median_us": group[layout]["mad_block_median_us"],
                "ratio_vs_contiguous": group[layout]["measured_us"] / base_contig,
                "ratio_vs_shared": group[layout]["measured_us"] / base_shared,
            }
            for layout in LOCALITY_LAYOUTS
        }

    timings_doc = {
        "schema": BENCH_TIMINGS_SCHEMA,
        "suite": "locality",
        "payload_seed": args.seed,
        "locality_seed": args.locality_seed,
        "slot_builder_source": slot_source,
        "blocks": args.blocks,
        "graph_replays_per_block": GRAPH_REPLAYS,
        "window": args.window,
        "top_k": args.top_k,
        "page_tokens": args.page_tokens,
        "locality_rows": locality_rows,
        "cases": case_summaries,
        "comparison": comparison,
    }
    _write_json(out_dir / "native_timings.json", timings_doc, overwrite=args.overwrite)
    _write_samples_jsonl(out_dir / "samples.jsonl", sample_records, overwrite=args.overwrite)
    _write_clock_log_csv(out_dir / "clock_log.csv", clock_rows, overwrite=args.overwrite)

    # Also emit per-layout unique-row reference files compatible with eval_stage2_csa.py score --reference.
    by_layout_dir = out_dir / "by_layout"
    for layout in LOCALITY_LAYOUTS:
        layout_cases = [c for c in case_summaries if c["layout"] == layout]
        _write_json(
            by_layout_dir / f"{layout}_timings.json",
            {
                "schema": BENCH_TIMINGS_SCHEMA,
                "suite": "locality",
                "layout": layout,
                "locality_seed": args.locality_seed,
                "cases": layout_cases,
            },
            overwrite=args.overwrite,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_stage2_csa.py",
        description="Native RTX 5090 Stage 2 CSA consumer benchmark driver.",
    )
    parser.add_argument(
        "--suite",
        choices=("sweep", "locality", "all"),
        default="sweep",
        help="Benchmark suite to run: neighboring-grid 'sweep', 'locality' controls, or 'all'.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for timings, logs, and capture_meta/.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing files in --out-dir.")
    parser.add_argument("--seed", type=int, default=20261211, help="Deterministic RNG seed for sweep capture and payloads.")
    parser.add_argument(
        "--rows",
        type=str,
        default=",".join(str(x) for x in DEFAULT_SWEEP_ROWS),
        help="Comma-separated prefix row counts for sweep suite.",
    )
    parser.add_argument("--capacity-rows", type=int, default=CAPACITY_QUERIES, help="Buffer row capacity (<= 1024).")
    parser.add_argument("--window", type=int, default=WINDOW, help="Local sliding window width (must be 128).")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Compressed extra top-k count (must be 512).")
    parser.add_argument("--page-tokens", type=int, default=PAGE_TOKENS, help="Tokens per KV page (must be 64).")
    parser.add_argument("--pool-main-pages", type=int, default=18, help="Physical pages in main KV pool for sweep suite.")
    parser.add_argument("--pool-extra-pages", type=int, default=512, help="Physical pages in extra KV pool for sweep suite.")
    parser.add_argument(
        "--locality-rows",
        type=str,
        default=",".join(str(x) for x in DEFAULT_LOCALITY_ROWS),
        help="Comma-separated row counts for fixed-useful-bytes locality controls.",
    )
    parser.add_argument("--locality-seed", type=int, default=42, help="Seed for locality-control permutation layout.")
    parser.add_argument("--blocks", type=int, default=5, help="Alternating measurement blocks per case (e.g. 5 or 21).")
    parser.add_argument("--attention-o", type=Path, default=None, help="Path to registered attention.o.")
    parser.add_argument("--sparse-dir", type=Path, default=_DEFAULT_SPARSE_DIR, help="Path containing time_row.cu and registered.sha256.")
    parser.add_argument("--build-dir", type=Path, default=None, help="Directory for compiled launchers (default: <out-dir>/build).")
    parser.add_argument("--rebuild", action="store_true", help="Force recompile attention_ref and attention_timed.")
    parser.add_argument("--nvcc", type=Path, default=None, help="Path to nvcc binary.")
    parser.add_argument("--nsys", type=Path, default=None, help="Path to nsys binary.")
    parser.add_argument("--arch", type=str, default="sm_120a", help="CUDA GPU architecture flag for nvcc (default: sm_120a).")
    parser.add_argument("--work-dir", type=Path, default=None, help="Scratch directory for heavy capture binaries and traces.")
    parser.add_argument("--keep-traces", action="store_true", help="Keep raw .nsys-rep and .sqlite trace files under --out-dir/traces/.")
    parser.add_argument("--keep-full-captures", action="store_true", help="Keep heavy query/pool/out .bin buffers under --out-dir/captures/.")
    parser.add_argument("--generate-only", action="store_true", help="Only generate deterministic capture_meta/ and manifest without GPU execution.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.blocks < 1:
        parser.error("--blocks must be >= 1")

    rows_list = _parse_int_csv(args.rows, "--rows", min_val=1, max_val=args.capacity_rows)
    locality_rows = _parse_int_csv(args.locality_rows, "--locality-rows", min_val=2, max_val=CAPACITY_QUERIES)

    out_dir = args.out_dir.resolve()
    _prepare_out_dir(out_dir, overwrite=args.overwrite)
    source_hashes = _archive_sources(args)

    build_info: dict[str, Any] | None = None
    nsys_bin: Path | None = None
    env: dict[str, str] | None = None

    if not args.generate_only:
        nvcc_bin = _discover_nvcc(args.nvcc)
        nsys_bin = _discover_nsys(args.nsys)
        sparse_dir = args.sparse_dir.resolve()
        registered_sha = _read_registered_attention_sha256(sparse_dir)
        build_dir = args.build_dir.resolve() if args.build_dir is not None else (out_dir / "build")
        attention_o = _discover_attention_o(args.attention_o, registered_sha, build_dir)
        build_info = _build_launchers(
            nvcc_bin=nvcc_bin,
            sparse_dir=sparse_dir,
            attention_o_src=attention_o,
            registered_sha=registered_sha,
            build_dir=build_dir,
            arch=args.arch,
            rebuild=bool(args.rebuild),
        )
        env = _cuda_runtime_env(nvcc_bin)
        env_doc = _collect_env_metadata(
            launcher_info=build_info,
            nsys_bin=nsys_bin,
            out_dir=out_dir,
            overwrite=args.overwrite,
        )
        env_doc["source_sha256"] = source_hashes
        _write_json(out_dir / "env.json", env_doc, overwrite=args.overwrite)
    else:
        _write_json(
            out_dir / "env.json",
            {
                "schema": BENCH_ENV_SCHEMA,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "generate_only": True,
                "source_sha256": source_hashes,
                "host": {"node": platform.node(), "platform": platform.platform(), "python": sys.version},
            },
            overwrite=args.overwrite,
        )

    def _dispatch(work_root: Path) -> None:
        if args.suite == "sweep":
            _run_sweep_suite(
                args=args,
                out_dir=out_dir,
                work_root=work_root,
                rows_list=rows_list,
                build_info=build_info,
                nsys_bin=nsys_bin,
                env=env,
            )
        elif args.suite == "locality":
            _run_locality_suite(
                args=args,
                out_dir=out_dir,
                work_root=work_root,
                locality_rows=locality_rows,
                build_info=build_info,
                nsys_bin=nsys_bin,
                env=env,
            )
        else:
            sweep_out = out_dir / "sweep"
            locality_out = out_dir / "locality"
            sweep_out.mkdir(parents=True, exist_ok=True)
            locality_out.mkdir(parents=True, exist_ok=True)
            _run_sweep_suite(
                args=args,
                out_dir=sweep_out,
                work_root=work_root / "sweep_work",
                rows_list=rows_list,
                build_info=build_info,
                nsys_bin=nsys_bin,
                env=env,
            )
            _run_locality_suite(
                args=args,
                out_dir=locality_out,
                work_root=work_root / "locality_work",
                locality_rows=locality_rows,
                build_info=build_info,
                nsys_bin=nsys_bin,
                env=env,
            )

    if args.keep_full_captures:
        cap_work = (args.work_dir.resolve() if args.work_dir is not None else (out_dir / "captures"))
        cap_work.mkdir(parents=True, exist_ok=True)
        _dispatch(cap_work)
    elif args.work_dir is not None:
        work_root = args.work_dir.resolve()
        work_root.mkdir(parents=True, exist_ok=True)
        _dispatch(work_root)
    else:
        with TemporaryDirectory(prefix="andante_stage2_csa_") as tmp_dir:
            _dispatch(Path(tmp_dir))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
