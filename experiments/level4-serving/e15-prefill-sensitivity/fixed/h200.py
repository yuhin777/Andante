"""Build the fixed sweep's H200 SXM inputs from public profiles.

Run `python h200.py /path/to/h200.json` with pyarrow and curl available.
Only config.json and the pinned AIConfigurator Core data wheel are fetched.
For offline use pass --wheel FILE and --configs DIR (v32.json, ax.json,
glm.json, mistral.json). The simulator itself does not need pyarrow.

The tables estimate per-rank times. The sparse path combines proxy kernels
and module profiles. Unsampled batches such as B=6 use interpolation and
long contexts can require extrapolation beyond the available profiles.
"""

import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from bisect import bisect_left
from functools import cache
from pathlib import Path
from statistics import median

SUFFIX = 1024
CONTEXTS = (131072, 262144, 524288, 1048576)
BATCHES = (1, 2, 4, 6, 8, 16)
WHEEL = (
    "https://files.pythonhosted.org/packages/ea/25/aa0ba62a34b329a1420d9bedeebd6e54bc3780cc79beacb2db9d57ec2b1a/"
    "aiconfigurator_core-0.12.0-cp311-abi3-manylinux_2_28_x86_64.whl"
)
WHEEL_SHA = "aadc4aad0a00bf8a61c477c62bef43de479849c3aa0b1c3078068e08309eccc4"
# Hugging Face repository, revision and SHA-256 of the unmodified config.
MODELS = {
    "v32": (
        "deepseek-ai/DeepSeek-V3.2",
        "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6",
        "c7fa8b191e9936d8e6a57d864baab82b792fae16a116416cdd3a75ba76bc5af1",
    ),
    "ax": (
        "skt/A.X-K2",
        "52db6630c21d47cee9abdf126d121d4d3abefb33",
        "b02391c3941e56bba783c27359b786a1dfd75d4203ac7eb125a801b1b3960582",
    ),
    "glm": (
        "zai-org/GLM-5.1",
        "26e1bd6e011feb778d25ae34b09b07074139d92d",
        "726e45e28d1be1636a5834048a4101a2cfe384819ad2ebe08d41f6fe04656526",
    ),
    "mistral": (
        "mistralai/Mistral-Large-4-1T-A52B",
        "6c0166e17ab8a3d504ff1553804abec9fb0993dc",
        "3081fb94f5001f34a21e08437df710bb0b6423beada9184b566a8f5b1ee46277",
    ),
}


def fetch(path, url, digest):
    data = (
        path.read_bytes()
        if path
        else subprocess.check_output(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "180", url]
        )
    )
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected contents for {path or url}")
    return data


def latency_table(wheel, group, name, axes, accept):
    """Index one H200 Parquet table by shape. All latencies here are ms."""
    import pyarrow.parquet as pq

    backend = "nccl/2.29.2" if group == "comm" else "sglang/0.5.14"
    path = f"aiconfigurator_core/systems/data/h200_sxm/{group}/{backend}/{name}_perf.parquet"
    data = pq.ParquetFile(io.BytesIO(wheel.read(path)))
    table = {}
    for batch in data.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            if row["device"] != "NVIDIA H200" or not accept(row):
                continue
            node = table
            for axis in axes[:-1]:
                node = node.setdefault(row[axis], {})
            key = row[axes[-1]]
            if key in node:
                raise ValueError(f"Duplicate {name} shape {[row[a] for a in axes]}")
            node[key] = row["latency"]
    if not table:
        raise ValueError(f"No H200 samples for {name}")
    return table


def interpolate(table, x):
    """Linear interpolation or extrapolation from the two nearest endpoints."""
    if x in table:
        return table[x]
    keys = sorted(table)
    i = min(len(keys) - 1, max(1, bisect_left(keys, x)))
    lo, hi = keys[i - 1 : i + 1]
    return table[lo] + (table[hi] - table[lo]) * (x - lo) / (hi - lo)


def extend(table, x):
    # Hold time per unit fixed beyond the last observed shape.
    last = max(table)
    return table[last] * x / last if x > last else interpolate(table, x)


def lookup(table, *shape):
    if not shape:
        return table
    x, *rest = shape
    if x in table:
        return lookup(table[x], *rest)
    keys = sorted(table)
    if x <= keys[0]:
        return lookup(table[keys[0]], *rest)
    if x >= keys[-1]:
        return lookup(table[keys[-1]], *rest) * (x / keys[-1])
    i = bisect_left(keys, x)
    return interpolate({k: lookup(table[k], *rest) for k in keys[i - 1 : i + 1]}, x)


def stream(byte_count, launches=1):
    # Model 80% of 4.8 TB/s for elementwise work and 3 us per launch.
    return byte_count / (4800e6 * 0.8) + launches * 0.003


def build(wheel, configs):
    gemm = latency_table(
        wheel,
        "gemm",
        "gemm",
        ("m", "n", "k"),
        lambda r: r["gemm_dtype"] == "bfloat16" and (r["m"] <= 16 or r["m"] >= SUFFIX),
    )
    bmm = latency_table(
        wheel,
        "mla_bmm",
        "mla_bmm",
        ("op_name", "num_heads", "num_tokens"),
        lambda r: r["bmm_dtype"] == "bfloat16" and r["num_tokens"] >= SUFFIX,
    )
    moe = latency_table(
        wheel,
        "moe",
        "moe",
        ("hidden_size", "num_tokens"),
        lambda r: (
            r["moe_dtype"] == "fp8_block"
            and r["distribution"] == "balanced"
            and r["moe_tp_size"] == 1
            and r["moe_ep_size"] == 8
            and r["num_tokens"] >= SUFFIX
            and r["hidden_size"] in (6144, 7168)
            and r["inter_size"] == 2048
            and r["topk"] == 8
            and r["num_experts"] == 256
        ),
    )
    nccl = latency_table(
        wheel,
        "comm",
        "nccl",
        ("op_name", "num_gpus", "nccl_dtype", "message_size"),
        lambda r: (
            r["message_size"] >= 1 << 20
            and r["op_name"] in ("all_gather", "reduce_scatter", "all_reduce")
        ),
    )

    def attention(name, *axes):
        return latency_table(
            wheel,
            "sparse_attention",
            name,
            (*axes, "step"),
            lambda r: (
                r["isl"] == SUFFIX
                and r["batch_size"] <= 16
                and r["step"] >= 8192
                and r["tp_size"] <= 4
            ),
        )

    scoring = attention("glm5_mqa_logits_module", "batch_size")
    select = attention("glm5_topk_module", "score_mode", "batch_size")
    sparse = attention("glm5_dsa_attn_module", "batch_size")
    module = attention(
        "dsa_context_module", "model", "tp_size", "batch_size", "kv_cache_dtype"
    )
    ds, glm = "deepseek-ai/DeepSeek-V3.2", "zai-org/GLM-5"

    def grid(table, b, length):
        # The sub-kernel profiles use prefix length, excluding the suffix.
        return interpolate(
            {
                n: extend({s + SUFFIX: t for s, t in steps.items()}, length)
                for n, steps in table.items()
            },
            b,
        )

    def full(ref, tp, b, prefix, dtype="fp8"):
        return extend(
            {
                n: interpolate(curves[dtype], prefix)
                for n, curves in module[ref][tp].items()
            },
            b,
        )

    # Estimate the 64-head scoring cost by differencing full modules at
    # matched 64 local MLA heads. Only the 32-head scorer has a direct table.
    slopes = []
    for n in (1, 2, 4, 8):
        for lo, hi in ((16384, 131072), (32768, 162816), (16384, 162816)):
            deepseek = full(ds, 2, n, hi) - full(ds, 2, n, lo)
            gl = full(glm, 1, n, hi) - full(glm, 1, n, lo)
            slope = grid(scoring, n, hi + SUFFIX) - grid(scoring, n, lo + SUFFIX)
            slopes.append(1 + (deepseek - gl) / slope)
    head_scale = median(slopes)

    @cache
    def mm(m, n, k):
        return max(lookup(gemm, m, n, k), 2 * m * n * k / 989e9)

    def projections(key, tp, b):
        a = configs[key]
        h, m = a["hidden_size"], SUFFIX * b
        heads, j = a["num_attention_heads"] // tp, a["index_n_heads"]
        v, nope, rank = (
            a["v_head_dim"],
            a["qk_nope_head_dim"],
            a.get("q_lora_rank") or h,
        )
        pre = 0 if rank == h else mm(m, rank, h) + stream(4 * m * rank)
        iq = mm(m, 128 * j, rank) + mm(m, 128 + j, h) + stream(6 * m * 128 * j, 3)
        kv = mm(m, 576, h) + stream(4 * m * 576 + 656 * m, 2)
        q = mm(
            m,
            heads * (nope + 64 + (128 if key == "ax" else 0)),
            rank * (2 if key == "ax" else 1),
        )
        q += lookup(bmm["mla_gen_pre"][heads], m) * nope / 128 + stream(
            4 * m * heads * 64, 2
        )
        post = (
            lookup(bmm["mla_gen_post"][heads], m) * v / 128
            + mm(m, h, v * heads)
            + stream(4 * m * v * heads)
        )
        if key == "ax":
            post += stream(6 * m * heads * v, 2)
        return pre + q + iq + kv, post, iq, kv

    def local(key, tp, b):
        a = configs[key]
        h, m = a["hidden_size"], SUFFIX * b

        def ffn(width):
            i = width // tp
            return mm(m, 2 * i, h) + mm(m, h, i) + stream(m * i * 6)

        norms = stream(12 * m * h, 4)
        if key == "ax":
            norms += 2 * (mm(m, 16, h) + mm(m, h, 16) + stream(6 * m * h, 2))
        return {
            "post": projections(key, tp, b)[1],
            "shared": ffn(a["moe_intermediate_size"]),
            "dense": ffn(a["intermediate_size"]),
            "embedding": stream(4 * m * h),
            "residual_norms": norms,
            "merge": stream(6 * m * h),
            "head": mm(b, a["vocab_size"], h) + stream(4 * b * a["vocab_size"], 2),
        }

    def experts(key, m):
        a = configs[key]
        h, count, rows = a["hidden_size"], a["n_routed_experts"], m * SUFFIX
        # The balanced fused EP8 table includes local dispatch and reduction.
        scale = a["moe_intermediate_size"] * count / (2048 * 256)
        return {
            "gate_dispatch": mm(rows, count, h) + stream(8 * rows * count, 2),
            "routed": scale * extend(moe[h], rows),
        }

    def dsa(key, tp, b, length):
        heads = configs[key]["num_attention_heads"] // tp
        ref = ds if key in ("ax", "v32") else glm
        ref_tp = (128 if ref == ds else 64) // heads
        scale = head_scale if ref == ds else 1
        base = 131072

        def consumer(name, degree):
            # Fixed Top-2048, with the FP8 cache overhead from paired modules.
            packing = median(
                full(name, degree, b, p) - full(name, degree, b, p, "bfloat16")
                for p in (65536, 131072, 162816)
            )
            return grid(sparse, b, base) * max(1, heads / 64) + packing

        mla = consumer(ds, 1) if heads == 128 else consumer(glm, 64 // heads)
        pre, _, iq, kv = projections(key, tp, b)
        ref_pre, ref_post, _, _ = projections("v32" if ref == ds else "glm", ref_tp, b)
        # Keep unexplained positive module time outside the accelerated window.
        known = (
            scale * grid(scoring, b, base)
            + grid(select["flat"], b, base)
            + consumer(ref, ref_tp)
            + ref_pre
            + ref_post
        )
        extra = max(0, full(ref, ref_tp, b, base - SUFFIX) - known)
        idx = scale * grid(scoring, b, length) + grid(select["top_last"], b, length)
        times = {"index": idx, "mla": mla, "prep": pre + extra}
        if key == "mistral":
            times.update(reuse_topk=pre - iq, reuse_kv=pre + extra - kv)
        return times

    def ns(times):
        result = {k: round(v * 1e6) for k, v in times.items()}
        if min(result.values()) <= 0:
            raise ValueError("Nonpositive service time")
        return result

    tables = {}
    for key in configs:
        shapes = [(2, b) for b in BATCHES] + [(1, 1), (1, 2)]
        tables[key] = {
            "local": {f"{t}-{b}": ns(local(key, t, b)) for t, b in shapes},
            "ep": {m: ns(experts(key, m)) for m in (1, 2, 4, 8, 16, 24, 32, 64)},
            "dsa": {
                f"{length}-{t}-{b}": ns(dsa(key, t, b, length))
                for t, b in shapes
                for length in CONTEXTS
            },
        }
    return {"config": configs, "times": tables, "nccl": nccl}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--configs", type=Path)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    configs = {}
    for key, (repo, rev, digest) in MODELS.items():
        raw = fetch(
            args.configs / f"{key}.json" if args.configs else None,
            f"https://huggingface.co/{repo}/resolve/{rev}/config.json",
            digest,
        )
        data = json.loads(raw)
        cfg = data.get("text_config", data)
        if key == "mistral":
            cfg["quantization_config"] = data["quantization_config"]
        configs[key] = cfg
    with zipfile.ZipFile(io.BytesIO(fetch(args.wheel, WHEEL, WHEEL_SHA))) as wheel:
        profile = build(wheel, configs)
    with args.output.open("x") as f:
        json.dump(profile, f, indent=2)


if __name__ == "__main__":
    main()
