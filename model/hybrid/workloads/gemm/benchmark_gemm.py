#!/usr/bin/env python3
"""GEMM benchmark driver for RTX 5090 hardware validation.

Measures real GPU execution latency for various GEMM problem sizes and precisions
using cuBLAS, with accurate timing protocol (warmup + median of multiple runs).

Usage:
    python benchmark_gemm.py --output results.json
    python benchmark_gemm.py --size small --precision tf32 fp16
"""

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import median

try:
    import cupy as cp
    import cupyx.profiler
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    print("Warning: CuPy not available. Install with: pip install cupy-cuda12x", file=sys.stderr)


# Problem size suites
PROBLEM_SIZES = {
    "tiny": [
        {"M": 64, "N": 64, "K": 64, "batch": 1},
        {"M": 128, "N": 128, "K": 128, "batch": 1},
    ],
    "small": [
        {"M": 128, "N": 256, "K": 64, "batch": 1},
        {"M": 256, "N": 256, "K": 128, "batch": 1},
    ],
    "medium": [
        {"M": 1024, "N": 1024, "K": 512, "batch": 1},
        {"M": 2048, "N": 4096, "K": 1024, "batch": 1},
    ],
    "large": [
        {"M": 4096, "N": 4096, "K": 4096, "batch": 1},
        {"M": 8192, "N": 8192, "K": 2048, "batch": 1},
    ],
    "batched": [
        {"M": 1024, "N": 1024, "K": 512, "batch": 4},
        {"M": 2048, "N": 2048, "K": 1024, "batch": 2},
    ],
    "all": [],  # Will be filled with all sizes
}

# Precision configurations: (dtype, name, bytes_per_element)
PRECISION_CONFIGS = {
    "tf32": (cp.float32, "tf32", 4),  # TF32 is FP32 with implicit conversion
    "fp32": (cp.float32, "fp32", 4),
    "fp16": (cp.float16, "fp16", 2),
    "bf16": (cp.float32, "bf16", 2),  # CuPy doesn't have native bfloat16, use fp32
}

# Measurement protocol
WARMUP_RUNS = 3
TIMING_RUNS = 10


def get_gpu_name():
    """Get GPU device name."""
    if not HAS_CUPY:
        return "unknown"
    try:
        device = cp.cuda.Device()
        return device.attributes.get("Name", "unknown").decode() if isinstance(
            device.attributes.get("Name", "unknown"), bytes
        ) else str(device.attributes.get("Name", "unknown"))
    except Exception:
        return "unknown"


def benchmark_gemm(M, N, K, batch, dtype, precision_name, warmup=WARMUP_RUNS, runs=TIMING_RUNS):
    """Benchmark a single GEMM problem.

    Args:
        M, N, K: Matrix dimensions (C = A @ B, A: MxK, B: KxN, C: MxN)
        batch: Batch size
        dtype: CuPy dtype
        precision_name: Human-readable precision name
        warmup: Number of warmup runs
        runs: Number of timing runs

    Returns:
        dict with timing results and metadata
    """
    if not HAS_CUPY:
        raise RuntimeError("CuPy is required for benchmarking")

    # Allocate matrices
    if batch == 1:
        A = cp.random.randn(M, K, dtype=dtype)
        B = cp.random.randn(K, N, dtype=dtype)
    else:
        A = cp.random.randn(batch, M, K, dtype=dtype)
        B = cp.random.randn(batch, K, N, dtype=dtype)

    # Warmup runs
    for _ in range(warmup):
        C = cp.matmul(A, B)
        cp.cuda.Stream.null.synchronize()

    # Timing runs
    timings_us = []
    for _ in range(runs):
        start = cp.cuda.Event()
        end = cp.cuda.Event()

        start.record()
        C = cp.matmul(A, B)
        end.record()
        end.synchronize()

        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        timings_us.append(elapsed_ms * 1000.0)  # Convert to microseconds

    # Calculate statistics
    median_us = median(timings_us)
    min_us = min(timings_us)
    max_us = max(timings_us)

    # Calculate FLOPs and throughput
    # GEMM: 2*M*N*K FLOPs per matrix multiply, times batch
    flops = 2 * M * N * K * batch
    tflops = flops / (median_us * 1e6)  # TFLOPs/s

    # Calculate memory traffic (read A, B, write C)
    bytes_per_elem = PRECISION_CONFIGS[precision_name][2]
    read_bytes = (M * K + K * N) * bytes_per_elem * batch
    write_bytes = M * N * bytes_per_elem * batch
    total_bytes = read_bytes + write_bytes
    effective_bw_gbs = total_bytes / (median_us * 1e3)  # GB/s

    return {
        "M": M,
        "N": N,
        "K": K,
        "batch": batch,
        "precision": precision_name,
        "dtype": str(dtype),
        "latency_us": median_us,
        "latency_min_us": min_us,
        "latency_max_us": max_us,
        "latency_std_pct": (max_us - min_us) / median_us * 100,
        "flops": flops,
        "tflops": tflops,
        "read_bytes": read_bytes,
        "write_bytes": write_bytes,
        "total_bytes": total_bytes,
        "effective_bw_gbs": effective_bw_gbs,
        "warmup_runs": warmup,
        "timing_runs": runs,
    }


def generate_problem_id(M, N, K, batch, precision):
    """Generate unique problem identifier."""
    if batch == 1:
        return f"m{M}_n{N}_k{K}_{precision}"
    else:
        return f"b{batch}_m{M}_n{N}_k{K}_{precision}"


def run_benchmark_suite(size_key="all", precisions=None, output_path=None):
    """Run benchmark suite and save results.

    Args:
        size_key: Which problem size suite to run
        precisions: List of precision names to test
        output_path: Path to save JSON results
    """
    if not HAS_CUPY:
        print("ERROR: CuPy is not available. Cannot run benchmarks.", file=sys.stderr)
        print("Install with: pip install cupy-cuda12x", file=sys.stderr)
        return 1

    # Collect all sizes if "all" is requested
    if size_key == "all":
        sizes = []
        for key in ["tiny", "small", "medium", "large", "batched"]:
            sizes.extend(PROBLEM_SIZES[key])
    elif size_key in PROBLEM_SIZES:
        sizes = PROBLEM_SIZES[size_key]
    else:
        print(f"ERROR: Unknown size key '{size_key}'", file=sys.stderr)
        print(f"Available: {', '.join(PROBLEM_SIZES.keys())}", file=sys.stderr)
        return 1

    if precisions is None:
        precisions = ["tf32", "fp16"]

    # Validate precisions
    invalid = [p for p in precisions if p not in PRECISION_CONFIGS]
    if invalid:
        print(f"ERROR: Unknown precisions: {invalid}", file=sys.stderr)
        print(f"Available: {', '.join(PRECISION_CONFIGS.keys())}", file=sys.stderr)
        return 1

    # Get GPU info
    gpu_name = get_gpu_name()
    print(f"GPU: {gpu_name}")
    print(f"Problem sizes: {len(sizes)} configurations")
    print(f"Precisions: {', '.join(precisions)}")
    print(f"Warmup runs: {WARMUP_RUNS}, Timing runs: {TIMING_RUNS}")
    print()

    results = {}
    total_problems = len(sizes) * len(precisions)
    completed = 0

    for size_config in sizes:
        M = size_config["M"]
        N = size_config["N"]
        K = size_config["K"]
        batch = size_config["batch"]

        for prec in precisions:
            problem_id = generate_problem_id(M, N, K, batch, prec)
            print(f"[{completed+1}/{total_problems}] Benchmarking {problem_id}...", end=" ", flush=True)

            try:
                dtype, prec_name, _ = PRECISION_CONFIGS[prec]
                result = benchmark_gemm(M, N, K, batch, dtype, prec_name)
                results[problem_id] = result
                print(f"{result['latency_us']:.1f} μs, {result['tflops']:.2f} TFLOP/s")
            except Exception as e:
                print(f"FAILED: {e}")
                results[problem_id] = {
                    "error": str(e),
                    "M": M, "N": N, "K": K, "batch": batch, "precision": prec,
                }

            completed += 1

    # Package results
    output = {
        "schema": "andante.gemm_benchmark.v1",
        "timestamp": time.strftime("%Y%m%d-%H%M%S"),
        "gpu_name": gpu_name,
        "size_key": size_key,
        "precisions": precisions,
        "warmup_runs": WARMUP_RUNS,
        "timing_runs": TIMING_RUNS,
        "num_problems": len(results),
        "results": results,
    }

    # Save to file
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {output_path}")

    # Print summary
    print(f"\nCompleted {len(results)} problems")
    successful = [r for r in results.values() if "error" not in r]
    if successful:
        avg_tflops = sum(r["tflops"] for r in successful) / len(successful)
        print(f"Average throughput: {avg_tflops:.2f} TFLOP/s")

    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--size",
        default="all",
        choices=list(PROBLEM_SIZES.keys()),
        help="Problem size suite to benchmark"
    )
    parser.add_argument(
        "--precision",
        nargs="+",
        default=["tf32", "fp16"],
        choices=list(PRECISION_CONFIGS.keys()),
        help="Precisions to test"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON file path"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check dependencies and exit"
    )

    args = parser.parse_args()

    if args.check:
        if HAS_CUPY:
            print(f"CuPy available: {cp.__version__}")
            print(f"GPU: {get_gpu_name()}")
            return 0
        else:
            print("CuPy not available. Install with: pip install cupy-cuda12x")
            return 1

    return run_benchmark_suite(args.size, args.precision, args.output)


if __name__ == "__main__":
    sys.exit(main())

