"""Pure utility functions for GEMM validation (no framework dependencies)."""

from statistics import mean


def parse_problem_id(problem_id):
    """Parse problem ID back into components.

    Examples:
        "m2048_n4096_k1024_tf32" -> (2048, 4096, 1024, 1, "tf32")
        "b4_m1024_n1024_k512_fp16" -> (1024, 1024, 512, 4, "fp16")
    """
    parts = problem_id.split("_")

    # Check if batched
    if parts[0].startswith("b"):
        batch = int(parts[0][1:])
        m_idx, n_idx, k_idx, prec_idx = 1, 2, 3, 4
    else:
        batch = 1
        m_idx, n_idx, k_idx, prec_idx = 0, 1, 2, 3

    M = int(parts[m_idx][1:])  # Remove 'm' prefix
    N = int(parts[n_idx][1:])  # Remove 'n' prefix
    K = int(parts[k_idx][1:])  # Remove 'k' prefix
    precision = parts[prec_idx]

    return M, N, K, batch, precision


def compare_results(measurements_data, predictions_result, analysis):
    """Compare measured vs predicted results.

    Args:
        measurements_data: Benchmark measurements
        predictions_result: Framework prediction results
        analysis: Framework analysis data

    Returns:
        dict: Comparison results with errors and statistics
    """
    # Extract core MHz for cycle-to-time conversion
    core_mhz = predictions_result["core_mhz"]

    # Build prediction lookup by case ID
    pred_lookup = {}
    for pred in predictions_result["results"]:
        case = pred["case"]
        # Convert cycles to microseconds
        complete_cycles = pred["cycles"]["complete"]
        complete_us = complete_cycles / core_mhz  # cycles / MHz = us
        pred_lookup[case] = {
            "cycles": pred["cycles"],
            "latency_us": complete_us,
        }

    # Compare each problem
    comparisons = {}
    errors = []

    for problem_id, measurement in measurements_data["results"].items():
        # Skip failed measurements
        if "error" in measurement:
            continue

        if problem_id not in pred_lookup:
            continue

        prediction = pred_lookup[problem_id]
        measured_us = measurement["latency_us"]
        predicted_us = prediction["latency_us"]

        # Calculate error
        error_pct = ((predicted_us - measured_us) / measured_us) * 100
        abs_error_pct = abs(error_pct)

        comparisons[problem_id] = {
            "measured_us": measured_us,
            "predicted_us": predicted_us,
            "error_pct": error_pct,
            "abs_error_pct": abs_error_pct,
            "predicted_cycles": prediction["cycles"],
            "measurement": {
                "M": measurement["M"],
                "N": measurement["N"],
                "K": measurement["K"],
                "batch": measurement["batch"],
                "precision": measurement["precision"],
                "tflops": measurement.get("tflops", 0),
            },
            "analysis": analysis.get(problem_id, {}),
        }

        errors.append(abs_error_pct)

    # Calculate statistics
    if errors:
        stats = {
            "num_problems": len(errors),
            "mean_error_pct": mean(errors),
            "max_error_pct": max(errors),
            "min_error_pct": min(errors),
            "within_10pct": sum(1 for e in errors if e < 10),
            "within_20pct": sum(1 for e in errors if e < 20),
            "within_30pct": sum(1 for e in errors if e < 30),
        }
        stats["pass_rate_10pct"] = stats["within_10pct"] / stats["num_problems"] * 100
        stats["pass_rate_20pct"] = stats["within_20pct"] / stats["num_problems"] * 100
    else:
        stats = {"num_problems": 0, "error": "No valid comparisons"}

    return {
        "statistics": stats,
        "comparisons": comparisons,
    }


def generate_markdown_report(validation_results, measurements_data, predictions_result):
    """Generate markdown report table.

    Args:
        validation_results: Comparison results
        measurements_data: Benchmark measurements
        predictions_result: Framework predictions

    Returns:
        str: Markdown formatted report
    """
    lines = []
    lines.append("# GEMM Validation Report")
    lines.append("")
    lines.append(f"**GPU**: {measurements_data.get('gpu_name', 'unknown')}")
    lines.append(f"**Core MHz**: {predictions_result['core_mhz']}")
    lines.append(f"**Hardware**: {predictions_result['hardware']}")
    lines.append("")

    stats = validation_results["statistics"]
    if "error" in stats:
        lines.append(f"**Error**: {stats['error']}")
        return "\n".join(lines)

    lines.append("## Summary Statistics")
    lines.append("")
    lines.append(f"- **Total problems**: {stats['num_problems']}")
    lines.append(f"- **Mean absolute error**: {stats['mean_error_pct']:.2f}%")
    lines.append(f"- **Max absolute error**: {stats['max_error_pct']:.2f}%")
    lines.append(f"- **Min absolute error**: {stats['min_error_pct']:.2f}%")
    lines.append(f"- **Within 10% error**: {stats['within_10pct']} ({stats['pass_rate_10pct']:.1f}%)")
    lines.append(f"- **Within 20% error**: {stats['within_20pct']} ({stats['pass_rate_20pct']:.1f}%)")
    lines.append("")

    # Pass/fail threshold
    threshold = 10.0
    if stats['mean_error_pct'] < threshold:
        lines.append(f"✅ **PASS**: Mean error < {threshold}%")
    else:
        lines.append(f"❌ **FAIL**: Mean error ≥ {threshold}%")
    lines.append("")

    # Detailed comparison table
    lines.append("## Detailed Results")
    lines.append("")
    lines.append("| Problem ID | Measured (μs) | Predicted (μs) | Error (%) | TFLOP/s |")
    lines.append("|------------|---------------|----------------|-----------|---------|")

    comparisons = validation_results["comparisons"]
    # Sort by absolute error descending
    sorted_problems = sorted(
        comparisons.items(),
        key=lambda x: x[1]["abs_error_pct"],
        reverse=True
    )

    for problem_id, comp in sorted_problems:
        measured = comp["measured_us"]
        predicted = comp["predicted_us"]
        error = comp["error_pct"]
        tflops = comp["measurement"].get("tflops", 0)

        lines.append(
            f"| {problem_id} | {measured:.1f} | {predicted:.1f} | "
            f"{error:+.2f} | {tflops:.2f} |"
        )

    lines.append("")
    return "\n".join(lines)
