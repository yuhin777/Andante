#!/usr/bin/env python3
"""Validate unified framework GEMM predictions against hardware measurements.

Loads benchmark measurements, runs framework predictions for the same problems,
and compares predicted vs measured latency to calculate error metrics.

Usage:
    python validate_predictions.py \\
        --measurements benchmark_results.json \\
        --calibration calibration.json \\
        --output validation_report.json
"""

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import Hardware, request, evaluate

# Import utility functions
sys.path.insert(0, str(Path(__file__).parent))
from validation_utils import parse_problem_id, compare_results, generate_markdown_report


def load_measurements(measurements_path):
    """Load benchmark measurements from JSON.

    Returns:
        dict: measurement_data with schema and results
    """
    path = Path(measurements_path)
    if not path.exists():
        raise FileNotFoundError(f"Measurements file not found: {path}")

    with path.open() as f:
        data = json.load(f)

    if data.get("schema") != "andante.gemm_benchmark.v1":
        raise ValueError(f"Unknown measurement schema: {data.get('schema')}")

    return data


def load_calibration(calibration_path):
    """Load calibration parameters from JSON.

    Returns:
        dict: calibration parameters
    """
    path = Path(calibration_path)
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    with path.open() as f:
        return json.load(f)


def build_prediction_request(measurements_data, calibration, hardware_name="rtx5090"):
    """Build a prediction request from measurement data.

    Args:
        measurements_data: Benchmark measurement results
        calibration: Calibration parameters
        hardware_name: Hardware profile name

    Returns:
        dict: Request object for framework evaluation
    """
    # Extract problems from measurements
    problems = []
    for problem_id, result in measurements_data["results"].items():
        # Skip failed measurements
        if "error" in result:
            continue

        M, N, K, batch, precision = parse_problem_id(problem_id)

        problems.append({
            "id": problem_id,
            "M": M,
            "N": N,
            "K": K,
            "batch": batch,
            "precision": precision,
        })

    # Build request
    hardware = Hardware.load(hardware_name)
    inputs = {"problems": problems}

    return request("gemm", hardware, calibration, inputs)


def run_predictions(prediction_request):
    """Run framework predictions.

    Args:
        prediction_request: Request dict for framework

    Returns:
        tuple: (prediction_result, analysis)
    """
    return evaluate(prediction_request)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--measurements",
        type=Path,
        required=True,
        help="Path to benchmark measurements JSON"
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="Path to calibration parameters JSON"
    )
    parser.add_argument(
        "--hardware",
        default="rtx5090",
        help="Hardware profile name (default: rtx5090)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output validation report JSON path"
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        help="Optional markdown report output path"
    )

    args = parser.parse_args()

    try:
        # Load measurements
        print(f"Loading measurements from {args.measurements}...")
        measurements_data = load_measurements(args.measurements)
        print(f"  Loaded {len(measurements_data['results'])} measurements")

        # Load calibration
        print(f"Loading calibration from {args.calibration}...")
        calibration = load_calibration(args.calibration)

        # Build prediction request
        print("Building prediction request...")
        pred_request = build_prediction_request(
            measurements_data,
            calibration,
            args.hardware
        )
        print(f"  Request contains {len(pred_request['inputs']['problems'])} problems")

        # Run predictions
        print("Running framework predictions...")
        pred_result, analysis = run_predictions(pred_request)
        print(f"  Generated {len(pred_result['results'])} predictions")

        # Compare results
        print("Comparing predictions vs measurements...")
        validation_results = compare_results(measurements_data, pred_result, analysis)

        stats = validation_results["statistics"]
        if "error" not in stats:
            print(f"\nValidation Statistics:")
            print(f"  Mean error: {stats['mean_error_pct']:.2f}%")
            print(f"  Max error: {stats['max_error_pct']:.2f}%")
            print(f"  Pass rate (<10%): {stats['pass_rate_10pct']:.1f}%")

            if stats['mean_error_pct'] < 10.0:
                print(f"\n✅ PASS: Mean error < 10%")
            else:
                print(f"\n❌ FAIL: Mean error ≥ 10%")

        # Package output
        output_data = {
            "schema": "andante.gemm_validation.v1",
            "measurements_file": str(args.measurements),
            "calibration_file": str(args.calibration),
            "hardware": args.hardware,
            "prediction_request": pred_request,
            "predictions": pred_result,
            "validation": validation_results,
        }

        # Save JSON output
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nValidation results saved to {args.output}")

        # Generate and save markdown report
        if args.markdown:
            markdown_report = generate_markdown_report(
                validation_results,
                measurements_data,
                pred_result
            )
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(markdown_report)
            print(f"Markdown report saved to {args.markdown}")

        return 0

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
