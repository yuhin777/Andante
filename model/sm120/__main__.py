"""CLI for SM120 untimed captures, plan/profile validation, lowering, occupancy and prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .frontend import check_bundle
from .ir import CaptureError, load_endpoints, lower
from .predict import predict_plan, template_occupancy_report


def _format_endpoints() -> str:
    doc = load_endpoints()
    lines: list[str] = []
    for wl_name, wl_spec in doc["workloads"].items():
        stage_names = [st["name"] for st in wl_spec["stages"]]
        for ep_name, ep_spec in wl_spec["endpoints"].items():
            status = ep_spec["status"]
            if status == "available":
                first = ep_spec["first"]
                seq = " -> ".join(stage_names[stage_names.index(first) :])
                lines.append(f"{wl_name} {ep_name} {status} ({seq})")
            else:
                reason = ep_spec.get("reason", "unavailable")
                lines.append(f"{wl_name} {ep_name} {status}: {reason}")
    return "\n".join(lines)


def _write_text_or_stdout(payload: str, target: str) -> None:
    if target == "-":
        print(payload, end="")
    else:
        with Path(target).open("x", encoding="utf-8") as handle:
            handle.write(payload)


def _nonempty_path_arg(value: str) -> Path:
    if value == "":
        raise argparse.ArgumentTypeError("--arrays-dir must not be empty")
    return Path(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("endpoints", help="List workloads, endpoints and availability status")

    check_cmd = sub.add_parser("check", help="Validate a capture bundle and write its report")
    check_cmd.add_argument("bundle", type=Path)
    check_cmd.add_argument(
        "report",
        nargs="?",
        default="-",
        help="Output JSON path (created exclusively) or '-' for stdout",
    )

    lower_cmd = sub.add_parser("lower", help="Validate and lower a plan and profile")
    lower_cmd.add_argument("plan", type=Path)
    lower_cmd.add_argument("profile", type=Path)
    lower_cmd.add_argument(
        "output",
        nargs="?",
        default="-",
        help="Output lowered text path (created exclusively) or '-' for stdout",
    )
    lower_cmd.add_argument(
        "--arrays-dir",
        type=_nonempty_path_arg,
        default=None,
        help="Directory resolving array relative paths (defaults to plan parent directory)",
    )

    predict_cmd = sub.add_parser(
        "predict", help="Validate, lower, run sm120-engine and write prediction JSON"
    )
    predict_cmd.add_argument("plan", type=Path)
    predict_cmd.add_argument("profile", type=Path)
    predict_cmd.add_argument(
        "output",
        nargs="?",
        default="-",
        help="Output JSON path (created exclusively) or '-' for stdout",
    )
    predict_cmd.add_argument(
        "--arrays-dir",
        type=_nonempty_path_arg,
        default=None,
        help="Directory resolving array relative paths (defaults to plan parent directory)",
    )

    occ_cmd = sub.add_parser(
        "occupancy", help="Compute diagnostic per-template occupancy for a plan and profile"
    )
    occ_cmd.add_argument("plan", type=Path)
    occ_cmd.add_argument("profile", type=Path)
    occ_cmd.add_argument(
        "output",
        nargs="?",
        default="-",
        help="Output JSON path (created exclusively) or '-' for stdout",
    )
    occ_cmd.add_argument(
        "--arrays-dir",
        type=_nonempty_path_arg,
        default=None,
        help="Directory resolving array relative paths (defaults to plan parent directory)",
    )

    args = parser.parse_args()

    if args.command == "endpoints":
        try:
            print(_format_endpoints())
        except (CaptureError, ValueError, KeyError, TypeError, OSError) as error:
            parser.error(f"Failed to load endpoints ({type(error).__name__}) {error}")
        return

    caught = (
        CaptureError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ArithmeticError,
        AssertionError,
        RuntimeError,
    )

    if args.command == "check":
        try:
            report = check_bundle(args.bundle)
            payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
            _write_text_or_stdout(payload, args.report)
        except caught as error:
            parser.error(f"Check failed ({type(error).__name__}) {error}")
        return

    if args.command == "lower":
        try:
            arrays_dir = args.arrays_dir if args.arrays_dir is not None else args.plan.parent
            text = lower(args.plan, args.profile, arrays_dir=arrays_dir)
            _write_text_or_stdout(text, args.output)
        except caught as error:
            parser.error(f"Lower failed ({type(error).__name__}) {error}")
        return

    if args.command == "predict":
        try:
            arrays_dir = args.arrays_dir if args.arrays_dir is not None else args.plan.parent
            prediction = predict_plan(args.plan, args.profile, arrays_dir=arrays_dir)
            payload = json.dumps(prediction, indent=2, allow_nan=False) + "\n"
            _write_text_or_stdout(payload, args.output)
        except caught as error:
            parser.error(f"Predict failed ({type(error).__name__}) {error}")
        return

    if args.command == "occupancy":
        try:
            arrays_dir = args.arrays_dir if args.arrays_dir is not None else args.plan.parent
            report = template_occupancy_report(
                args.plan, args.profile, arrays_dir=arrays_dir
            )
            payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
            _write_text_or_stdout(payload, args.output)
        except caught as error:
            parser.error(f"Occupancy failed ({type(error).__name__}) {error}")
        return


if __name__ == "__main__":
    main()
