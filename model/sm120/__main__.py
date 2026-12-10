"""Check SM120 untimed capture bundles or inspect supported workload endpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .frontend import check_bundle
from .ir import CaptureError, load_endpoints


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
    args = parser.parse_args()

    if args.command == "endpoints":
        try:
            print(_format_endpoints())
        except (CaptureError, ValueError, KeyError, TypeError, OSError) as error:
            parser.error(f"Failed to load endpoints ({type(error).__name__}) {error}")
        return

    try:
        report = check_bundle(args.bundle)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.report == "-":
            print(payload, end="")
        else:
            with Path(args.report).open("x", encoding="utf-8") as handle:
                handle.write(payload)
    except (
        CaptureError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ArithmeticError,
        AssertionError,
        RuntimeError,
    ) as error:
        parser.error(f"Check failed ({type(error).__name__}) {error}")


if __name__ == "__main__":
    main()
