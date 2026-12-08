"""List workload adapters or evaluate a self-contained request on a CPU."""

import argparse
import json
from pathlib import Path

from .core import available, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Show the installed workload names")
    run = sub.add_parser("predict", help="Evaluate a calibrated JSON request")
    run.add_argument("request", type=Path)
    run.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "list":
        print(*available(), sep="\n")
        return
    try:
        result = predict(json.loads(args.request.read_text()))
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError, AssertionError, RuntimeError) as error:
        parser.error(f"Prediction failed ({type(error).__name__}) {error}")


if __name__ == "__main__":
    main()
