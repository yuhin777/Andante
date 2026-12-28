"""Report direct Native timings of finite batches with all inputs prepared."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matched import report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Main checkout's experiments/level2-sm120 directory")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    report(args.archive, args.output)
