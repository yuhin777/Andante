"""Compare PTX line execution counts after regrouping identical instruction text."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


def instruction_counts(directory):
    stats_path = directory / "gpgpu_inst_stats.txt"
    counts = Counter()
    sources = {}
    for row in stats_path.read_text().splitlines()[1:]:
        location, values = row.split(" : ")
        filename, line = location.rsplit(" ", 1)
        source_path = (directory / filename).resolve()
        if not source_path.is_relative_to(directory.resolve()):
            raise ValueError(f"{stats_path}: source outside the replay directory")
        if source_path not in sources:
            sources[source_path] = source_path.read_text().splitlines()
        lines = sources[source_path]
        index = int(line) - 1
        if not 0 <= index < len(lines):
            raise ValueError(f"{source_path}: instruction line {line} out of range")
        instruction = " ".join(lines[index].split())
        counts[instruction] += int(values.split()[0])
    if not counts:
        raise ValueError(f"{stats_path}: no instruction records")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_replay", type=Path)
    parser.add_argument("comparison_replay", type=Path)
    args = parser.parse_args()
    artifact = instruction_counts(args.artifact_replay)
    comparison = instruction_counts(args.comparison_replay)
    writer = csv.writer(sys.stdout)
    writer.writerow(("instruction", "artifact_lane_executions", "comparison_lane_executions", "delta"))
    for instruction in sorted(artifact.keys() | comparison.keys()):
        old = artifact[instruction]
        new = comparison[instruction]
        if old != new:
            writer.writerow((instruction, old, new, new - old))


if __name__ == "__main__":
    main()
