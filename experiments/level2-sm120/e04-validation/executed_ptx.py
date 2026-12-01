"""Join FlashGPU-Sim's executed line statistics to the exact PTX used by its SASS guide."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import re
import sys


def instructions(run):
    modules = {}
    totals = Counter()
    sites = Counter()
    with (run / "gpgpu_inst_stats.txt").open() as stats:
        if not next(stats).startswith("kernel line : count "):
            raise ValueError("Unknown FlashGPU-Sim line statistics format")
        for record in stats:
            filename, line, separator, count, *_ = record.split()
            if separator != ":":
                raise ValueError(f"Malformed statistics record: {record}")
            if int(count) == 0:
                continue
            if filename not in modules:
                contents = (run / filename).read_bytes()
                modules[filename] = hashlib.sha256(contents).hexdigest(), contents.decode().splitlines()
            digest, lines = modules[filename]
            if not 1 <= int(line) <= len(lines):
                raise ValueError(f"Missing PTX source line {filename}:{line}")
            source = lines[int(line) - 1].strip()
            match = re.match(r"^(?:\{\s*)?(?:@!?%?[\w$]+\s+)?([a-z][\w.:]*)\b", source)
            if not match:
                raise ValueError(f"Unrecognized PTX at {filename}:{line}: {source}")
            key = digest, match.group(1)
            totals[key] += int(count)
            sites[key] += 1
    if not totals:
        raise ValueError("The run contains no executed PTX lines")
    for key in sorted(totals):
        yield *key, sites[key], totals[key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Simulator run directory containing stats and guide.input.ptx files")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("ptx_sha256", "opcode", "source_records", "simulator_line_count"))
    writer.writerows(instructions(parser.parse_args().run))
