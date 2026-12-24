"""Check digests against the CPU address oracle. Summarize measurement shifts."""
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory
from reduce import check, integrity, read


def verify(root):
    integrity(root)
    with TemporaryDirectory() as temp:
        exe = Path(temp) / "reference"
        source = Path(__file__).with_name("reference.c")
        subprocess.run(["cc", "-O3", "-std=c99", str(source), "-o", str(exe)], check=True)
        text = subprocess.check_output([str(exe)], input=(root/"design.txt").read_text(), text=True)
    expected = {r[0]: r[1:] for r in map(str.split, text.splitlines())}
    checks = 0
    for series in ("time", "repeat", "order"):
        for r in read(root/(series + ".csv")):
            for i, arm in enumerate(["i", "a"]):
                want = "0" if r["mode"] == ("A", "I")[i] else expected[r["case"]][i]
                check(r[arm+"_digest"] == want, (series, r["case"], r["mode"], arm, want))
                checks += int(r["mode"] != ("A", "I")[i])
    return checks


def dist(values):
    x = list(values)
    return dict(minimum=min(x), median=median(x), maximum=max(x),
                mean_absolute=mean(map(abs, x)), max_absolute=max(map(abs, x)))


def audit(root, summary):
    data = read(summary/"bench.csv")
    samples = read(summary/"samples.csv")
    both = ("joint", "plus", "minus")
    joint = [r for r in data if r["mode"] in both]
    result = {"verified_cpu_digests": verify(root), "modes": len(data),
              "concurrent_modes": len(joint)}
    for name, rows in (("all", data), ("concurrent", joint)):
        output = {}
        for group in ("repeat", "ncu"):
            for field in ("elapsed_ns", "overlap_ns"):
                if field == "overlap_ns" and name == "all":
                    continue
                output[group+"_"+field+"_shift_pct"] = dist(
                    100 * (float(r[group+"_"+field]) / float(r[field]) - 1)
                    for r in rows if float(r[field]) > 0)
        for metric in ("lr", "dr"):
            spreads = []
            for row in rows:
                values = [float(r[metric]) for r in samples if r["series"] == "order"
                          and (r["case"],r["mode"]) == (row["case"],row["mode"])]
                check(len(values) == 2 and mean(values) == float(row[metric]), (row, values))
                spreads.append(100 * (max(values)-min(values)) / mean(values))
            output[metric+"_counter_spread_pct"] = dist(spreads)
        result[name] = output
    for group in ("time", "repeat", "order"):
        values = [r for r in samples if r["mode"] in both and r["series"] == group]
        result[group] = dict(observations=len(values),
                             no_overlap=sum(int(r["overlap_ns"]) == 0 for r in values),
                             lag_error_ns=dist(int(r["actual_lag_ns"])-int(r["lag_ns"]) for r in values))
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
