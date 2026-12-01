"""Compare completed-CTA milestones in the two interrupted 84-SM replays."""
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path


def read_run(directory, model):
    raw = gzip.open(directory / f"{model}-partial-713.log.gz", "rb").read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in (directory / "partial-identity.txt").read_text():
        raise ValueError(f"{model}: raw log hash mismatch")
    text = raw.decode()
    if text.count("Launching real DSv4 kernel: grid=2048 block=384 shared=97936") != 1:
        raise ValueError(f"{model}: unexpected kernel launch")
    if "PASS full-grid attention output" in text:
        raise ValueError(f"{model}: expected an interrupted replay")
    rows = [tuple(map(int, row)) for row in re.findall(
        r"^Progress: cycle=(\d+) CTA total=2048 launched \+\d+=(\d+)/2048 completed \+\d+=(\d+)/2048", text, re.M)]
    for earlier, later in zip(rows, rows[1:]):
        if later[0] - earlier[0] != 10000 or later[1] < earlier[1] or later[2] < earlier[2]:
            raise ValueError(f"{model}: inconsistent progress samples")
    tma_reads = re.findall(r"^Progress TMA tx: .* completed \+\d+=\d+ \(R \+\d+=(\d+), W \+0=0\)$", text, re.M)
    if len(tma_reads) != len(rows):
        raise ValueError(f"{model}: expected one TMA read counter per progress sample")
    clock, = re.findall(r"^-gpgpu_clock_domains\s+(\d+):\d+:\d+:\d+\s", text, re.M)
    if int(clock) != 2857:
        raise ValueError(f"{model}: unexpected core MHz")
    return rows, {"last_sample_cycle": rows[-1][0], "issued_ctas": rows[-1][1],
                  "completed_ctas": rows[-1][2], "completed_tma_reads": int(tma_reads[-1]),
                  "elapsed_lower_bound_us": rows[-1][0] / int(clock)}


def main(directory):
    runs, summary = {}, {}
    for model in ("frozen", "corrected"):
        runs[model], summary[model] = read_run(directory, model)
    common = min(rows[-1][2] for rows in runs.values())
    result = {"terminal_samples": summary, "milestones": []}
    for target in (84, 840, common):
        bracket = {}
        for model, rows in runs.items():
            i = next(i for i, (_, _, completed) in enumerate(rows) if completed >= target)
            bracket[model] = [rows[i - 1][0], rows[i][0]]
        old, new = bracket["frozen"], bracket["corrected"]
        result["milestones"].append({"completed_ctas": target, "cycle_intervals_open_closed": bracket,
            "reduction_pct_bounds": [100 * (1 - new[1] / old[0]), 100 * (1 - new[0] / old[1])]})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
