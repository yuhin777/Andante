"""Score the twenty registered same-prefix scans. No duration fitting."""
import sys
from pathlib import Path
from traffic import check, read, write


def key(r):
    return tuple(int(r[k]) for k in ("keys", "p", "lag_quarters", "lag_cycles"))


def score(predictions, measured, out):
    observed = {key(r): r for r in read(measured)}
    rows = read(predictions)
    check(len(observed) == 20 and len(rows) == 80, "All modes required")
    for r in rows:
        obs = observed[key(r)]
        for k in ("lr", "dr"):
            r["measured_" + k] = float(obs[k])
            r["err_" + k] = 100 * (float(r[k]) / float(obs[k]) - 1)
        r["measured_fraction"] = float(obs["dr"]) / float(obs["lr"])
        r["fraction"] = float(r["dr"]) / float(r["lr"])
        r["fraction_error_pp"] = 100 * (r["fraction"] - r["measured_fraction"])
        r["half_err_dr"] = 100 * (float(r["lr"]) * .5 / float(obs["dr"]) - 1)
    write(out, rows)


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
