"""New seed only. Predictions use the map and the frozen historical fit."""
import argparse
from pathlib import Path
from traffic import FIELDS, coefficients, check, digest, predict, read, score, template, write


def run(engine, coefficients_csv, root, out):
    fit = coefficients(coefficients_csv)
    check(len(fit) == 7, "Need all profiles")
    out.mkdir(parents=True, exist_ok=True)
    keys = [(p, 524288, 500000) for p in sorted(fit)]
    predicted = [predict(engine, root / "maps", key, fit[key[0]]) for key in keys]
    write(out / "predictions.csv", predicted)
    # Score the profiler range only after writing the predictions to disk.
    rows = read(root / "bench.csv")
    observed = {r["profile"]: r for r in rows}
    check(len(rows) == 7 and set(observed) == set(fit), "Incomplete holdout")
    results = []
    for k, p in zip(keys, predicted):
        r = observed[k[0]]
        check((int(r["length"]), int(r["offset"])) == k[1:] and
              digest(template(root / "maps", k)) == r["map_sha256"], "Unmatched map")
        obs = {}
        for f, short in zip(FIELDS, ("lr", "lw", "dr", "dw")):
            a, b = (float(r["rep" + i + "_" + short]) for i in "12")
            obs[f] = float(r[short])
            check(abs((a + b)/2 - obs[f]) < 1, "Range mean changed")
            p["repeat_span_pct_" + f] = 100 * abs(a-b) / obs[f]
        results.append(score(p, obs))
    write(out / "holdout.csv", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "coefficients_csv", "root", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    run(**vars(cli.parse_args()))
