"""Additional attribution at every async offset after the predictor freeze."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from traffic import check, coefficients, historical, read, select, template, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from projection import cs, close, tiles

CASES = ("base", "fixed_half", "k_cold", "main_cold", "cold")


def run(engine, maps, inputs, calibration, anchors, nominal, out, workers):
    old, _, _, counters, _ = cs.inputs(inputs)
    historical(maps, inputs / "counters.csv")
    fit = coefficients(calibration)
    costs = {select(r): r for r in read(anchors)}
    reference = [r for r in read(nominal) if r["arm"] == "async"]
    check(len(reference) == 105, "All async cases required")
    out.mkdir(parents=True, exist_ok=True)

    def replay(r):
        key = select(r)
        name, length, offset = key
        b = int(r["batch"])
        one = old[(*key, 1)]
        board, delivery, _, _, _ = cs.service(one, counters[key], cs.Scenario("nominal"), True)
        p = cs.CONTINUOUS_PROFILES[name]
        aux = fit[name]
        main = int(costs[key]["kv_rounded"]) + int(costs[key]["id_bytes"]) + sum(aux[:2])
        records, grid = tiles(p, length, board, main)
        trace = out / f"{name}-{length}-{offset}-{b}.csv"
        opt = tuple(map(str, (template(maps, key), *aux, trace)))
        data = cs.simulate(engine, board, p, records, float(one["main_floor_us"]),
                           batch=b, overlap=True, warm=0, epochs=1, delivery=delivery,
                           grid=grid, batch_barrier=True, engine_args=opt)
        dispatch = float(r["dispatch_us"])
        results = {k + "_us": data[k + "_cycles"]/board.mhz + dispatch for k in CASES}
        close(results["base_us"], float(r["v11_us"]), key)
        close(data["full"], float(r["full"]), key)
        check(data["both"] > 0 and data["both"] <= data["full"]+1.e-4, "CTA overlap")
        return dict(profile=name, length=length, offset=offset, batch=b, native_us=r["native_us"],
                    best_native_us=r["best_native_us"], v10_us=r["v10_us"], **results,
                    full_scan_us=data["full"]/board.mhz, full_both_us=data["both"]/board.mhz)

    with ThreadPoolExecutor(workers) as pool:
        write(out / "exposure.csv", pool.map(replay, reference))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "maps", "inputs", "calibration", "anchors", "nominal", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    run(**vars(p.parse_args()))
