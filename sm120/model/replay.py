"""Offline replay of the frozen 170-SM, 170-Indexer, prepared B=8 study."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import geometric_mean, median

from .frontend.prefill import CONTINUOUS_PROFILES
from .heap import tiles, trace_tiles
from .prefill import Board, Delivery, simulate

ENGINE = Path(__file__).resolve().parent / "v11/build/main"
MODELS = ("v10", "v11-base", "v11-ports")
MHZ = 2730
BATCH = 8
AUX = ("read", "write", "writeback", "cold_read")
Key = tuple[str, int, int]


def checked(path: Path, expected: str) -> Path:
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def read(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row: dict) -> Key:
    return row["profile"], int(row["length"]), int(row["offset"])


def label(case: Key) -> str:
    return "-".join(map(str, case))


class Study:
    """Read only the nominal input fields. No concurrent observations enter service."""

    def __init__(self, archive: Path, *, traces: bool = True):
        self.root = archive.resolve() / "e07-design-space/results"
        batches = checked(self.root / "20261221-model-audit/study/batches.csv",
                          "4478140cba3afce3ae543e1fea3d53bd4af35bc7b38921bc7c5efc08827d55ea")
        native = checked(self.root / "20261221-serial-sweep/tables/by-offset.csv",
                         "1371f0575f1ebb65cbbac621b5716f02c9e07adcc9cad8c912f679908ce8a976")
        self.inputs = {(key(r), int(r["batch"])): r for r in read(batches)
                       if r["scenario"] == "nominal"}
        self.native = {key(r): float(r["native_us"]) for r in read(native)
                       if r["scenario"] == "nominal" and int(r["batch"]) == BATCH}
        if len(self.native) != 84:
            raise ValueError("Expected seven workloads, four lengths and three offsets")
        if traces:
            study = self.root / "20261224-v11"
            calibration = checked(study / "frozen/calibration.csv",
                                  "725a2c0032f19b89cf60651d74bf66d823e231391969641fc14809ab0c6289ce")
            self.aux = {r["profile"]: tuple(r[k] for k in AUX) for r in read(calibration)}
            self.maps = study / "maps"
            manifest = checked(self.maps / "SHA256SUMS",
                               "ab2112f92eea638cc2d004b0504d3ed224d54987d0f31bcfc3a442efe7fe254e")
            self.hashes = {name: sha for sha, name in
                           (line.split() for line in manifest.read_text().splitlines())}

    def trace_args(self, case: Key) -> tuple[str, ...]:
        filename = label(case) + ".bin"
        path = checked(self.maps / filename, self.hashes[filename])
        return str(path), *self.aux[case[0]]

    def run(self, case: Key, model: str = "v10", *, overlap: bool = True,
            engine: Path = ENGINE) -> dict:
        if model not in MODELS:
            raise ValueError(model)
        name, length, _ = case
        profile = CONTINUOUS_PROFILES[name]
        one = self.inputs[case, 1]
        board = Board(170, MHZ, 118, 1071, 136, 325, int(one["visibility_cycles_per_tile"]),
                      float(one["l2_gbps"]), float(one["dram_gbps"]))
        flags = ("--model", model)
        if model == "v10":
            main = float(one["proxy_l2_bytes"])
            records, grid = tiles(profile, length, board, main)
            scan = float(one["key_external_share"])
            gather = float(one["proxy_dram_bytes"]) / main
        else:
            records, grid = trace_tiles(profile, length, board)
            flags += self.trace_args(case)
            scan = gather = 0  # V11 takes both fractions from replay.
        return simulate(engine, board, profile, records, float(one["main_floor_us"]),
                        batch=BATCH, overlap=overlap, warm=0, epochs=1, grid=grid,
                        delivery=Delivery(scan, gather, int(one["join_cycles"])),
                        engine_args=flags, batch_barrier=True)

    def summary(self, case: Key, result: dict) -> dict:
        dispatch = float(self.inputs[case, BATCH]["dispatch_us"])
        latency = result["cycles"] / MHZ + dispatch
        times = result["timeline"]
        if len(times) != BATCH:
            raise ValueError("Incomplete request trace")
        row = dict(native_us=self.native[case], dispatch_us=dispatch, predicted_us=latency,
                   speedup=self.native[case] / latency,
                   index_us=sum(r["visible"] - r["scan"] for r in times) / (BATCH * MHZ),
                   attention_us=sum(r["complete"] - r["consume"] for r in times) / (BATCH * MHZ))
        for client in ("scan", "main"):
            for kind in ("alone", "joint"):
                field = f"{client}_{kind}"
                row[field + "_us"] = result[field] / MHZ
        for link in ("l2", "dram"):
            row[link] = sum(result[p] for p in ("scan_" + link, "main_" + link, "stores"))
        return row


def aggregate(rows: list[dict]) -> float:
    shapes = {}
    for row in rows:
        shapes.setdefault((row["profile"], row["length"]), []).append(row["speedup"])
    return geometric_mean(median(values) for values in shapes.values())


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="local level2-sm120 root")
    parser.add_argument("--model", choices=MODELS, default="v10")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--schedule", choices=("async", "serial"), default="async")
    parser.add_argument("--profile", choices=sorted(CONTINUOUS_PROFILES))
    parser.add_argument("--length", type=int)
    parser.add_argument("--offset", type=int)
    args = parser.parse_args()
    study = Study(args.archive, traces=args.model != "v10")
    select = (args.profile, args.length, args.offset)
    cases = [k for k in sorted(study.native) if all(v is None or k[i] == v
                                                  for i, v in enumerate(select))]
    if not cases or args.workers <= 0:
        parser.error("Select at least one archived case and a positive worker count")
    args.out.mkdir(parents=True)

    def do(case):
        result = study.run(case, args.model, overlap=args.schedule == "async")
        (args.out / (label(case) + ".json")).write_text(json.dumps(result, allow_nan=False) + "\n")
        return dict(profile=case[0], length=case[1], offset=case[2], model=args.model,
                    schedule=args.schedule, **study.summary(case, result))

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(do, cases))
    write_csv(args.out / "cases.csv", rows)
    print(f"{args.model} {args.schedule}, {len(rows)} offsets: {aggregate(rows):.10f}x")


if __name__ == "__main__":
    main()
