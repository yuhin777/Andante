r"""Sweep fixed DSA speedups in LLMServingSim with private cached prefixes.

From this directory on Linux with Python 3.12 and the simulator's dependencies:

  python h200.py /tmp/h200.json
  python sweep.py /tmp/h200.json /tmp/sweep --sim /path/to/llmservingsim \
      --models v32 --lengths 131072 --batches 1 6 --factors 1.6 2

Use https://github.com/casys-kaist/llmservingsim with recursive submodules
at the revision below. Build the analytical congestion-unaware backend.
The checkout stays untouched. Use a fresh output directory.
The default runs TP2/DP4 with replicated or TP-sharded (stripe) histories.
Each TP peer processes the same local_b requests with its share of MLA heads.
For example, --batches 6 models six requests per active rank, 24 requests
per microbatch and 96 closed-loop clients. Each layer runs one batched
indexer followed by batched sparse MLA, subject to layer-specific reuse.
Use --modes low for the 16-client TP1/TP2 control with partially busy groups.
--plan writes just the capacity grid without a build.

Each case appends 1024 tokens, generates one token and closes the loop for
eight turns. The 1x run is automatic. Only scoring, Top-K and sparse MLA
(including layers reusing IDs) change. Shapes beyond the configuration limit
are synthetic stress tests. Use --within-config to exclude them.
"""

import argparse
import csv
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean

from h200 import BATCHES, CONTEXTS, MODELS, SUFFIX
from workload import EP, GIB, PP, TARGETS, TURNS, Case, nccl_ns, render

REVISION = "4c7f0ad9bf72dbcb216fcb901117447fe8faa44a"
ASTRA = "434a2a4f092394238fc3c561ada21224545f3dba"
CHAKRA = "5e6e9b28438bc1899105dbdd68eed4cf61bee6fd"
WORKER = Path(__file__).resolve().with_name("replay.py")


def prepare(sim, work, profile):
    astra = sim / "astra-sim"
    frontend = astra / "extern/graph_frontend"
    for path, commit in [
        (sim, REVISION),
        (astra, ASTRA),
        (frontend / "chakra", CHAKRA),
    ]:
        sha = subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
        if sha != commit:
            raise ValueError(f"Expected {path} at {commit}, found {sha}")

    sources = subprocess.check_output(
        [
            "git",
            "-C",
            sim,
            "archive",
            REVISION,
            "serving",
            "configs",
            "profiler/core",
            "profiler/models",
            "profiler/__init__.py",
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(sources)) as files:
        files.extractall(work, filter="data")
    for key, cfg in profile["config"].items():
        path = work / "configs/model" / (MODELS[key][0] + ".json")
        path.parent.mkdir(exist_ok=True, parents=True)
        # Only the scheduler envelope is extended. Keep the real limit in capacity.csv.
        path.write_text(json.dumps(dict(cfg, max_position_embeddings=max(CONTEXTS))))

    system = Path("inputs/system/system.json")
    target = work / "astra-sim"
    (target / system.parent).mkdir(parents=True)
    shutil.copyfile(astra / system, target / system)
    build = Path("build/astra_analytical/build")
    binary = astra / build / "bin/AstraSim_Analytical_Congestion_Unaware"
    if not binary.is_file():
        raise FileNotFoundError(f"Build ASTRA-Sim first. Missing {binary}")
    link = target / build / "AnalyticalAstra/bin/AnalyticalAstra"
    link.parent.mkdir(parents=True)
    link.symlink_to(binary)
    paths = [str(work), str(frontend), os.environ.get("PYTHONPATH", "")]
    return dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(filter(None, paths)),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )


def metrics(events, case):
    """Mean TTFT over turns 3-6 and completions between turns 2 and 6."""
    done = [[] for _ in range(TURNS)]
    latencies = []
    previous = 0
    if len(events) != case.clients * TURNS:
        raise ValueError("Missing simulator output")
    for rid, row in enumerate(sorted(events, key=lambda r: int(r["request id"]))):
        turn = rid % TURNS
        arrival, end, ttft = (int(row[k]) for k in ("arrival", "end_time", "TTFT"))
        if (
            int(row["request id"]) != rid
            or int(row["input"]) != case.length
            or int(row["output"]) != 1
            or end - arrival != ttft
            or ttft <= 0
            or arrival != (previous if turn else 0)
        ):
            raise ValueError(f"Unexpected closed-loop timing for request {rid}")
        previous = end
        done[turn].append(end)
        if 2 <= turn < 6:
            latencies.append(ttft)
    start, stop = max(done[1]), max(done[5])
    count = sum(start < t <= stop for turn in done for t in turn)
    if count != len(latencies):
        raise ValueError("Unequal steady-state completion counts")
    return mean(latencies) / 1e6, count * 1e9 / (stop - start)


class Runner:
    def __init__(self, work, env, profile, out):
        self.work, self.env, self.profile, self.out = work, env, profile, out
        self.probes = {}

    def run(self, case, name, rows, starts, transfers):
        dest = self.out / name
        dest.mkdir(parents=True)
        cfg = self.profile["config"][case.key]
        reserve, stride = case.memory(cfg)
        job = {
            "case": asdict(case),
            "reserve": reserve,
            "stride": stride,
            "rows": rows,
            "starts": starts,
            "transfers": transfers,
        }
        (dest / "job.json").write_text(json.dumps(job))
        log = dest / "replay.log"
        with log.open("w") as f:
            proc = subprocess.Popen(
                [sys.executable, WORKER, dest],
                cwd=self.work,
                env=self.env,
                start_new_session=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
            try:
                proc.wait(timeout=300)
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                raise
        if proc.returncode:
            raise RuntimeError(f"Replay failed. Check {log}")
        with (dest / "sim.csv").open() as f:
            events = list(csv.DictReader(f))
        return events, json.loads((dest / "batches.json").read_text())

    def probe(self, case, hidden, op, size):
        """Measure the ASTRA ring in isolation, once per collective shape."""
        key = case.tp, hidden, op, size
        if key not in self.probes:
            kind = "probe" if size else ""
            plan = (
                [("embedding", 10000, "")]
                + [("probe", 1000000, kind)] * PP
                + [("head", 10000, "")]
            )
            rows = render(plan, hidden, {"": ("NONE", 0), kind: (op, size)}, {}, 1)
            name = f"probes/tp{case.tp}-{hidden}-{op.split(':')[0]}-{size}"
            events, _ = self.run(
                case,
                name,
                rows,
                list(range(1, PP + 1)),
                {i: hidden for i in range(2, PP + 1)},
            )
            self.probes[key] = min(int(r["TTFT"]) for r in events)
        return self.probes[key]

    def calibration(self, case, operations):
        corrections = {}
        for kind, (op, size) in operations.items():
            if not kind:
                continue
            # Normalize probes to one fully populated DP step for each buffer
            # shape. History all-gathers depend only on the per-request payload.
            if kind.startswith("kv"):
                probe = Case("v32", 4096, 2, 4, "probe")
            else:
                key = "v32" if case.key in ("v32", "ax") else "glm"
                probe = Case(key, 4096, case.tp, case.local_b * case.dp, "probe")
            hidden = (
                2
                * SUFFIX
                * probe.local_b
                * self.profile["config"][probe.key]["hidden_size"]
            )
            baseline = self.probe(probe, hidden, "NONE", 0)
            delta = self.probe(probe, hidden, op, size) - baseline
            target = nccl_ns(self.profile, case, kind, size)
            if delta <= 0 or delta % PP or target < delta // PP:
                raise ValueError(
                    f"Incompatible collective calibration for {case.name}, {kind}"
                )
            # Keep the actual ring event. Charge only the remaining NCCL time.
            corrections[kind] = target - delta // PP
        return corrections

    def sweep(self, case, factors):
        hidden = (
            2 * SUFFIX * case.local_b * self.profile["config"][case.key]["hidden_size"]
        )
        plan, starts, transfers = case.plan(self.profile)
        operations = {kind: case.communication(hidden, kind) for _, _, kind in plan}
        corrections = self.calibration(case, operations)
        dsa_ns = sum(t for n, t, _ in plan if n in TARGETS)
        for speedup in factors:
            rows = render(plan, hidden, operations, corrections, speedup)
            events, batches = self.run(
                case, f"{case.name}-x{speedup}", rows, starts, transfers
            )
            ttft, rate = metrics(events, case)
            if speedup == 1:
                base_ttft, base_rate, pattern = ttft, rate, batches
                # The first completed microbatch enters at tick 1 without queueing.
                service = min(int(row["end_time"]) for row in events) - 1
            elif batches != pattern:
                raise ValueError("Microbatch membership changed across factors")
            yield {
                "factor": speedup,
                "native_dsa_pct": 100 * dsa_ns / service,
                "ttft_ms": ttft,
                "req_s": rate,
                "new_tokens_s": SUFFIX * rate,
                "ttft_reduction_pct": 100 * (1 - ttft / base_ttft),
                "throughput_gain_pct": 100 * (rate / base_rate - 1),
            }


def cases(args, profile):
    for key, length, mode in product(args.models, args.lengths, args.modes):
        config = profile["config"][key]
        inside = length <= config["max_position_embeddings"]
        if args.within_config and not inside:
            continue
        shapes = (
            product((1, 2), (1, 2, 4, 8, 16))
            if mode == "low"
            else [(2, b * (EP // 2)) for b in BATCHES]
        )
        for tp, m in shapes:
            case = Case(key, length, tp, m, mode)
            if case.local_b not in args.batches:
                continue
            reserve, stride = case.memory(config)
            total = reserve + stride * case.clients * length
            yield (
                case,
                dict(
                    **asdict(case),
                    model=MODELS[key][0],
                    dp=case.dp,
                    active_groups=min(case.dp, m),
                    local_b=case.local_b,
                    local_query_tokens=case.local_b * SUFFIX,
                    local_mla_heads=config["num_attention_heads"] // case.tp,
                    clients=case.clients,
                    within_config=inside,
                    rank_gib=total / GIB,
                    fit=total <= 0.90 * 141 * GIB,
                ),
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("profile", type=Path, help="H200 JSON built by h200.py")
    parser.add_argument(
        "output", type=Path, help="New directory outside the simulator checkout"
    )
    parser.add_argument(
        "--sim", type=Path, help=f"Built LLMServingSim checkout at {REVISION}"
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    parser.add_argument(
        "--lengths", nargs="+", type=int, choices=CONTEXTS, default=CONTEXTS
    )
    parser.add_argument(
        "--batches",
        nargs="+",
        type=int,
        choices=BATCHES,
        default=BATCHES,
        help="Requests per active TP rank, shared by the group",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["replica", "stripe", "low"],
        default=["replica", "stripe"],
    )
    parser.add_argument(
        "--factors",
        nargs="+",
        type=float,
        default=[1.6],
        help="Fixed DSA multipliers, 1x is included automatically",
    )
    parser.add_argument("--within-config", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if not args.plan and not args.sim:
        parser.error("Specify --sim or --plan")
    if any(not math.isfinite(s) or s < 1 for s in args.factors):
        parser.error("Speedups must be finite and at least 1")
    factors = sorted({1.0, *args.factors})
    profile = json.loads(args.profile.read_text())
    grid = dict(cases(args, profile))
    if not grid:
        parser.error("No cases match the requested filters")
    out = args.output.resolve()
    out.mkdir(parents=True)
    fields = list(next(iter(grid.values())))
    with (out / "capacity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(grid.values())
    feasible = [case for case, meta in grid.items() if meta["fit"]]
    print(
        f"{len(feasible)}/{len(grid)} cases fit, {len(factors)} factors per case",
        flush=True,
    )
    if args.plan or not feasible:
        return
    with (
        tempfile.TemporaryDirectory() as scratch,
        (out / "results.csv").open("w", newline="") as f,
    ):
        env = prepare(args.sim.resolve(), Path(scratch), profile)
        runner = Runner(Path(scratch), env, profile, out)
        writer = csv.DictWriter(
            f,
            fieldnames=fields
            + [
                "factor",
                "native_dsa_pct",
                "ttft_ms",
                "req_s",
                "new_tokens_s",
                "ttft_reduction_pct",
                "throughput_gain_pct",
            ],
        )
        writer.writeheader()
        for case in feasible:
            print(case.name, flush=True)
            for row in runner.sweep(case, factors):
                writer.writerow({**grid[case], **row})
                f.flush()


if __name__ == "__main__":
    main()
