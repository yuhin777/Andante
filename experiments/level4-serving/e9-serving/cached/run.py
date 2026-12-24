"""Replay cached prefill from measured RTX 5090 components and frozen traffic inputs."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import geometric_mean, mean, median

from measurements import OFFSETS, SEEDS, ax_batches, close, lite_batches, load, require
from schedule import Scheduler
from sm120.model.replay import write_csv


def links(batch, width, stages):
    """BF16 activation handoffs in ms for a single finite batch, without overlap."""
    return (stages - 1) * (0.0066 + 1000 * batch * 1024 * width * 2 / (25 * 2**30))


def stress(native, projected, window):
    """A window underestimated by 15% of its true duration costs window / 0.85."""
    require(0 <= window <= projected and projected > 0, "Invalid sensitivity window")
    return native / (projected + window * 15 / 85)


def compose(batch, rows):
    """Add endpoints once, sparse batch service once per layer and all stage links."""
    first = batch.probes[0]
    lite = first.model == "lite"
    scale = (1 if lite else 61) / 1000
    serial, overlap = zip(*rows, strict=True)
    require(len(overlap) == (27 if lite else 1), "Missing sparse layers")

    def total(name, times=overlap):
        return sum(row[name] for row in times) * scale

    layout, dispatch = total("layout"), total("dispatch")
    extra = layout + dispatch
    sparse = extra + total("v11")
    handoffs = links(first.b, 2048 if lite else 7168, batch.pp)
    native_sparse = batch.native[batch.policy] / 1000
    for seed, components in batch.common.items():
        prep, finish, ffn, endpoint = [x / 1000 for x in components]
        common = prep + finish + ffn + endpoint
        base = common + handoffs
        native = base + native_sparse
        predicted = base + sparse
        blocking = base + extra + total("v11", serial)
        old = base + extra + total("v7")
        old_serial = base + extra + total("v7", serial)
        fixed = base + extra + total("fixed")
        close(
            predicted,
            base + extra + total("first") + total("gaps") + total("service"),
            "sparse timeline",
        )
        yield dict(
            model=first.model,
            n=first.n,
            b=first.b,
            pp=batch.pp,
            seed=seed,
            offset=first.offset,
            native_policy=batch.policy,
            prepare_ms=prep,
            finish_ms=finish,
            ffn_ms=ffn,
            endpoint_ms=endpoint,
            common_ms=common,
            links_ms=handoffs,
            pack_ms=layout,
            dispatch_ms=dispatch,
            native_sparse_ms=native_sparse,
            andante_sparse_ms=sparse,
            native_ms=native,
            serial_ms=blocking,
            async_ms=predicted,
            v7_ms=old,
            v7_serial_ms=old_serial,
            serial_x=native / blocking,
            speedup=native / predicted,
            v7_x=native / old,
            v7_serial_x=native / old_serial,
            serial_over_async=blocking / predicted,
            frontend_ms=old - fixed,
            memory_ms=fixed - predicted,
            total_change_ms=old - predicted,
            serial_saving_ms=old_serial - blocking,
            overlap_change_ms=blocking - predicted - (old_serial - old),
            mixed_ms=total("mixed"),
            mixed15_x=stress(native, predicted, total("mixed")),
            sparse15_x=stress(native, predicted, sparse),
            whole15_x=stress(native, predicted, predicted),
            benefit_if_model_overestimates_x=native / (predicted - sparse * 15 / 115),
            initial_x=native / (base + extra + total("initial")),
            repeat0_x=native / (base + extra + total("repeat0")),
            displaced_x=native / (base + extra + total("displaced")) if lite else None,
        )


def validate(batch, pair):
    """The measured winner is selected independently from the 27-layer prediction."""
    graph = batch.graph
    winner = min(graph, key=graph.get)
    full = graph[winner] / 1000
    replay = pair["native_ms"]
    projected = pair["async_ms"]
    return dict(
        n=pair["n"],
        b=pair["b"],
        replay_policy=batch.policy,
        gpu_policy=winner,
        full_ms=full,
        replay_ms=replay,
        error_pct=100 * (replay / full - 1),
        same_policy_error_pct=100 * (replay * 1000 / graph[batch.policy] - 1),
        graph_numerator_x=full / projected,
        graph_numerator_sparse15_x=stress(full, projected, pair["andante_sparse_ms"]),
    )


def aggregate(rows):
    """Take the median of paired ratios across the crossed seeds and offsets."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["model"], r["n"], r["b"], r["pp"]].append(r)
    for (model, n, b, pp), group in grouped.items():
        keys = {(r["seed"], r["offset"]) for r in group}
        expected = {(1204, 1204)} if model == "lite" else set(product(SEEDS, OFFSETS))
        require(len(group) == len(keys) and keys == expected, "Incomplete experiment pairs")
        values = {
            k: median(r[k] for r in group) if group[0][k] is not None else None
            for k in group[0]
            if k not in {"model", "n", "b", "pp", "offset", "seed", "native_policy"}
        }
        yield dict(model=model, n=n, b=b, pp=pp, **values)


def replay(args):
    scheduler = Scheduler(args.archive, args.fit)
    device = load(args.ax / "axnative/out/device.json")["uuid"]
    batches = [*lite_batches(args.lite, device), *ax_batches(args.ax)]
    args.out.mkdir(parents=True)
    layers, pairs, validation, policies = [], [], [], []
    with ThreadPoolExecutor(args.workers) as pool:
        for batch in batches:
            observed = list(pool.map(scheduler, batch.probes))
            layers.extend(row for schedules in observed for row in schedules)
            current = list(compose(batch, observed))
            pairs.extend(current)
            p = batch.probes[0]
            for name, value in batch.native.items():
                policies.append(
                    dict(
                        model=p.model,
                        n=p.n,
                        b=p.b,
                        offset=p.offset,
                        policy=name,
                        sparse_ms=value / 1000,
                        selected=name == batch.policy,
                    )
                )
            if batch.graph:
                validation.append(validate(batch, current[0]))
            print(p.model, p.n, p.b, p.offset, flush=True)
    matrix = list(aggregate(pairs))
    require(len(matrix) == 20 and len(validation) == 9, "Incomplete projected or measured coverage")
    for name, rows in (
        ("matrix", matrix),
        ("pairs", pairs),
        ("validation", validation),
        ("policies", policies),
        ("schedules-us", layers),
    ):
        write_csv(args.out / f"{name}.csv", rows)
    print(f"Native full-graph MAPE {mean(abs(r['error_pct']) for r in validation):.3f}%")
    for model in ("lite", "ax"):
        group = [r for r in matrix if r["model"] == model]
        print(
            model,
            {
                field: geometric_mean(r[field] for r in group)
                for field in ("v7_x", "serial_x", "speedup", "mixed15_x", "sparse15_x", "whole15_x")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="local level2-sm120 root")
    parser.add_argument("--fit", type=Path, required=True, help="frozen Lite counter fit CSV")
    parser.add_argument("--lite", type=Path, required=True, help="parent of lite/ and extra/")
    parser.add_argument("--ax", type=Path, required=True, help="parent of axcommon/ and axnative/")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected a positive worker count")
    replay(args)
