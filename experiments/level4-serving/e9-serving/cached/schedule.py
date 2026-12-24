"""Replay a finite sparse batch at the same GPU service time in all three models."""

import hashlib
import struct
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from measurements import AX, BATCHES, OFFSETS, ROOT, close, require
from sm120.model.frontend.dma import cim_frame_ends
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, GroupTrace
from sm120.model.heap import trace_tiles
from sm120.model.prefill import Board, Delivery, Grid, simulate, tiles
from sm120.model.replay import ENGINE, MHZ, Study, checked, read


GRID = ROOT / "sm120/model/runtime/build/sm120-engine"
TILE_SHA = "0811e068eef00a9f4cf210d39ae74534202749def6172b4b178090b2d9bc9ffa"
FIT_SHA = "2799ee2cf5ee8ea74e95a7f98611b792d3aa156c5ff8916c9a1836987ade41c6"


def decode(delta, n):
    require(
        delta.dtype.str in ("<u2", "<u4") and delta.shape == (1024, 2048),
        "Expected a 1,024 by 2,048 delta-coded shortlist",
    )
    require(
        (delta[:, 1:] > 0).all()
        and (delta.sum(axis=1, dtype=np.uint64) < np.arange(n - 1023, n + 1)).all(),
        "Unordered, duplicate or noncausal IDs",
    )
    return delta.cumsum(axis=1, dtype="<i4")


def write_maps(probe, folder):
    """Encode each request's original chronological IDs as AM11 KV offsets."""
    lite = probe.model == "lite"
    width, heads = (1152, 16) if lite else (656, 64)
    n = probe.n
    combined = hashlib.sha256()
    paths = []
    for i, request in enumerate(probe.requests):
        stem = f"{probe.b}-{probe.layer}" if lite else str(probe.offset)
        source = probe.directory / f"ids-{n}-{stem}-{i}.npz"
        with np.load(source, allow_pickle=False) as f:
            ids = decode(f["delta"], n)
        require(
            hashlib.sha256(ids).hexdigest() == request["ids_sha256"], f"Mismatched shortlist {source}"
        )
        combined.update(ids)
        path = folder / f"{i}.bin"
        with path.open("xb") as out:
            out.write(struct.pack("<8I", 0x31314D41, 1024, 2048, width, 1, heads, n, probe.offset))
            (ids.astype("<u4") * width).tofile(out)
        paths.append(str(path))
    require(len(paths) == probe.b, "Expected one KV map per request")
    if lite:
        require(combined.hexdigest() == probe.trace["ids_sha256"], "Broken batch order")
    return paths


def intervals(result, batch, overlap):
    """Include first visibility, inter-grid stalls and drain up to the last reader."""
    times = sorted(result["timeline"], key=lambda t: t["consume"])
    require(
        len(times) == result["joins"] == batch
        and result["completed_rows"] == 1024 * batch
        and result["admissions"] == batch * 128
        and not result["reused"],
        "Incomplete sparse batch",
    )
    require(
        all(t["scan"] <= t["visible"] <= t["joined"] <= t["consume"] <= t["complete"] for t in times),
        "Consumer raced the selector",
    )
    gaps = [b["consume"] - a["complete"] for a, b in pairwise(times)]
    require(min(gaps, default=0) >= -1e-6, "Overlapping consumer grids")
    busy = sum(t["complete"] - t["consume"] for t in times)
    first = times[0]["consume"]
    close(first + sum(gaps) + busy, result["cycles"], "finite batch completion")
    close(result["wall_cycles"][-1], result["cycles"], "port feedback")
    mixed = result["mixed_cycles"]
    require(0 <= mixed <= result["cycles"], "Invalid concurrent duration")
    if not overlap or batch == 1:
        close(mixed, 0, "sequential schedule")
    return dict(
        first=first / MHZ,
        gaps=sum(gaps) / MHZ,
        service=busy / MHZ,
        mixed=mixed / MHZ,
        initial=result["wall_cycles"][0] / MHZ,
    )


@lru_cache(maxsize=8)
def frontend(model, n, board):
    # The continuous H32 profile supplies the padded selector only. The consumer
    # follows the measured Lite timing and H16 AM11 map.
    profile = CONTINUOUS_PROFILES["mistral" if model == "lite" else "ax"]
    heap, grid = trace_tiles(profile, n, board, logical_heads=8 if model == "lite" else None)
    ends = cim_frame_ends(profile, n // 16, board.dram_cycles, board.credits) if model == "lite" else ()
    return profile, heap, grid, ends


class Scheduler:
    def __init__(self, archive, fit):
        study = Study(archive)
        anchor = ("ax", AX[0], OFFSETS[0])
        one = study.inputs[anchor, 1]
        self.board = Board(
            170,
            MHZ,
            118,
            1071,
            136,
            325,
            int(one["visibility_cycles_per_tile"]),
            float(one["l2_gbps"]),
            float(one["dram_gbps"]),
        )
        self.join = int(one["join_cycles"])
        self.dispatch = {b: float(study.inputs[anchor, b]["dispatch_us"]) for b in BATCHES}
        self.key_share = float(one["key_external_share"])
        self.ax = {}
        source = study.root / "20261221-model-audit/study/tiles.csv"
        archived = read(checked(source, TILE_SHA))
        for n in AX:
            for offset in OFFSETS:
                case = ("ax", n, offset)
                selected = [
                    r
                    for r in archived
                    if r["workload"] == "ax" and int(r["context"]) == n and int(r["offset"]) == offset
                ]
                require([int(r["tile"]) for r in selected] == list(range(128)), "Incomplete AX selector")
                old = [(int(r["body"]), int(r["retirement"]), int(r["read_bytes"])) for r in selected]
                self.ax[n, offset] = old, study.inputs[case, 1], study.hashes[f"ax-{n}-{offset}.bin"]
                for b in BATCHES:
                    row = study.inputs[case, b]
                    close(row["join_cycles"], b * self.join, "request join")
                    close(row["dispatch_us"], self.dispatch[b], "batch dispatch")
        (primary,) = [
            r
            for r in read(checked(fit, FIT_SHA))
            if r["kind"] == "trained" and r["variant"] == "primary"
        ]
        self.aux = dict(
            lite=tuple(primary[k] for k in ("read", "write", "wb", "cold")), ax=study.aux["ax"]
        )

    def legacy(self, p, profile, ends):
        """V7 and the fixed-traffic heap control share the same byte offers."""
        board = self.board
        l2 = board.l2_gbps * 1000 * p.main
        dram = board.dram_gbps * 1000 * p.main
        if p.model == "lite":
            traces = [GroupTrace(q, tuple(m), tuple(t)) for q, m, t in p.trace["traces"]]
            raw, _ = tiles(profile, p.n, [8 * 2048] * 128, board, ends, traces=traces)
            old = [(body, pub, ingress - 8 * 2048 * 4) for body, pub, ingress, _ in raw]
            l2, dram = l2 / 2, dram / 2
            share = self.key_share
        else:
            old, one, _ = self.ax[p.n, p.offset]
            l2 = min(l2, float(one["proxy_l2_bytes"]))
            dram = min(dram, float(one["proxy_dram_bytes"]))
            share = float(one["key_external_share"])
        return old, l2, dram, share

    def __call__(self, p):
        board = self.board
        profile, heap, grid, ends = frontend(p.model, p.n, board)
        old, l2, dram, share = self.legacy(p, profile, ends)
        reads = sum(t[2] for t in old)
        close(reads, sum(t[2] for t in heap), "selector read volume")
        query = grid.query_bytes * 128
        delivery = Delivery((query + (reads - query) * share) / reads, dram / l2, self.join)
        rows = []
        with TemporaryDirectory() as work:
            paths = write_maps(p, Path(work))
            if p.model == "ax":
                checked(Path(paths[0]), self.ax[p.n, p.offset][2])
            args = (paths[0], *self.aux[p.model], *paths[1:])

            def execute(exe, records, geometry, link, overlap, extra=(), main=p.main):
                return simulate(
                    exe,
                    board,
                    profile,
                    records,
                    main,
                    batch=p.b,
                    overlap=overlap,
                    warm=0,
                    epochs=1,
                    batch_barrier=True,
                    grid=geometry,
                    delivery=link,
                    engine_args=extra,
                )

            def fixed(records, geometry, traffic, overlap):
                offered = [(*t[:3], l2 / 128) for t in records]
                return execute(GRID, offered, geometry, traffic, overlap)["cycles"] / MHZ

            ports_link = Delivery(0, 0, self.join)
            for overlap in (False, True):
                v7 = fixed(old, Grid(grid.id_bytes, board.dram_cycles), delivery, overlap)
                control = fixed(heap, grid, Delivery(share, dram / l2, self.join), overlap)
                ports = execute(ENGINE, heap, grid, ports_link, overlap, args)
                rows.append(
                    dict(
                        model=p.model,
                        n=p.n,
                        b=p.b,
                        layer=p.layer,
                        offset=p.offset,
                        schedule="async" if overlap else "serial",
                        layout=p.layout,
                        dispatch=self.dispatch[p.b],
                        main=p.main,
                        v7=v7,
                        fixed=control,
                        v11=ports["cycles"] / MHZ,
                        repeat0=None,
                        displaced=None,
                        **intervals(ports, p.b, overlap),
                    )
                )
            # Diagnostic variants keep Native and the nominal service inputs intact.
            repeated = execute(ENGINE, heap, grid, ports_link, True, args[:5]) if p.b > 1 else ports
            rows[1]["repeat0"] = repeated["cycles"] / MHZ
            if p.model == "lite":
                displaced = execute(ENGINE, heap, grid, ports_link, True, args, p.trace["displaced_us"])
                rows[1]["displaced"] = displaced["cycles"] / MHZ
        if p.b == 1:
            for key in ("v7", "fixed", "v11"):
                close(rows[0][key], rows[1][key], "single request")
        return rows
