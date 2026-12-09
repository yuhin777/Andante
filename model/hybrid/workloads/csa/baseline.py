"""Hybrid timing model for the pinned RTX 5090 CSA prefill graph."""

from dataclasses import dataclass
from math import ceil

from ...core import Hardware
from ...service import Schedule, linear, waves
from .dispatch import dispatch

FLASHINFER = "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"
DEVICE = Hardware.load("rtx5090")
MHz = DEVICE.mhz
SMS = DEVICE.spec["sms"]
CONTEXTS = (128, 256, 512)
TRAIN_K = (32, 64, *CONTEXTS)


@dataclass(frozen=True)
class Launch:
    phase: str
    name: str
    kernel: str
    ctas: int
    threads: int
    units: int


def preparation(n):
    """The two fixed cuBLAS tilings and the Triton grids in Prepared.run/Batch.prepare."""
    def grid(name, ctas, threads=128, kernel="Kernel2", units=n):
        return Launch("prepare", name, kernel, ctas, threads, units)

    # The large index transform is split at 16K queries. cuBLAS emits a
    # residual kernel for its last columns at either row count.
    train = n == 65536
    return [
        grid("q_a", n // 8),
        grid("norm", n, kernel="vectorized_layer_norm_kernel"),
        grid("q_b", n, 256),
        grid("q_rope", 64 * n, kernel="_normalize_rotate"),
        grid("kv", n // 16),
        grid("kv_rope", n, kernel="_normalize_rotate"),
        grid("index_q", n // 4, 256),
        grid("index_rope", 64 * n, kernel="_normalize_rotate"),
        *[grid("q_hadamard", 4096, 256, units=16384) for _ in range(n // 16384)],
        grid("q_residual", 64 if train else 8, 32 if train else 128, units=1),
        grid("weights", n // 128),
        grid("scale", n // 16, kernel="vectorized_elementwise_kernel"),
        grid("cast", n // 8, kernel="unrolled_elementwise_kernel"),
        grid("kv_compress", n // 8),
        grid("kv_pool", 4 * n, kernel="_pool"),
        grid("kv_compressed_rope", n // 4, kernel="_normalize_rotate"),
        grid("key_compress", n // 16),
        grid("key_pool", n, kernel="_pool"),
        grid("key_rope", n // 4, kernel="_normalize_rotate"),
        grid("key_hadamard", 2048 if train else 256),
        grid("pack_q", 64 * n, kernel="pack_index"),
        grid("pack_k", n // 4, kernel="pack_index"),
        grid("append_local", n, kernel="append_cache"),
        grid("append_compressed", n // 4, kernel="append_cache"),
    ]


def plan(rows, length):
    if rows not in (1024, 2048) or length not in [k * 1024 for k in TRAIN_K]:
        raise ValueError("Unsupported B32 launch geometry")
    n = 32 * rows
    work = dispatch(32, rows, length)
    return work, preparation(n) + post_prepare(work, n)


def post_prepare(work, n):
    """Build the sparse launch sequence for B32 full, non-fused long chunks or resident rows."""
    if (n != sum(c["rows"] for c in work["chunks"]) or work["fallback_rows"]
            or work["route"] == "long" and any(c["rows"] != 4096 for c in work["chunks"])):
        raise ValueError("Unsupported index service geometry")
    chunks = {chunk["first_row"]: chunk for chunk in work["chunks"]}
    schedule = []
    for grid in work["launches"]:
        name = grid["stage"]
        kernel, threads = {
            "rows": ("rows_kernel", 256), "tau": ("tau_kernel", 1024),
            "finalize": ("finalize_kernel", 1024),
        }.get(name, ("score_kernel", 384))
        if name == "rows":
            units = grid["ctas"]
        elif name == "resident":
            lanes = work["resident_tile_lanes"][grid["class_index"]]
            name = f"resident_{grid['slots']}" if lanes else "empty_resident"
            units = lanes or 1
        else:
            chunk = chunks[grid["first_row"]]
            units = {"sample": chunk["sample_tile_lanes"], "scan": chunk["scan_tile_lanes"],
                     "tau": chunk["rows"], "finalize": chunk["rows"], "exact": 1}[name]
        schedule.append(Launch("index", name, kernel, grid["ctas"], threads, units))
    for name in ("count_ids", "map_batch"):
        schedule.append(Launch("count_and_map", name, name, n, 128, n))
    schedule.append(Launch("attention", "attention", "sparse_mla_prefill_mg_dual_kernel",
                           2 * n, 384, ceil(2 * n / SMS)))
    return schedule


def service_cycles(grid, calibration):
    """Charge an exposed grid interval using the supplied calibrated rates."""
    if grid.phase == "attention":
        a = calibration["anchors"]
        return waves(grid.units, a["first_wave"], a["next_wave"])
    return linear(grid.units, calibration["cycles_per_unit"][grid.name])


def predict(trace, calibration):
    """Predict from untimed graph observations and an independent rate card."""
    ident = trace["identity"]
    if (ident["batch"], ident["rows_per_request"], ident["seed"], ident["sms"]) != (32, 1024, 713, SMS):
        raise ValueError("Expected B32 Q1024 seed 713 on 170 SMs")
    if ident.get("gpu") != "NVIDIA GeForce RTX 5090" or ident.get("flashinfer_revision") != FLASHINFER:
        raise ValueError("Trace requires the calibrated RTX 5090 and FlashInfer revision")
    if ident["length"] not in [k * 1024 for k in CONTEXTS]:
        raise ValueError("Unsupported context")
    if (calibration["training_rows"] != 2048 or calibration["training_k"] != list(TRAIN_K)
            or calibration["core_mhz"] != MHz):
        raise ValueError("Unexpected training split or clock")
    work, schedule = plan(ident["rows_per_request"], ident["length"])
    for actual, expected in zip(trace["chunks"], work["chunks"], strict=True):
        if actual["fallback_rows"] != 0:
            raise ValueError("EXACT rescan service is uncalibrated")
        if actual["pdl"] is not True or any(actual[k] != expected[k] for k in
                ("first_row", "rows", "useful_scores", "sample_tile_lanes")):
            raise ValueError("Native chunk disagrees with the causal work model")

    a = calibration["anchors"]
    if any(type(a[k]) is not int or a[k] < 0 for k in
           ("first_wave", "next_wave", "qk_offset", "ack_tail")) or min(a["first_wave"], a["next_wave"]) == 0:
        raise ValueError("Invalid calibrated intervals")
    phases = {}
    timeline = []
    graph = Schedule()
    qk = None
    for g in schedule:
        duration = service_cycles(g, calibration)
        interval = graph.place(duration)
        if qk is None and g.name in ("resident_4", "resident_2", "sample"):
            if a["qk_offset"] >= duration:
                raise ValueError("First QK lies outside its grid")
            qk = interval.start + a["qk_offset"]
        timeline.append(dict(phase=g.phase, name=g.name, ctas=g.ctas, units=g.units,
                             start=interval.start, end=interval.end))
        phases[g.phase] = phases.get(g.phase, 0) + duration
    cursor = graph.complete
    if qk is None:
        raise ValueError("First QK grid missing")
    if a["ack_tail"] >= phases["attention"]:
        raise ValueError("Last ACK lies outside attention")
    publication = cursor - a["ack_tail"]
    phases.update(complete=cursor, index_to_output=cursor - phases["prepare"])
    return dict(identity=ident, core_mhz=MHz, cycles=phases, launches=timeline,
                work=work, estimated_edges=dict(prepare_start=0, first_qk=qk,
                    final_write=publication, sparse_cycles=publication - qk,
                    qk_source="resident" if work["route"] == "resident" else "resident_proxy"))
