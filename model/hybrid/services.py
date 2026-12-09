"""Calibration card validation and pure hardware service cycle estimators."""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil, isfinite, log2
from typing import Any

from .hardware_model import BoardConfig
from .service import positive


REQUIRED_SCALAR_CALIBRATION_KEYS: tuple[str, ...] = (
    "dram_read_gbs",
    "dram_write_gbs",
    "dram_copy_gbs",
    "l2_bw_gbs",
    "l2_gather_gbs",
    "dram_gather_gbs",
    "l2_latency_cycles",
    "dram_latency_cycles",
    "kernel_launch_cycles",
    "graph_launch_cycles",
    "sfu_cycles_per_op",
    "alu_cycles_per_op",
)

# Used only by the selection and index estimators. A compute or copy workload
# must not invent these to pass the common card check.
SERVICE_CALIBRATION_KEYS: dict[str, str] = {
    "radix_topk": "topk_cycles_per_elem",
    "two_stage_topk": "topk_cycles_per_elem",
    "invert_csr": "csr_cycles_per_elem",
}

FORBIDDEN_LEAKAGE_KEYS: frozenset[str] = frozenset(
    {"target_ms", "measured_ms", "holdout_ms", "oracle_ms"}
)

SELECTION_MODES: frozenset[str] = frozenset(
    {"radix_topk", "threshold_mask", "two_stage_topk", "hw_streaming_radix"}
)

INDEX_TRANSFORM_MODES: frozenset[str] = frozenset(
    {"page_map", "tail_append", "invert_csr"}
)

LAUNCH_MODES: frozenset[str] = frozenset(
    {"graph_node", "kernel", "cooperative"}
)


def _check_no_leakage(obj: Any, path: str = "calibration") -> None:
    if isinstance(obj, Mapping):
        for key, val in obj.items():
            if key in FORBIDDEN_LEAKAGE_KEYS:
                raise ValueError(
                    f"Calibration card contains forbidden leakage key {key!r} at {path}"
                )
            _check_no_leakage(val, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _check_no_leakage(item, f"{path}[{idx}]")


def _nonneg_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected non-negative integer {name}, got {value!r}")
    return value


def _pos_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive integer {name}, got {value!r}")
    return value


def _nonneg_num(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"Expected non-negative finite {name}, got {value!r}")
    return float(value)


def validate_calibration_card(cal: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate primitive hardware calibration parameters and reject target leakage keys."""
    if not isinstance(cal, Mapping):
        raise TypeError("Calibration card must be a mapping")
    _check_no_leakage(cal)

    for key in REQUIRED_SCALAR_CALIBRATION_KEYS:
        if key not in cal:
            raise ValueError(f"Missing required calibration parameter {key!r}")
        positive(cal[key], f"calibration[{key!r}]")

    if "mma_efficiency" not in cal:
        raise ValueError("Missing required calibration parameter 'mma_efficiency'")
    mma_eff = cal["mma_efficiency"]
    if not isinstance(mma_eff, Mapping) or not mma_eff:
        raise ValueError("calibration['mma_efficiency'] must be a non-empty mapping")
    for prec, eff in mma_eff.items():
        if not isinstance(prec, str) or not prec:
            raise ValueError(f"Invalid precision key {prec!r} in mma_efficiency")
        positive(eff, f"calibration['mma_efficiency'][{prec!r}]")

    if "calibrated_core_mhz" in cal:
        positive(cal["calibrated_core_mhz"], "calibration['calibrated_core_mhz']")
    if "cooperative_launch_cycles" in cal:
        positive(cal["cooperative_launch_cycles"], "calibration['cooperative_launch_cycles']")

    return cal


def require_calibration(cal: Mapping[str, Any], key: str) -> float:
    """Return one positive service parameter after the common card check.

    Callers name the parameter their estimator actually uses. A missing key is
    an error for that service, not a reason to reject every other workload.
    """
    validate_calibration_card(cal)
    if key not in cal:
        raise ValueError(f"Missing calibration parameter {key!r} required by this service")
    return float(positive(cal[key], f"calibration[{key!r}]"))


def _active_sms(board: BoardConfig, active_ctas: int) -> int:
    if not isinstance(board, BoardConfig):
        raise TypeError("Expected a BoardConfig instance")
    ctas = _pos_int(active_ctas, "active_ctas")
    return min(board.sms, ctas)


def mma_cycles(
    board: BoardConfig,
    cal: Mapping[str, Any],
    flops_or_macs: int | float,
    precision: str,
    active_ctas: int,
    tensor_partitions: int | None = None,
    *,
    is_macs: bool = False,
) -> int:
    """Estimate tensor-core MMA core cycles for the supplied FLOPs/MACs and concurrency."""
    validate_calibration_card(cal)
    active_sms = _active_sms(board, active_ctas)
    work = _nonneg_num(flops_or_macs, "flops_or_macs")
    if precision not in board.tensor_rates:
        raise ValueError(f"Unsupported tensor precision {precision!r} for board {board.name!r}")
    mma_eff_map = cal["mma_efficiency"]
    if precision not in mma_eff_map:
        raise ValueError(f"Missing mma_efficiency entry for precision {precision!r}")
    eff = float(mma_eff_map[precision])

    partitions = (
        board.tensor_partitions_per_sm
        if tensor_partitions is None
        else _pos_int(tensor_partitions, "tensor_partitions")
    )

    if work == 0.0:
        return 0

    flops = (2.0 * work) if is_macs else work
    rate_per_sm = (
        board.tensor_rates[precision]
        * (partitions / board.tensor_partitions_per_sm)
        * eff
    )
    return max(1, ceil(flops / (active_sms * rate_per_sm)))


def sfu_cycles(
    board: BoardConfig,
    cal: Mapping[str, Any],
    ops: int | float,
    active_ctas: int,
) -> int:
    """Estimate special-function-unit (e.g. exp2/rcp) core cycles."""
    validate_calibration_card(cal)
    active_sms = _active_sms(board, active_ctas)
    work = _nonneg_num(ops, "ops")
    if work == 0.0:
        return 0
    return max(1, ceil((work * cal["sfu_cycles_per_op"]) / (active_sms * board.sfu_pipes_per_sm)))


def alu_cycles(
    board: BoardConfig,
    cal: Mapping[str, Any],
    ops: int | float,
    active_ctas: int,
) -> int:
    """Estimate SIMT FP32/INT ALU core cycles."""
    validate_calibration_card(cal)
    active_sms = _active_sms(board, active_ctas)
    work = _nonneg_num(ops, "ops")
    if work == 0.0:
        return 0
    return max(1, ceil((work * cal["alu_cycles_per_op"]) / (active_sms * board.fp32_alus_per_sm)))


def selection_cycles(
    board: BoardConfig,
    cal: Mapping[str, Any],
    rows: int,
    candidates_per_row: int,
    k_select: int,
    mode: str,
    active_ctas: int,
) -> int:
    """Estimate score selection / Top-K / threshold-masking core cycles."""
    validate_calibration_card(cal)
    active_sms = _active_sms(board, active_ctas)
    n_rows = _nonneg_int(rows, "rows")
    n_cand = _nonneg_int(candidates_per_row, "candidates_per_row")
    k_val = _nonneg_int(k_select, "k_select")
    if mode not in SELECTION_MODES:
        raise ValueError(f"Unknown selection mode {mode!r}; expected one of {sorted(SELECTION_MODES)}")

    if n_rows == 0 or n_cand == 0:
        return 0

    elems = n_rows * n_cand
    if mode == "threshold_mask":
        # Linear compare + bitmask compaction on SIMT ALUs.
        total_ops = elems + n_rows * min(k_val, n_cand)
        return max(1, ceil((total_ops * cal["alu_cycles_per_op"]) / (active_sms * board.fp32_alus_per_sm)))

    if mode == "radix_topk":
        per_elem = require_calibration(cal, SERVICE_CALIBRATION_KEYS[mode])
        return max(1, ceil((elems * per_elem) / active_sms))

    if mode == "two_stage_topk":
        # Stage 1 per-chunk selection over all candidates + stage 2 cross-chunk merge.
        per_elem = require_calibration(cal, SERVICE_CALIBRATION_KEYS[mode])
        eff_k = max(1, min(k_val, n_cand))
        chunks = max(1, ceil(n_cand / max(1, 2 * eff_k)))
        if chunks == 1:
            stage2_elems = 0
        else:
            stage2_elems = n_rows * chunks * eff_k * max(1, ceil(log2(max(2, chunks))))
        total_elems = elems + stage2_elems
        return max(1, ceil((total_elems * per_elem) / active_sms))

    # mode == "hw_streaming_radix": streaming hardware selector overlaps scoring,
    # leaving only final per-row selector merge drain.
    merge_cycles = max(1, board.extensions.selector_merge_cycles)
    return max(1, ceil((n_rows * merge_cycles) / active_sms))


def index_transform_cycles(
    board: BoardConfig,
    cal: Mapping[str, Any],
    rows: int,
    k_select: int,
    num_buckets: int,
    mode: str,
    active_ctas: int,
) -> int:
    """Estimate page-table lookup, tail append, or CSR inversion core cycles."""
    validate_calibration_card(cal)
    active_sms = _active_sms(board, active_ctas)
    n_rows = _nonneg_int(rows, "rows")
    k_val = _nonneg_int(k_select, "k_select")
    buckets = _nonneg_int(num_buckets, "num_buckets")
    if mode not in INDEX_TRANSFORM_MODES:
        raise ValueError(
            f"Unknown index transform mode {mode!r}; expected one of {sorted(INDEX_TRANSFORM_MODES)}"
        )

    entries = n_rows * k_val
    if mode == "page_map":
        if entries == 0:
            return 0
        return max(1, ceil((entries * cal["alu_cycles_per_op"]) / (active_sms * board.fp32_alus_per_sm)))

    if mode == "tail_append":
        total_entries = entries + n_rows * buckets
        if total_entries == 0:
            return 0
        return max(
            1,
            ceil((total_entries * cal["alu_cycles_per_op"]) / (active_sms * board.fp32_alus_per_sm)),
        )

    # mode == "invert_csr": histogram + prefix scan over buckets + scatter.
    total_work = entries + buckets
    if total_work == 0:
        return 0
    per_elem = require_calibration(cal, SERVICE_CALIBRATION_KEYS[mode])
    return max(1, ceil((total_work * per_elem) / active_sms))


def launch_cycles(
    board: BoardConfig,
    cal: Mapping[str, Any],
    mode: str = "graph_node",
) -> int:
    """Return calibrated launch latency in core cycles for the launch mode."""
    if not isinstance(board, BoardConfig):
        raise TypeError("Expected a BoardConfig instance")
    validate_calibration_card(cal)
    if mode not in LAUNCH_MODES:
        raise ValueError(f"Unknown launch mode {mode!r}; expected one of {sorted(LAUNCH_MODES)}")
    if mode == "graph_node":
        return max(1, ceil(cal["graph_launch_cycles"]))
    if mode == "cooperative" and "cooperative_launch_cycles" in cal:
        return max(1, ceil(cal["cooperative_launch_cycles"]))
    return max(1, ceil(cal["kernel_launch_cycles"]))
