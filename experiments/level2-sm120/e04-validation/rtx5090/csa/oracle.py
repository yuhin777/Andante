"""Validate shared-baseline/sweep.py records and score independent CSA predictions.

The native driver checks IDs, compressed slots and BF16 output on a fresh replay
after each timed series. Its digests identify the reference workload. They do
not establish that a timing model independently computed those tensors.
"""

import math
import re
from statistics import median


# Pinned by sm120/kernels/csa/reference.py. Keep this checker free of CUDA imports.
REVISION = "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"
SOURCES = {
    "dsa_indexer.py": "f84b94b53b0a10c773bb9fd2a747e9e86f2d127293c21e5517770c0cbaa5628a",
    "experimental/sm120_dsa_indexer/_api.py": "38fcc235f65578aaf500101fbc4f0ff30d12bf0d3dd09f3bd446aed487550e86",
    "experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh": "94d4f8eaffed51dd165b0c9dcc1f62c5e565691d673974ac982408deca752361",
    "mla/_core.py": "fb1bf80b172718fc7fc25ec0c0d4cb292e6847923e88c1df84339e39b0348524",
}
FIXTURE = {"model_sha256", "request0_hidden_sha256", "request0_previous_hidden_sha256",
           "request0_historical_index_sha256", "request0_kv_sha256"}
OUTPUTS = ("ids_sha256", "slots_sha256", "output_sha256")
STAGES = ("prepare", "index", "count_and_map", "attention")
INTERVALS = ("complete", *STAGES, "index_to_output")
GATES = ("complete", "index_to_output")


def _require(ok, field):
    if not ok:
        raise ValueError(f"Invalid CSA record for {field}")


def _record(data, name):
    value = data.get(name)
    _require(isinstance(value, dict), name)
    return value


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _count(value, limit):
    return type(value) is int and 0 <= value <= limit


def _check_request(record, rows):
    _require(isinstance(record, dict) and record.get("rows") == rows
             and record.get("unique_winner_lists") == rows
             and _count(record.get("selected_incoming"), rows * 512), "winner coverage")
    arithmetic = _record(record, "index_arithmetic")
    _require(_nonnegative(arithmetic.get("max_score_difference_vs_fp64"))
             and _count(arithmetic.get("winner_substitutions_vs_fp64"), rows * 512),
             "index arithmetic")
    # Exact selection uses the ordered FP32 oracle. Differences from the FP64
    # diagnostic are legal, as are bounded misses of the legacy attention test.
    a = _record(record, "attention")
    elements = rows * 64 * 512
    _require(a.get("elements") == elements and a.get("atol") == 0.005
             and a.get("rtol") == 0.03 and a.get("relative_rms_limit") == 0.05
             and a.get("archive_miss_fraction_limit") == 0.0001
             and _count(a.get("archive_tolerance_misses"), elements * 0.0001)
             and _count(a.get("fp8_weight_bound_violations"), 0)
             and all(_nonnegative(a.get(k)) for k in ("max_abs", "rms", "relative_rms"))
             and a["rms"] <= a["max_abs"] and a["relative_rms"] < 0.05, "attention oracle")


def validate_reference(point: dict, *, map_control=False) -> dict:
    """Return only workload identity and verified post-series tensor digests."""
    _require(isinstance(point, dict) and point.get("status") == "ok", "status")
    env = _record(point, "environment")
    _require(env.get("gpu") == "NVIDIA GeForce RTX 5090" and env.get("sms") == 170
             and env.get("sm") == [12, 0] and env.get("l2_bytes") == 96 * 1024**2, "board")
    _require(env.get("flashinfer_revision") == REVISION
             and env.get("verified_sources") == SOURCES, "FlashInfer identity")
    shape = {k: point.get(k) for k in ("batch", "length", "rows_per_request", "seed")}
    batch, rows = shape["batch"], shape["rows_per_request"]
    _require(all(type(v) is int for v in shape.values()), "integer shape")
    if map_control:
        _require(batch == 32 and rows in (768, 1280) and shape["seed"] == 1009
                 and shape["length"] in (96 * 1024, 384 * 1024), "map control shape or seed")
    else:
        _require(batch in (1, 32) and rows in (128, 1024, 2048) and shape["seed"] == 713
                 and shape["length"] in {1024 * k for k in (4, 8, 16, 32, 64, 96, 128, 256, 512, 1024)},
                 "sweep shape or seed")
    fixture = _record(point, "fixture_sha256")
    _require(fixture.keys() == FIXTURE and all(map(_digest, fixture.values())), "fixture")
    records = point.get("correctness")
    _require(isinstance(records, list) and len(records) == batch, "request coverage")
    for record in records:
        _check_request(record, rows)
    hashes = {key: [record.get(key) for record in records] for key in OUTPUTS}
    for key, values in hashes.items():
        _require(all(map(_digest, values)) and len(set(values)) == batch, key)
    for name in ("uninstrumented", "marked"):
        series = _record(point, name)
        _require(series.get("replay_hashes") == hashes, f"{name} replay digests")
        for key in (("complete",) if name == "uninstrumented" else (*INTERVALS, "count_map_attention")):
            samples = _record(series, key).get("samples_us")
            _require(isinstance(samples, list) and len(samples) == 21, f"{name} {key} coverage")
    return dict(**shape, fixture_sha256=fixture.copy(), replay_hashes=hashes,
                gpu=env["gpu"], sms=env["sms"], flashinfer_revision=REVISION)


def timings(series, names):
    timings = {}
    for name in names:
        data = series[name]
        samples = data["samples_us"]
        _require(all(_nonnegative(t) and t > 0 for t in samples)
                 and median(samples) == data.get("median_us"), f"{name} timing")
        timings[name] = samples
    return timings


def compare(prediction: dict, point: dict) -> dict:
    """Score the plain graph and the marked event before indexing through output.

    The index event precedes metadata setup and does not identify first QK issue.
    """
    identity = validate_reference(point)
    _require(isinstance(prediction, dict) and prediction.get("identity") == identity,
             "prediction identity")
    _require(prediction.get("core_mhz") == 2895, "sparse-5090 clock")
    cycles = _record(prediction, "cycles")
    _require(all(type(cycles.get(k)) is int and cycles[k] > 0 for k in INTERVALS),
             "interval cycles")
    _require(cycles["complete"] == cycles["prepare"] + cycles["index_to_output"]
             and cycles["index_to_output"] == sum(cycles[k] for k in STAGES[1:]),
             "serial graph boundaries")

    plain = timings(point["uninstrumented"], ("complete",))
    marked = timings(point["marked"], (*INTERVALS, "count_map_attention"))
    for span, first, rest in (("complete", "prepare", "index_to_output"),
                              ("index_to_output", "index", "count_map_attention"),
                              ("count_map_attention", "count_and_map", "attention")):
        # CUDA returns each event difference in single-precision milliseconds.
        _require(all(math.isclose(t, a + b, rel_tol=2**-23)
                     for t, a, b in zip(marked[span], marked[first], marked[rest])),
                 f"marked {span} boundaries")

    samples = {k: (plain if k == "complete" else marked)[k] for k in INTERVALS}
    native = {k: median(v) for k, v in samples.items()}
    mad = {k: median(abs(t - native[k]) for t in v) for k, v in samples.items()}
    modeled = {k: cycles[k] / prediction["core_mhz"] for k in INTERVALS}
    errors = {k: 100 * (modeled[k] - native[k]) / native[k] for k in INTERVALS}
    return dict(native_median_us=native, native_mad_us=mad, predicted_us=modeled,
                signed_error_pct=errors, passed=all(abs(errors[k]) <= 10 for k in GATES))
