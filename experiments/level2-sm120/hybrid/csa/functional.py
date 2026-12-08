"""Check archived B32 functional evidence before joining the timing models."""

import argparse
from bisect import bisect_left
from hashlib import sha256
from importlib import import_module
import json
import math
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[4]
E1 = ROOT / "experiments/level1-rtx5090/shared-baseline"
LEVEL = ROOT / "experiments/level2-sm120"
sys.path.insert(0, str(ROOT))
try:
    dispatch = import_module("model.hybrid.workloads.csa.dispatch").dispatch
    oracle = import_module("experiments.level2-sm120.e04-validation.rtx5090.csa.oracle")
finally:
    sys.path.pop(0)

BATCH, ROWS, TOP, WINDOW = 32, 1024, 512, 128
QUERIES = BATCH * ROWS
E4 = "e04-validation/results/20261207-csa-O7ugsi6E"
E5 = "e05-operator/results/20261207-loop-5090"
CAPTURE = "e05-operator/results/20261207-b32-5090/functional/artifacts/data"


def require(ok, what):
    if not ok:
        raise ValueError(f"Functional evidence mismatch: {what}")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_chunks(chunks, length):
    work = dispatch(BATCH, ROWS, length)
    require(len(chunks) == len(work["chunks"]), "dispatch coverage")
    for chunk, expected in zip(chunks, work["chunks"], strict=True):
        require(type(chunk["fallback_rows"]) is int and chunk["fallback_rows"] == 0,
                "EXACT fallback unsupported")
        require(chunk["pdl"] is True and all(type(chunk[k]) is int and chunk[k] == expected[k]
                for k in ("first_row", "rows", "useful_scores", "sample_tile_lanes")),
                "causal chunk or sampled work")
    return work["visible_scores"]


def check_pages(logical, physical, table, base):
    """Reconstruct a request-local permutation from all observed accesses."""
    for token, slot in zip(logical, physical, strict=True):
        page = token >> 6
        mapped = (slot >> 6) - base
        if (token ^ slot) & 63 or not 0 <= mapped < len(table):
            raise ValueError("Wrong page offset or request pool")
        if table[page] is None:
            table[page] = mapped
        elif table[page] != mapped:
            raise ValueError("Inconsistent translation of one page")


def check_row(ids, local, extra, request, end, start, tables):
    require(len(ids) == TOP and len(local) == WINDOW and len(extra) == TOP, "short row")
    require(ids[0] >= 0 and ids[-1] < end // 4, "causal Key visibility")
    require(all(a < b for a, b in zip(ids, ids[1:])), "unique ascending Top-K IDs")
    main, compressed = tables
    check_pages(range(end - WINDOW - start, end - start), local, main, request * len(main))
    check_pages(ids, extra, compressed, request * len(compressed))


def check_tensors(folder, fixture, native):
    """Stream one request at a time and reproduce the interleaved consumer digest."""
    first = fixture["first_query"]
    start = fixture["main_start"]
    hashes = fixture["identity"]["replay_hashes"]
    specs = fixture["tensors"]
    widths = {"ids": TOP, "local": WINDOW, "extra": TOP}
    require(set(specs) == set(widths), "tensor inventory")
    for key, width in widths.items():
        spec = specs[key]
        require(spec["file"] == key + ".bin" and spec["dtype"] == "<i4"
                and spec["shape"] == [QUERIES, width] and spec["bytes"] == QUERIES * width * 4
                and (folder / spec["file"]).stat().st_size == spec["bytes"], key + " layout")

    whole = {key: sha256() for key in widths}
    combined = sha256()
    incoming = 0
    observed = [0, 0]
    with (folder / "ids.bin").open("rb") as ids, (folder / "local.bin").open("rb") as local, \
            (folder / "extra.bin").open("rb") as extra:
        for b, record in enumerate(fixture["correctness"]):
            gold = (hashes["ids_sha256"][b], record["local_sha256"], hashes["slots_sha256"][b])
            raw = {}
            for key, stream, expected in zip(widths, (ids, local, extra), gold, strict=True):
                data = stream.read(ROWS * widths[key] * 4)
                require(sha256(data).hexdigest() == expected, f"{key} request {b}")
                whole[key].update(data)
                raw[key] = memoryview(data)
            tables = [[None] * (n // BATCH) for n in fixture["pool_pages"]]
            rows = [struct.iter_unpack(f"<{width}i", raw[key]) for key, width in widths.items()]
            selected = 0
            for r, (winners, main, compressed) in enumerate(zip(*rows, strict=True)):
                check_row(winners, main, compressed, b, first + r + 1, start, tables)
                selected += TOP - bisect_left(winners, first // 4)
                for key in ("local", "extra"):
                    stride = widths[key] * 4
                    combined.update(raw[key][r * stride:(r + 1) * stride])
            for i, table in enumerate(tables):
                used = [page for page in table if page is not None]
                require(len(used) == len(set(used)), "aliased physical pages")
                observed[i] += len(used)
            require(selected == record["selected_incoming"] ==
                    native["correctness"][b]["selected_incoming"], "incoming Keys")
            incoming += selected
    for key, sha in whole.items():
        require(sha.hexdigest() == specs[key]["sha256"], key + " file checksum")
    return combined.hexdigest(), incoming, observed


def check_dense(record, index):
    require(record["request"] == index and record["rows"] == ROWS, "request order")
    dot = record["index_arithmetic"]
    bound = dot["max_integer_partial_bound"]
    require(dot["dot_dtype"] == "torch.float32" and type(bound) is int and 0 < bound <= 2**24,
            "exact dot bound")
    a = record["attention"]
    require(a["elements"] == ROWS * 64 * 512 and a["atol"] == .005 and a["rtol"] == .03
            and a["relative_rms_limit"] == .05 and a["archive_miss_fraction_limit"] == .0001
            and type(a["archive_tolerance_misses"]) is int
            and 0 <= a["archive_tolerance_misses"] <= .0001 * a["elements"]
            and a["fp8_weight_bound_violations"] == 0 and 0 <= a["relative_rms"] < .05
            and 0 <= a["rms"] <= a["max_abs"] and math.isfinite(a["max_abs"]), "dense BF16")
    return bound


def check_consumer(path, fixture, capture, slots, scheduled):
    n = read(path)
    ident = fixture["identity"]
    require(n["fixture_sha256"] == capture and n["environment"] == fixture["environment"]
            and (n["batch"], n["queries"], n["context"], n["topk"], n["seed"]) ==
            (BATCH, QUERIES, ident["length"], TOP, 713) and n["peer_feedback"] is False
            and n.get("query_offset_bytes", 0) == 0, "persistent fixture")
    require(n["original_hashes"] == ident["replay_hashes"]
            and n["ids_sha256"] == fixture["tensors"]["ids"]["sha256"]
            and n["output_sha256"] == ident["replay_hashes"]["output_sha256"]
            and n["slot_sha256"] == slots and n["lse_sha256"] == fixture["lse_sha256"],
            "persistent IDs, mapping, BF16 or FP32 LSE")
    arms = n["results"]
    for arm in (("consumer", "trace", "schedule") if scheduled else ("consumer", "trace")):
        require(arms[arm]["bit_exact"] is True, arm + " post-replay comparison")
    require(digest(path.with_name("trace.bin")) == arms["trace"]["sha256"], "consumer trace")


def check_boundary(data, full, *, marked=False):
    """Marked and plain full graphs share a boundary label but use different events."""
    require(data["boundary"].startswith("Preparation start" if full else "Frozen IDs"),
            "software control boundary")
    arms = data["results"].values()
    if marked:
        boundary = "External CUDA events before metadata and after BF16 and LSE"
        require(full and data.get("index_boundary") == boundary, "unexpected optimized index boundary")
        require(all(isinstance(arm.get("index_to_output"), dict) for arm in arms),
                "missing marked index interval")
    else:
        require("index_boundary" not in data and all("index_to_output" not in arm for arm in arms),
                "expected an uninstrumented software control")


def check_fair(data, fixture, capture, full):
    check_boundary(data, full)
    require(data["identity"] == fixture["identity"] and data["capture_sha256"] == capture
            and data["environment"] == fixture["environment"], "software control identity")
    require(data["actual_lse_sha256"] == data["expected_lse_sha256"] == fixture["lse_sha256"],
            "software FP32 LSE")
    arms = data["results"]
    require({"stock", "weights_pair_vec"} <= arms.keys()
            and all(a["correct"] is True for a in arms.values()), "software arm validation")


def context(level, k):
    name = f"b32-h{k}k-q1024.json"
    baseline, loop = level / E4, level / E5
    native = read(baseline / "native" / name)
    trace = read(baseline / "traces" / name)
    prediction = baseline / "predictions" / name
    ident = oracle.validate_reference(native)
    length = k * 1024
    require((ident["batch"], ident["rows_per_request"], ident["length"], ident["seed"]) ==
            (BATCH, ROWS, length, 713), "paper workload")
    scores = check_chunks(trace["chunks"], length)
    folder = loop / f"fixture/artifacts/data/h{k}"
    manifest = folder / "manifest.json"
    f = read(manifest)
    # The native control jobs read the initial E5 capture. A second capture
    # added explicit stock LSE without changing the input or output tensors.
    original = level / CAPTURE / f"h{k}/manifest.json"
    old = read(original)
    require(all(old[key] == f[key] for key in (
        "status", "identity", "environment", "tensors", "correctness", "checked_rows",
        "causal_scores", "main_start", "first_query", "pool_pages",
        "independent_selector_consumer_hashes")), "earlier E5 capture differs")
    capture = digest(original)
    require(f["status"] == "ok" and f["environment"] == native["environment"]
            and ident == trace["identity"] == read(prediction)["identity"] == f["identity"]
            and f["independent_selector_consumer_hashes"] == ident["replay_hashes"],
            "shared identity and post-series digests")
    for path in (prediction, E1 / "reference.py", E1 / "batch.py", E1 / "prep.py",
                 LEVEL / "e05-operator/andante/native/fixture.py"):
        require(digest(path) == f["source_sha256"][path.name], path.name + " source")
    first = length - ROWS
    require(f["first_query"] == first and f["main_start"] == first - WINDOW
            and f["pool_pages"] == [BATCH * (ROWS + WINDOW) // 64, BATCH * length // 256]
            and f["checked_rows"] == QUERIES and f["causal_scores"] == scores
            and len(f["correctness"]) == BATCH, "compact KV layout or coverage")
    require(re.fullmatch("[0-9a-f]{64}", f["lse_sha256"])
            and f["lse_sha256"] == f["reference_lse_sha256"], "stock FP32 LSE")
    bound = max(check_dense(r, i) for i, r in enumerate(f["correctness"]))
    s = read(loop / f"selector01/artifacts/data/h{k}.json")
    require(s["status"] == "ok" and s["environment"] == f["environment"]
            and s["length"] == length and s["queries"] == QUERIES and s["valid_ranks"] == scores
            and s["maximum_integer_bound"] == bound and s["sampled_two_k64_ranks"] == QUERIES * 4
            and s["packed_reference_mismatches"] == s["selector_mismatches"] == 0
            and s["selected_ids"] == QUERIES * TOP and s["ids_sha256"] == f["tensors"]["ids"]["sha256"],
            "model selector or packed K64 cross-check")
    slots, incoming, observed = check_tensors(folder, f, native)
    for bench in ("bench03" if k == 512 else "bench04", "bench07"):
        check_consumer(loop / f"{bench}/artifacts/data/h{k}/native.json", f, capture, slots,
                       bench == "bench07")
    for arm in ("fair03", "fair04"):
        check_fair(read(loop / f"{arm}/artifacts/data/h{k}/stock.json"), f, capture, arm == "fair04")
    checks = [r["attention"] for r in f["correctness"]]
    return dict(queries=QUERIES, causal_scores=scores, chunks=len(trace["chunks"]), fallback_rows=0,
                selected_ids=QUERIES * TOP, selected_incoming=incoming, observed_pages=observed,
                pool_pages=f["pool_pages"], translated_slots=QUERIES * (TOP + WINDOW),
                bf16_elements=QUERIES * 64 * 512, fp32_lse_elements=QUERIES * 64,
                max_relative_rms=max(a["relative_rms"] for a in checks),
                archive_tolerance_misses=sum(a["archive_tolerance_misses"] for a in checks),
                cache_append_slots_checked_by_sweep=QUERIES + QUERIES // 4,
                packed_k64_ranks=s["sampled_two_k64_ranks"], fixture_sha256=digest(manifest),
                control_capture_sha256=capture,
                ids_sha256=s["ids_sha256"], mapped_sha256=slots, lse_sha256=f["lse_sha256"])


def validate(experiments: Path) -> dict:
    contexts = {}
    for k in (128, 256, 512):
        try:
            contexts[str(k)] = context(Path(experiments) / "level2-sm120", k)
        except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"{k}K functional evidence: {exc}") from exc
    return dict(passed=True, contexts=contexts, limitations=[
        "Rank order and cache contents use archived native checks. Only IDs and slots are re-read.",
        "FP32 LSE is compared bitwise with stock. The independent dense oracle covers BF16.",
        "Packed two-K64 arithmetic is sampled at four ranks per row. No full B32 instruction replay."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    print(json.dumps(validate(parser.parse_args().experiments), indent=2, allow_nan=False))
