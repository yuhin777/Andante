"""Join one validated B32 replay to the two matched E4 timing intervals."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

from replay.check import verify

CLOCK = 2_895_000  # Cycles per millisecond. Core frequency is in MHz in E4.
OPT = "weights_pair_vec"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def event(record):
    samples = record["samples_ms"]
    center = median(samples)
    mad = median(abs(x - center) for x in samples)
    assert len(samples) % 2 and min(samples) > 0
    assert center == record["median_ms"] and mad == record["mad_ms"]
    clocks = record.get("sm_mhz", record.get("clocks_mhz"))
    assert len(clocks) == len(samples)
    return dict(ms=center, mad_ms=mad, samples=len(samples), median_mhz=median(clocks))


def cache(count):
    total = sum(count[k] for k in ("hit", "merge", "forward"))
    return dict(**count, accepted=total, hit_fraction=count["hit"] / total,
                merge_fraction=count["merge"] / total, reuse=1 - count["forward"] / total)


def evaluate(args):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for validation")
    b, f, s, n, j, fair = map(read, (args.baseline, args.fixture, args.selector,
                                    args.native, args.replay, args.fair))
    verify(j)
    assert len(j["waves"]) == 26 and not j["peer_feedback"]
    h = j["H"]
    assert h in (131072, 262144, 524288)
    target = read(args.targets)["results"][str(h // 1024)]
    edges = b["estimated_edges"]
    assert edges == target["baseline_edges"] and b["core_mhz"] * 1000 == CLOCK
    assert edges["sparse_cycles"] == edges["final_write"] - edges["first_qk"]
    assert [op["name"] for op in b["launches"][-3:]] == ["count_ids", "map_batch", "attention"]
    tail_ms = (edges["final_write"] - b["launches"][-3]["start"]) / CLOCK
    assert (j["sms"], j["rows"], j["panels"], j["registers"], j["allocation"]) == (170, 8, 2, 168, 98304)
    assert j["groups"] == target["groups"] and j["grants"] == target["scheduled_grants"]
    assert (n["context"], n["batch"], n["queries"], n["topk"], n["seed"]) == (h, 32, 32768, 512, 713)
    assert not n["peer_feedback"] and n.get("query_offset_bytes", 0) == 0
    assert f["status"] == s["status"] == "ok"
    assert f["checked_rows"] == s["queries"] == 32768
    assert s["valid_ranks"] == f["causal_scores"] == target["visible_scores"]
    assert s["sampled_two_k64_ranks"] == 4 * s["queries"]
    assert s["selected_ids"] == j["id_elements"] and s["length"] == h
    assert s["selector_mismatches"] == s["packed_reference_mismatches"] == 0
    capture = args.capture or args.fixture
    cap = read(capture)
    assert b["identity"] == cap["identity"] == f["identity"] == fair["identity"]
    assert n["fixture_sha256"] == digest(capture) == fair["capture_sha256"]
    assert f["tensors"] == cap["tensors"] and set(f["tensors"]) == {"local", "extra", "ids"}
    for name, spec in f["tensors"].items():
        for root in {args.fixture.parent, capture.parent}:
            assert digest(root / (name + ".bin")) == spec["sha256"]
    assert n["ids_sha256"] == s["ids_sha256"] == f["tensors"]["ids"]["sha256"]
    assert n["original_hashes"] == f["independent_selector_consumer_hashes"] == b["identity"]["replay_hashes"]
    assert n["output_sha256"] == n["original_hashes"]["output_sha256"]
    assert f["reference_lse_sha256"] == f["lse_sha256"] == n["lse_sha256"]
    checks = [row["attention"] for row in f["correctness"]]
    assert len(checks) == 32 and sum(row["elements"] for row in checks) == 32768 * 64 * 512
    for row in checks:
        assert not row["fp8_weight_bound_violations"] and row["relative_rms"] < 0.05
        assert row["archive_tolerance_misses"] <= 0.0001 * row["elements"]
    r = n["results"]
    for arm in ("consumer", "trace"):
        assert r[arm]["bit_exact"] and r[arm]["resources"] == [168, 0, 1]
        assert r[arm]["shared"] == j["allocation"]
    assert isclose(r["consumer"]["median_ms"], j["consumer_ms"], rel_tol=1e-10)
    assert digest(args.native.with_name("trace.bin")) == r["trace"]["sha256"]
    if args.receipt:
        records = {Path(path).name: key for key, path in
                   (line.split(maxsplit=1) for line in args.receipt.read_text().splitlines())}
        for path in (args.native, args.native.with_name("trace.bin"), capture):
            assert digest(path) == records[path.name]

    def matched(data, boundary):
        assert data["boundary"].startswith(boundary) and data["identity"] == f["identity"]
        assert data["expected_lse_sha256"] == data["actual_lse_sha256"] == n["lse_sha256"]
        pair = data["results"]
        for name in ("stock", OPT):
            assert pair[name]["correct"] and pair[name]["occupancy"] == 1
        before, after = pair["stock"], pair[OPT]
        assert len(before["samples_ms"]) == len(after["samples_ms"])
        delta = median(a - b for a, b in zip(after["samples_ms"], before["samples_ms"]))
        assert delta == after["minus_stock"]["median_ms"]
        return dict(stock=event(before), optimized=event(after), paired_delta_ms=delta)

    controls = matched(fair, "Frozen IDs")
    native = {name: event(r[name]) for name in ("consumer", "trace", "stock", "intact")}
    native["count_map_attention"] = controls
    if args.full_graph:
        native["full_graph"] = matched(read(args.full_graph), "Preparation start")
    scores = {}
    for path in ("full", "sparse"):
        prep = b["cycles"]["prepare"] if path == "full" else 0
        start = edges["prepare_start" if path == "full" else "first_qk"]
        baseline = (edges["final_write"] - start) / CLOCK
        # Transfer the paired software delta to E4. The native full-graph
        # experiment is kept separate because its launch boundary differs.
        tuned = baseline + controls["paired_delta_ms"]
        # Alternative with the entire terminal segment calibrated on the
        # same board. Event completion is a proxy for the last output store.
        symmetric = baseline - tail_ms + controls["optimized"]["ms"]
        symmetric_stock = baseline - tail_ms + controls["stock"]["ms"]
        first = 0 if path == "full" else j["calibrated_first_grant"]
        raw_first = 0 if path == "full" else j["first_grant"]
        ms = (prep + j["calibrated_last_output"] - first) / CLOCK
        raw = (prep + j["last_output"] - raw_first) / CLOCK
        goal = target["achievable"][path + "_ms"]
        assert isclose(baseline / goal, target["achievable"][path + "_speedup"])
        scores[path] = dict(
            baseline_ms=baseline, prediction_ms=ms, raw_ms=raw, speedup=baseline / ms,
            fair_baseline_ms=tuned, fair_speedup=tuned / ms, fair_target_speedup=tuned / goal,
            replacement_stock_ms=symmetric_stock, replacement_stock_speedup=symmetric_stock / ms,
            replacement_optimized_ms=symmetric, replacement_optimized_speedup=symmetric / ms,
            frozen_speedup=baseline / goal, target_ms=goal, attainment=goal / ms,
            fair_vs_original_target=(tuned / ms) / (baseline / goal),
            raw_attainment=goal / raw, passes=goal / ms >= 0.90,
            ideal_fraction=target["ideal"][path + "_ms"] / ms,
            resource_fraction=target["resource"][path + "_ms"] / ms,
            fixed_prep_ideal_fraction=target["ideal_fixed_prep"][path + "_ms"] / ms,
        )
    lead = [w["calibrated_consumer_end"] - w["calibrated_scan_end"] for w in j["waves"]
            if w["consumers"] and w["scans"]]
    assert len(lead) == 24
    service = dict(
        key=cache(j["key"]), kv=cache(j["kv"]), control_kv=cache(j["control_kv"]),
        mixed_scan_late=sum(x < 0 for x in lead), min_scan_lead_ms=min(lead) / CLOCK,
        max_scan_lead_ms=max(lead) / CLOCK, mixed_overrun_ms=j["calibrated_scan_overrun"] / CLOCK,
        fill_ms=(j["waves"][0]["release"] - j["waves"][0]["origin"]) / CLOCK,
        drain_ms=(j["calibrated_last_output"] - j["waves"][-1]["calibrated_origin"]) / CLOCK,
        scan_ms=j["scan_sum"] / CLOCK, barrier_ms=(j["barrier_sum"] - j["waves"][-1]["barrier"]) / CLOCK,
        scan_overlap=j["overlap_sm_cycles"] / j["scan_sm_cycles"],
        scan_in_attention=j["attention_overlap_sm_cycles"] / j["scan_sm_cycles"],
        staging_service=1-j["misses"] / j["checks"],
        attention_service=1-j["attention_misses"] / j["attention_checks"],
        first_miss=j["first_misses"] / j["first_checks"],
        attention_first_miss=j["attention_first_misses"] / j["attention_first_checks"],
        selector_tail_ms=j["critical_scan_selector_tail"] / CLOCK,
        export_tail_ms=j["critical_scan_export_tail"] / CLOCK,
        differential_ms=(j["calibrated_consumer_sum"] - j["nominal_consumer_sum"]) / CLOCK,
        dram_read_gb=32*j["dram_reads"]/1e9, dram_write_gb=32*j["dram_writes"]/1e9,
        fifo_peak=j["peak_fifo"], pending_peak=j["peak_pending"])
    validation = dict(rows=s["queries"], scores=s["valid_ranks"], ids=s["selected_ids"],
                      slots=s["queries"] * 640, bf16=s["queries"] * 32768, lse=s["queries"] * 64,
                      max_relative_rms=max(row["relative_rms"] for row in checks),
                      element_misses=sum(row["archive_tolerance_misses"] for row in checks))
    return dict(context=h, intervals=scores, native=native, validation=validation, replay=service)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "targets", "fixture", "selector", "native", "replay", "fair"):
        p.add_argument(name, type=Path)
    p.add_argument("--capture", type=Path, help="Manifest used at measurement time if regenerated later")
    p.add_argument("--full-graph", type=Path)
    p.add_argument("--receipt", type=Path, help="Replay SHA256 list for native.json, trace.bin and manifest.json")
    print(json.dumps(evaluate(p.parse_args()), indent=2, allow_nan=False))
