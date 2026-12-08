"""Compose measured software service and finite joint schedules in core cycles."""

from math import ceil, isclose, isfinite
from statistics import median

SPANS = ("complete", "index_to_output", "sparse", "final_write")


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def validate_config(cfg, profile):
    """Reject values outside the implemented contract, including a double K64 budget."""
    fields = {}
    for line in profile.splitlines():
        parts = line.split("#")[0].split()
        if len(parts) >= 2:
            fields[parts[0]] = parts[1]
    clocks = [cfg["mhz"][d] for d in ("core", "interconnect", "l2", "dram")]
    l2, mem = cfg["l2"], cfg["dram"]
    require(cfg["profile"] == "sparse-5090" and cfg["sm"] == 120 and
            cfg["sms"] == int(fields["-gpgpu_n_clusters"]) == 170 and
            clocks == [2895, 2895, 2317, 13801] and
            fields["-gpgpu_clock_domains"] == ":".join(map(str, clocks)), "SM120 clock or SM mismatch")
    require(int(fields["-gpgpu_n_mem"]) == mem["channels"] == 16 and
            mem["bytes_per_burst"] == 32 and mem["ticks_per_burst"] == 4 and
            l2["partitions"] == 16 * int(fields["-gpgpu_n_sub_partition_per_mchannel"]) == 128 and
            l2["sector_bytes"] == 32 and
            (l2["sets"], l2["ways"], l2["line_bytes"], l2["mshrs"], l2["merge_limit"])
            == (256, 24, 128, 192, 96) and
            fields["-gpgpu_cache:dl2"] == "S:256:128:24,L:B:m:L:P,A:192:96,32:0,32" and
            fields["-gpgpu_l2_rop_latency"] == "260" and fields["-dram_latency"] == "254",
            "Memory profile differs from the trace backend")
    require(cfg["workload"] == dict(batch=32, queries=1024, contexts_k=[128, 256, 512],
                                    seed=713, heads=64, top_k=512, window=128, compression=4),
            "Unsupported workload")
    require(cfg["andante"] == dict(tile_rows=8, panels=2, slots=6, registers=168,
                                   peer_feedback=False, waves=26, launch_cycles=5501,
                                   admission_cycles=1337, fifo=8, pending=204), "Unsupported schedule")
    designs = cfg["designs"]
    expected = dict(B0="stock", B1="weights_pair_vec", B1_matched="persistent",
                    P1="persistent", P2="persistent", P3="persistent")
    require(designs.keys() == expected.keys(), "Incomplete ablation")
    for name, d in designs.items():
        require(d["native_k64"] is name.startswith("B") and d["dedicated_k64"] is name.startswith("P")
                and d["overlap"] is (name == "P3") and d["consumer"] == expected[name]
                and d["selection"] == ("streaming" if name in ("P2", "P3") else "software"),
                f"Unsupported resource assignment for {name}")


def timeline(prepare, release, last, first):
    """Keep both graph completion and the internal final-store estimate."""
    require(0 < first < last <= release and prepare > 0, "Inconsistent timing edges")
    return dict(prepare=prepare, complete=prepare + release, index_to_output=release,
                first_qk_offset=first, sparse=last - first, final_write=prepare + last,
                retirement_tail=release - last)


def replay_arm(data, prepare, raw=False):
    prefix = "" if raw else "calibrated_"
    require(len(data["waves"]) == 26, "Partial replay has no operator result")
    return timeline(prepare, *(data[prefix + edge] for edge in ("release", "last_output", "first_grant")))


def ratios(a, b):
    return {key: a[key] / b[key] for key in SPANS}


def replay_identity(data, k, arch, ms, eff, *, serialized=False, slots=6, waves=26,
                    latency=1, disjoint=False):
    require(data["H"] == 1024*k and data["sms"] == 170 and data["rows"] == arch["tile_rows"]
            and data["panels"] == arch["panels"] and data["registers"] == arch["registers"]
            and data["slots"] == slots and data["peer_feedback"] is False
            and data["no_overlap"] is serialized and data.get("disjoint_key", False) is disjoint
            and data["launch_credit"] == arch["launch_cycles"] and len(data["waves"]) == waves
            and data["latency"] == latency and isclose(data["efficiency"], eff, rel_tol=1e-10)
            and isclose(data["consumer_ms"], ms, rel_tol=1e-10), "Mismatched replay inputs")


def distribute(budget, waves):
    """Allocate cycles by padded tile work and carry integer rounding across waves."""
    total = sum(w["groups"] for w in waves)
    require(total > 0 and budget >= 0, "Invalid wave service")
    remaining, previous = [], 0
    cumulative = 0
    for w in waves:
        cumulative += w["groups"]
        edge = budget * cumulative // total
        remaining.append(edge - previous)
        previous = edge
    return remaining


def attribution(software, p2, p3, control, sampled_lanes, mhz, sustained_gbs):
    """Bridge the fused B1 schedule to a split FP32 producer/selector experiment."""
    b1 = software["B1"]
    visible = p2["score_elements"]
    require(visible == software["diagnostics"]["visible_scores"] and
            p2["no_overlap"] and not p3["no_overlap"], "Mismatched attribution cases")
    # Replace only the serialized scan service. Keep launch, all admissions, publication
    # gates, the measured persistent map/consumer, barriers, tail and warm-cache residual.
    common = p2["calibrated_release"] - p2["scan_sum"]
    tail = p2["calibrated_release"] - p2["calibrated_last_output"]
    first = p2["calibrated_first_grant"]
    native_score = round(mhz * control["score_us"] * visible / control["scores"])
    # Dense scan replay includes the score load and the candidate filter. Long contexts
    # also need a sampled read and the separately calibrated threshold and finalizer.
    per_lane = mhz * control["select_us"] / control["scores"]
    selector = round(per_lane * (visible + sampled_lanes))
    selector += software["index_breakdown"]["standalone_selection"]
    write = ceil(4 * visible * mhz / (1000 * sustained_gbs))
    require(native_score > b1["first_qk_offset"] and p2["score_sum"] >= first
            and write > 0 and selector > 0, "Invalid ablation service")

    def serial(work, offset):
        return timeline(b1["prepare"], common + work, common + work - tail, offset)

    # The matched fused path uses a single grid service budget apportioned over
    # 25 non-overlapping producer waves. Remove the dedicated scanner admission
    # time from software-only paths. Each wave still obeys the same consumer gate.
    admission = sum(w["begin"] - w["origin"] for w in p2["waves"])
    dispatch = p2["launch_credit"]
    # B1's index service already includes metadata, exposed grid starts and exits.
    matched = serial(b1["index"] - admission - dispatch, b1["first_qk_offset"])
    split = serial(native_score + write + selector - admission,
                   dispatch + b1["first_qk_offset"])
    p1 = serial(p2["score_sum"] + write + selector, first)
    arms = dict(B0=software["B0"], B1=b1, B1_matched=matched, B1_split=split,
                P1=p1, P2=replay_arm(p2, b1["prepare"]), P3=replay_arm(p3, b1["prepare"]))
    steps = [("software", "B0", "B1"), ("schedule_and_consumer", "B1", "B1_matched"),
             ("scoring_net", "B1_matched", "P1"), ("selection", "P1", "P2"),
             ("overlap", "P2", "P3"), ("expose_scores", "B1_matched", "B1_split"),
             ("scoring_only", "B1_split", "P1")]
    effects = {}
    for name, start, end in steps:
        a, b = arms[start], arms[end]
        effects[name] = dict(start=start, end=end, ratio=ratios(a, b),
                             saved={key: a[key] - b[key] for key in SPANS})
    for key in SPANS:
        bridge = sum(effects[n]["saved"][key] for n in
                     ("schedule_and_consumer", "scoring_net", "selection", "overlap"))
        require(bridge == b1[key] - arms["P3"][key], "Nonconserving attribution")
    # Expose each matched gate. The partial tile wave receives a proportional
    # share of software grid service. This extrapolates steady-state throughput.
    waves = p2["waves"]
    ledger = []
    for w, fused, native, materialize, select in zip(
            waves, distribute(b1["index"], waves), distribute(native_score, waves),
            distribute(write, waves), distribute(selector, waves), strict=True):
        setup = w["begin"] - w["origin"]
        scan = w["scan_end"] - w["begin"]
        score = w["score_end"] - w["begin"]
        rest = w["calibrated_release"] - w["calibrated_origin"] - scan - setup
        launch = dispatch if w["wave"] == 1 else 0
        ledger.append(dict(wave=w["wave"], shared_after_producer=rest,
                           B1_matched=fused + rest,
                           B1_split=launch + native + materialize + select + rest,
                           P1=launch + setup + score + materialize + select + rest,
                           P2=launch + setup + scan + rest))
    for name in ("B1_matched", "B1_split", "P1", "P2"):
        require(sum(w[name] for w in ledger) == arms[name]["index_to_output"],
                "Matched wave ledger does not close")
    # Write-through and fully exposed service are two schedules for one score buffer.
    # This interval varies P1 only. The headline never depends on this counterfactual.
    stress = {}
    for tag, duration in {
        "write_hidden": max(p2["score_sum"], write) + selector,
        "half_selector": p2["score_sum"] + write + round(selector / 2),
        "double_selector": p2["score_sum"] + write + 2*selector,
    }.items():
        alt = serial(duration, first)
        stress[tag] = dict(P1=alt, scoring_net=ratios(matched, alt), selection=ratios(alt, arms["P2"]))
    return dict(arms=arms, effects=effects, p1_stress=stress, waves=ledger,
                charges=dict(scoring=p2["score_sum"], native_scoring=native_score,
                             score_write=write, software_selection=selector, sampled_lanes=sampled_lanes,
                             write_bytes=4 * visible, common_after_scan=common, admissions=admission,
                             score_source_k=128 if control["stage"] == "resident" else 512))


def critical_path(data, scan_scale=1.0, consumer_scale=1.0):
    """Fixed-trajectory sensitivity. Recompute every wave maximum and retain the drain."""
    require(all(isfinite(x) and x > 0 for x in (scan_scale, consumer_scale)), "Invalid service factor")
    elapsed = data["launch_credit"]
    mixed_scan_later = 0
    for w in data["waves"]:
        origin = w["calibrated_origin"]
        scan = consumer = 0
        if w["scans"]:
            setup = w["begin"] - w["origin"]
            scan = setup + round((w["calibrated_scan_end"] - origin - setup) * scan_scale)
        if w["consumers"]:
            delay = w["consumer_begin"] - w["origin"]
            consumer = delay + round((w["calibrated_consumer_end"] - origin - delay) * consumer_scale)
        mixed_scan_later += bool(w["scans"] and w["consumers"] and scan > consumer)
        elapsed += max(scan, consumer) + w["barrier"]
    return elapsed, mixed_scan_later


def break_even(data, limit, parameter):
    """First multiplier where complete graph latency reaches B1 with shared prep removed."""
    require(parameter in ("scan_scale", "consumer_scale"), "Unknown service")
    def cost(factor):
        return critical_path(data, **{parameter: factor})[0]
    if cost(1e-9) >= limit:
        return None
    lo, hi = 0., 1.
    while cost(hi) < limit:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        if cost(mid) >= limit:
            hi = mid
        else:
            lo = mid
    return hi


def sensitivity(baseline, p3, traffic, repeat, diagnostics):
    b1, prep = baseline["B1"], baseline["B1"]["prepare"]
    release = p3["calibrated_release"]
    require(critical_path(p3)[0] == release, "Nominal epoch reconstruction failed")
    headline = replay_arm(p3, prep)
    contexts = {name: ratios(arm, headline) for name, arm in baseline["alternatives"].items()}
    n = baseline["native"]
    contexts["native_B1"] = dict(complete=n["B1"] / headline["complete"])
    if "B1_index_to_output" in n:
        contexts["native_B1"]["index_to_output"] = n["B1_index_to_output"] / release
    contexts["native_API"] = dict(complete=n["complete"] / headline["complete"],
                                  index_to_output=n["index_to_output"] / release)
    contexts["stock_model"] = ratios(baseline["B0"], headline)
    cases = {}
    for label, scan, consumer in (("slow_scan", 1.25, 1), ("half_scan_rate", 2, 1),
                                  ("slow_consumer", 1, 1.25), ("fast_scan", 0.8, 1),
                                  ("consumer_repeat", 1, repeat["repeat_ms"]/repeat["calibration_ms"]),
                                  ("schedule", 1, repeat["schedule_ms"]/repeat["calibration_ms"])):
        duration, late = critical_path(p3, scan, consumer)
        cases[label] = dict(complete=duration+prep, ratio=b1["complete"]/(duration+prep),
                            scan_later=late, scan_scale=scan, consumer_scale=consumer)
    for name, value in traffic.items():
        if isinstance(value, dict) and "index_to_output" in value:
            t = value["index_to_output"] + prep
            cases[name] = dict(complete=t, ratio=b1["complete"]/t, scan_later=value["mixed_scan_later"])
    # Combined adverse screen. Preserve the actual optimized board comparator.
    adverse = critical_path(p3, 1.25, 1.25)[0] + prep
    cases["both_slow"] = dict(complete=adverse, ratio=b1["complete"]/adverse,
                              native_ratio=n["B1"]/adverse)
    shared = diagnostics["dispatch_only_floors"]["shared_floor_excess_over_p3"]
    cases["shared_dispatch_floor"] = dict(complete=headline["complete"] + shared,
                                          ratio=b1["complete"]/(headline["complete"] + shared))
    thresholds = {name: break_even(p3, b1["index_to_output"], name)
                  for name in ("scan_scale", "consumer_scale")}
    # Exact threshold on the transferred nominal consumer envelope. Compare
    # each mixed wave with its scanner while preserving the last partial wave.
    crossings = [(w["scan_end"] - w["consumer_begin"]) /
                 (w["nominal_consumer_end"] - w["consumer_begin"])
                 for w in p3["waves"] if w["scans"] and w["consumers"]]
    thresholds["mixed_consumer_crossing"] = dict(first=min(crossings), median=median(crossings),
                                                   last=max(crossings))
    thresholds["extra_cycles"] = b1["complete"] - headline["complete"]
    thresholds["native_B1_extra_cycles"] = n["B1"] - headline["complete"]
    for case in cases.values():
        case["native_ratio"] = n["B1"] / case["complete"]
    return dict(denominators=contexts, service=cases, break_even=thresholds)
