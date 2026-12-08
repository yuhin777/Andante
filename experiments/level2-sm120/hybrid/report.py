"""Render local paper tables and vector figures from validated run records."""

import argparse
import csv
from html import escape
from math import ceil
from pathlib import Path

import paper
from replay import read

CONTEXTS = ("128", "256", "512")
SPANS = ("complete", "index_to_output", "sparse", "final_write")
STAGES = ("e04-validation", "e05-operator", "e06-ablations", "e07-design-space", "e08-sensitivity")


def fmt(x):
    if x is None:
        return "—"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def table(directory, name, headers, rows):
    rows = list(rows)
    if not all(len(r) == len(headers) for r in rows):
        raise ValueError(f"Invalid columns in {name}")
    with (directory / (name + ".csv")).open("w", newline="") as f:
        csv.writer(f).writerows([headers, *rows])
    lines = [headers, ["---"]*len(headers), *rows]
    body = "\n".join("| " + " | ".join(map(fmt, line)) + " |" for line in lines)
    return "### " + paper.CAPTIONS[name] + "\n\n" + body


def chart(path, title, subtitle, series, unit):
    """Three panels, shared linear scale and direct values."""
    width = 960
    height = 125 + len(series)*55
    limit = max(v for _, _, values in series for v in values)
    step = max(1, ceil(limit/4)) if unit == "ms" else 0.5
    top = ceil(limit/step)*step
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" role="img">',
           f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="Helvetica, Arial, sans-serif" fill="#18283b">']

    def text(x, y, value, size=14, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{escape(value)}</text>')

    text(20, 30, title, 22, 700)
    text(20, 54, subtitle, 14)
    for j, k in enumerate(CONTEXTS):
        x = 210+250*j
        text(x, 89, k+"K", 17, 700)
        for i in range(round(top/step)+1):
            pos = x+188*i*step/top
            svg.append(f'<path d="M{pos:.2f},101 V{height-21}" stroke="#e1e7ed"/>')
        if unit != "ms":
            pos = x+188/top
            svg.append(f'<path d="M{pos:.2f},101 V{height-21}" stroke="#253e57" stroke-dasharray="4 4"/>')
        for i, (label, color, data) in enumerate(series):
            y = 112 + i*55
            length = 188*data[j]/top
            if j == 0:
                text(20, y+18, label, 15, 600)
            svg.append(f'<rect x="{x}" y="{y}" width="{length:.2f}" height="25" rx="2" fill="{color}"/>')
            text(round(x+length+5), y+18, f"{data[j]:.2f}", 13, 600)
    path.write_text("\n".join([*svg, "</g></svg>"])+"\n")


def generate(paths):
    e4, e5, e6, e7, e8 = paths
    v, op, abl, design, sens = (read(d / "summary.json") for d in paths)
    sw = read(e4 / "software.json")["cases"]
    bounds = read(e4 / "bounds.json")["results"]
    clocks = read(e5 / "record.json")["cycles_per_ms"]
    validation = v["validation"]
    stages = [[] for _ in paths]

    def add(stage, *items):
        stages[stage-4].extend(items)

    def ms(cycles):
        return cycles / clocks

    def diag(k):
        return sw[k]["diagnostics"]

    def joint(k):
        return design[k]["joint"]

    def p3(k):
        return joint(k)["p3"]

    def series(fn):
        return [fn(k) for k in CONTEXTS]

    chart(e5 / "latency.svg", "Complete CSA latency  /  ms",
          "RTX 5090 events and hybrid model predictions. Lower is better. Common graph-completion boundary.",
          [("B0 measured API", "#96a4b7", series(lambda k: ms(op[k]["native"]["complete"]))),
           ("B0 model", "#607690", series(lambda k: ms(op[k]["B0"]["complete"]))),
           ("B1 measured", "#8eaece", series(lambda k: ms(op[k]["native"]["B1"]))),
           ("B1 model", "#31568d", series(lambda k: ms(op[k]["B1"]["complete"]))),
           ("P3 model", "#047668", series(lambda k: ms(op[k]["P3"]["complete"])))], "ms")
    chart(e5 / "sensitivity.svg", "B1 / P3  ·  complete latency ratio",
          "Dashed line marks parity. Last three rows use measured B1. Pressure comes from a 512K probe.",
          [("Main model", "#047668", series(lambda k: op[k]["speedup"]["complete"])),
           ("Measured B1", "#31568d", series(lambda k: sens[k]["denominators"]["native_B1"]["complete"])),
           ("Both services +25%", "#677a91", series(lambda k: sens[k]["service"]["both_slow"]["native_ratio"])),
           ("Full framed pressure", "#bb5c2b",
            series(lambda k: sens[k]["service"]["framed" if k == "512" else "framed_unscaled"]["native_ratio"]))],
          "ratio")
    add(4, "## E4 · Identity, validation and error attribution",
        "All comparisons are retrospective. Each case has 32 requests, 1,024 queries per request, "
        "64 heads, a causal local window of 128 and 512 selected compressed entries. The seed is 713. "
        "The independent ID and mapping checks cover every query. The cache update check relies on the recorded "
        "native sweep. BF16 hashes and the stock explicit FP32 LSE bit patterns agree across software paths. "
        "The dense oracle checks BF16 numerics. No independent dense Q1024 LSE tensor is available.",
        table(e4, "functional", ["K", "Causal scores", "IDs", "Slots", "New selected", "EXACT", "Max rel. RMS"],
              ((k, *(v["functional"]["contexts"][k][key] for key in
                     ("causal_scores", "selected_ids", "translated_slots", "selected_incoming",
                      "fallback_rows", "max_relative_rms"))) for k in CONTEXTS)),
        "B0 service rates use Q2048 only. The instruction anchors use short launches. Q1024 graphs are reserved "
        "for scoring predictions. B1 transfers a paired frozen-ID consumer delta from the other two contexts. "
        "The chosen optimization was known before this retrospective check. Complete uses an uninstrumented "
        "graph. Index-to-output uses the matching interval inside the marked graph.",
        table(e4, "validation", ["Control", "Interval", "MAPE %", "Max abs. %", "Within 10%"],
              ((name, key, validation[name]["mape_pct"][key], validation[name]["max_abs_error_pct"][key],
                validation[name]["max_abs_error_pct"][key] <= 10)
               for name in ("fresh", "archive", "B1") for key in validation[name]["gates"])),
        ("Marked B1 intervals are validated independently." if validation["B1_marked_available"] else
         "The B1 campaign measured complete graphs only. The index-to-output gate applies to B0. The B1 proxy "
         "adds the paired isolated consumer delta to the measured B0 interval and carries no validation weight."),
        table(e4, "errors", ["K", "Control", "Interval", "Native µs", "Model µs", "Error µs", "Abs. µs", "Error %"],
              ((k, name, key, *(r[col].get(key) for col in ("native_median_us", "predicted_us",
                                                            "signed_error_us", "absolute_error_us", "signed_error_pct")))
               for k in CONTEXTS for name in ("fresh", "archive", "B1", "index_profile", "consumer_validation")
               for r in [diag(k)[name]] for key in r["predicted_us"])),
        "The fresh and archive rows use two pre-existing board campaigns. The index profile apportions "
        "marked time by exposed grid gaps. Fused scoring and selection cannot be separated from this profile. "
        "Resident runs have no standalone selection. A large percentage on a very short mapping stage has "
        "limited impact on total latency. Signed errors above use model minus native.",
        table(e4, "cancellation", ["K", "Native limit", "Model limit", "B0 gross µs", "B0 net µs",
                                   "B0 cancelled µs", "Index cancelled µs", "B1 cancelled µs", "B1 proxy µs"],
              ((k, d["fresh"]["native_median_bottleneck"], d["fresh"]["predicted_bottleneck"],
                *(d["fresh"]["cancellation"][n] for n in ("sum_absolute_us", "net_us", "cancelled_us")),
                d["index_profile"]["cancellation"]["cancelled_us"],
                d["B1_component_cancellation"]["cancelled_us"], d["b1_index_proxy_us"])
               for k in CONTEXTS for d in [diag(k)])),
        "Cancellation is half the difference between the sum of absolute stage errors and the absolute net error. "
        "Medians of separately timed components need not add to the uninstrumented graph median. B1 uses the "
        "shared preparation and index plus the independently checked tuned consumer.",
        table(e4, "scaling", ["Control", "Interval", "Step", "Native", "Model", "Error %"],
              ((name, span, pair, r["native"], r["model"], r["signed_error_pct"])
               for name in ("fresh", "archive", "B1") for span, rows in validation[name]["adjacent_context_ratios"].items()
               for pair, r in zip(("128→256", "256→512"), rows, strict=True))),
        table(e4, "transfer", ["Seed 1009", "Index %", "Map %", "Attention %", "Index to output %", "EXACT assumed empty"],
              ((key, *(r["signed_error_pct"][n] for n in ("index", "count_and_map", "attention", "index_to_output")),
                r["assumed_empty_exact"]) for key, r in validation["seed_1009_transfer"].items())),
        "This transfer uses unchanged primary rates after preparation. Missing queue observations limit the "
        "long-context transfer check. The optional map interpolation reuses these controls and is excluded from it.")
    if "unified_anchors" in v["anchors"]:
        add(4, "The unified runtime reproduced the archived first-QK, store-acknowledgment and attention-wave "
            "anchors on the six-grid resident prefix and the two independent attention launches. "
            "The raw outputs passed the prefix numeric gates.")
    if "paired" in v["anchors"]:
        pilot = v["anchors"]["paired"]
        add(4, f"The two-CTA marked replay matched {pilot['exact_ids']:,} IDs and {pilot['exact_slots']:,} physical "
            f"slots. Of {pilot['bf16_elements']:,} BF16 elements, {pilot['bf16_unequal']} differed in bits and "
            f"{pilot['bf16_outside']} exceeded tolerance. Maximum absolute FP32 LSE error was "
            f"{pilot['lse_max_abs']:.3g}. Both independent scans completed before drain. This checks "
            "the two-row path only.")
    raw = v["raw_calibration"]
    add(4, f"The independent 13-sample copy control gives {raw['dram_copy_gbs']:.3f} GB/s. "
        f"At the configured 16-channel rate this is {100*raw['dram_copy_gbs']/(16*32*13.801/4):.2f}% "
        "of theoretical peak. Independent attention probe medians are " +
        " and ".join(f"{r['baseline']['native_us']:.3f} µs at Q{r['key'].split('/')[-1]}"
                     for r in raw["prefixes"]) + ". The analytical bound uses these native controls. "
        "The headline CSA model uses checked instruction-wave intervals.")
    add(5, "## E5 · Full operator and timing boundaries",
        "![Complete latency by context](latency.svg)",
        table(e5, "operator", ["K", "Interval", "B0 ms", "B1 ms", "P2 raw ms", "P2 ms", "P3 raw ms",
                               "P3 ms", "B1/P3 ×"],
              ((k, span, ms(o["B0"][span]), ms(o["B1"][span]), ms(o["raw"]["P2"][span]),
                ms(abl[k]["arms"]["P2"][span]), ms(o["raw"]["P3"][span]), ms(o["P3"][span]),
                o["speedup"][span]) for k, o in op.items() for span in SPANS)),
        "Complete includes preparation through retirement. Index-to-output starts at the index launch and "
        "uses the same retirement. Sparse runs from first QK to final store. Final write starts at preparation "
        "and stops at that store. Both store-based edges are estimates. Raw retains all replay response extensions "
        "on top of native service. The primary estimate subtracts the isolated consumer extension per CTA before "
        "taking maxima. Equal wall times can hide nonzero corrections off the critical path.",
        table(e5, "native", ["K", "B0 API ms", "B0 marked index→out ms", "B0 explicit LSE ms", "B1 ms", "B1 MAD ms",
                              "B1/P3 ×", "B0/B1 ×"],
              ((k, *(ms(o["native"][n]) for n in ("complete", "index_to_output", "B0", "B1")),
                diag(k)["full"]["mad_ms"]["weights_pair_vec"], o["native"]["B1"]/o["P3"]["complete"],
                o["native"]["B0"]/o["native"]["B1"]) for k, o in op.items())),
        "B1 is the fastest bit-verified complete variant tested. The paired software improvement uses two "
        "explicit-LSE graphs. P3 has no native hardware measurement. Its persistent component includes count, "
        "translation, both head passes, stores and synchronization. P3 pays no second map or native attention charge.",
        table(e5, "service", ["K", "Prep ms", "SW index ms", "Map ms", "B1 attn ms", "Persistent ms", "MAD ms",
                               "Repeat ms", "Repeat error %", "Schedule ms", "SM MHz"],
              ((k, *(ms(o["B1"][n]) for n in ("prepare", "index", "count_and_map", "attention")),
                *(o["persistent"][n] for n in ("calibration_ms", "mad_ms", "repeat_ms", "repeat_error_pct",
                                               "schedule_ms", "sm_mhz_median"))) for k, o in op.items())),
        "The native repeat is a separate execution of the same software. Schedule adds a pointer handoff "
        "without a hardware producer. CUDA event seconds are preserved at the common 2,895 MHz model clock. "
        "The measured SM clocks above illustrate the remaining clock-transfer uncertainty.")
    add(6, "## E6 · Matched schedule and hardware attribution",
        table(e6, "arms", ["K", "Arm", "Complete ms", "Index→out ms", "Sparse ms", "Final write ms"],
              ((k, name, *(ms(r[n]) for n in SPANS)) for k, x in abl.items() for name, r in x["arms"].items())),
        table(e6, "effects", ["K", "Transition", "From", "To", "Saved ms", "Ratio ×", "Sparse saved ms"],
              ((k, name, e["start"], e["end"], ms(e["saved"]["complete"]), e["ratio"]["complete"],
                ms(e["saved"]["sparse"])) for k, x in abl.items() for name, e in x["effects"].items())),
        "The main bridge follows B1 → matched B1 → P1 → P2 → P3. Savings telescope through the complete "
        "and internal boundaries. Matched B1 uses the P2 wave gates, persistent consumer and fused software index "
        "budget. Separate score production exposes a materialized FP32 stream. The split control holds this "
        "stream and software selector fixed to isolate scoring. Its two transitions replace the net scoring "
        "transition. Adding both decompositions would double-count work.",
        table(e6, "materialization", ["K", "Source K", "Native score ms", "P1 score ms", "FP32 GB", "Write ms",
                                      "Selector ms", "Hidden write ×", "Half selector ×", "Double selector ×"],
              ((k, c["score_source_k"], ms(c["native_scoring"]), ms(c["scoring"]), c["write_bytes"]/1e9,
                ms(c["score_write"]), ms(c["software_selection"]),
                *(x["p1_stress"][n]["scoring_net"]["complete"] for n in
                  ("write_hidden", "half_selector", "double_selector")))
               for k, x in abl.items() for c in [x["charges"]])),
        "The final three ratios compare matched B1 with modified P1. E1 uses a single-pass checksum sink. "
        "E2 supplies replay reads and candidate filtering. Sampled reads use the scan rate and separate threshold "
        "and finalizer service. E3 copy throughput prices the exposed write. At 256K the long-path costs scale "
        "from 512K by work. The P1 result is a cost decomposition with an ideal software grid budget, "
        "not a measured kernel or a complete queue simulation. The main comparison excludes P1.",
        table(e6, "software_grouping", ["K", "Whole ms", "Serial 128 ms", "Overlap 128 ms", "Serial 512 ms",
                                         "Overlap 512 ms", "Boundary ties"],
              ((k, *(r["grouping_us"][m]/1000 for m in ("whole", "serial128", "overlap128", "serial512",
                                                        "overlap512")), r["tied_rows"])
               for k, r in v["controls"].items())),
        "The independent E3 grouping controls include real software launches and scheduling overhead. "
        "They test whether smaller software groups alone help. The matched bridge amortizes grid service and "
        "therefore cannot predict native costs for relaunching each wave.")
    mechanisms(add, e7, e8, design, sens, op, bounds, ms, joint, p3)
    finish(paths, stages, op, abl, design, sens, validation, ms)


def mechanisms(add, e7, e8, design, sens, op, bounds, ms, joint, p3):
    add(7, "## E7 · Critical paths and finite resources",
        table(e7, "waves", ["K", "Scan ms", "Consumer ms", "Controls ms", "Overlap ms", "Fill ms", "Drain ms",
                            "Δ consumer ms", "Scan-late", "Consumer-late", "Floor ms", "4 slots ms", "6 slots ms"],
              ((k, *(ms(r[n]) for n in ("scan", "consumer", "controls", "overlap", "fill", "drain", "consumer_delta")),
                w["scan_later"], w["consumer_later"], ms(bounds[k]["resource"]["before_prep_cycles"]+o["B1"]["prepare"]),
                ms(d["slots4"]["index_to_output"]+o["B1"]["prepare"]), ms(o["P3"]["complete"]))
               for k, d in design.items() for o, w, r in [(op[k], joint(k)["p3_mixed_waves"], p3(k))])),
        "The calibrated index interval equals scan plus consumer plus controls less overlap. Fill and drain are "
        "already included. The floor includes common preparation and independent resource constraints. The "
        "partial final group leaves 16 readers, followed by a consumer-only drain. A wave release waits for "
        "both sides. Scan-late and consumer-late count only the 24 mixed waves.",
        table(e7, "pressure", ["K", "Schedule", "K64 active %", "K64 overall %", "Attention floor %", "Overlap %",
                               "FIFO mean", "FIFO peak", "FIFO full %", "Pending mean", "Pending peak",
                               "Pending full %", "Blocked replies", "Staging misses %"],
              ((k, a, *(100*r[n] for n in ("k64_busy_during_scan", "k64_busy_whole_interval",
                                           "attention_dispatch_lower_fraction", "scan_overlap_fraction")),
                *(n for q in ("fifo", "pending") for n in (r["queue"][q]["mean"], r["queue"][q]["peak"],
                                                           100*r["queue"][q]["full_fraction"])),
                r["blocked_replies"], 100*(1-r["staging_service"])) for k in CONTEXTS
               for a in ("p2", "p3") for r in [joint(k)[a]])),
        "Percentages are modeled service fractions. K64 counts occupied dispatch slots including masked lanes. "
        "The attention fraction is the minimum K16/K32 demand over active attention SM-cycles. Queue integrals "
        "and blocked replies use scanner SM-cycles. They cannot be added to elapsed time. Capacity is eight "
        "FIFO entries and 204 pending sectors per reader. Host control tests cover delayed returns and backpressure.",
        table(e7, "memory", ["K", "Schedule", "Stream", "Accepted", "Hit %", "Merge %", "Forwards", "Retries"],
              ((k, a, n, t["accepted"], 100*t["hit_fraction"], 100*t["merge_fraction"], t["forwarded"],
                t["retry_attempts"]) for k in CONTEXTS for a in ("p2", "p3")
               for n, t in joint(k)[a]["sectors"].items())),
        table(e7, "traffic", ["K", "Schedule", "Read GB", "Write GB", "Isolated read GB", "Isolated write GB"],
              ((k, a, *(r[n]/1e9 for n in ("dram_read_bytes", "dram_write_bytes", "control_read_bytes",
                                           "control_write_bytes"))) for k in CONTEXTS
               for a in ("p2", "p3") for r in [joint(k)[a]])),
        "The unit is a 32-byte sector. A merged request joins a pending miss and is excluded from direct hits. "
        "Retries do not change accepted traffic. The isolated cache sees only persistent consumers. Dirty "
        "lines resident at termination are excluded. These are replay counters. No claim about measured "
        "B0 or B1 cache, utilization or instruction counts follows from them.",
        table(e7, "native_pressure", ["512K layout", "Idle ms", "Active ms", "Paired ratio", "Min", "Max",
                                      "Time change ms", "Scan-late"],
              ((n, *(t[k] for k in ("idle_ms", "active_ms", "paired_ratio", "paired_ratio_min", "paired_ratio_max")),
                ms(t["delta_cycles"]), t["mixed_scan_later"]) for n, t in design["512"]["contention"].items()
               if isinstance(t, dict) and "paired_ratio" in t)),
        "The native probe holds mapping and one-panel attention fixed and uses two spare IO warps for "
        "synthetic reads. The framed layout executes a separate scale load per frame. It adds issue and "
        "control work absent from autonomous DMA. The transfer replaces the simulated incremental delay "
        "in mixed waves. It does not charge both penalties. No hardware counter is used to fit this response.")
    corun = read(e7 / "corun.json")
    add(7, table(e7, "corun", ["Working set", "Concurrent", "Cases", "Min median ×", "Max median ×"],
                 ((tier, arm, len(ratios), min(ratios), max(ratios))
                  for tier in ("l2", "dram") for arm in ("compute", "load")
                  for ratios in [[v["slowdown"]["median"] for n, v in corun.items()
                                  if n.startswith(tier) and arm in n]])),
        "The independent warp experiment checks endpoints, simultaneous activity and placement on all SMs. "
        "The observed range is workload dependent. It supplies no fitted parameter.",
        "**Hardware cost.** Reserve 105,216 bytes of private data per SM, excluding metadata, registers and "
        "wire cost. The design needs bounded DMA, four K64 paths, the FP32 reduction pipeline, comparison "
        "and packing logic, queues, fabric arbitration and wave coordination. No native K64 work can issue "
        "during a marked scan. Independent concurrent K16/K32 service can require additional dispatch or "
        "operand paths. Clock closure, area and power are unverified. The shared dispatch floor below is a "
        "necessary-work constraint, not a performance prediction for redesigned hardware.")
    add(8, "## E8 · Robustness and break-even conditions",
        "![Calibration and service stresses](sensitivity.svg)",
        table(e8, "calibration", ["K", "Reference", "Complete ×", "Index→out ×", "Sparse ×"],
              ((k, name, *(r.get(n) for n in SPANS[:3])) for k, x in sens.items()
               for name, r in x["denominators"].items())),
        table(e8, "symmetric", ["K", "Local components ×", "Cross-context components ×", "Main B1, cross P3 ×"],
              ((k, *(x["matched_calibration"][n] for n in ("both_local", "both_cross_context",
                                                          "b1_cross_delta_p3_cross_context")))
               for k, x in sens.items())),
        "Local replaces both consumer budgets with isolated native events. Cross-context replaces each with "
        "service from the other two lengths. The P3 sensitivity rescales the calibrated consumer trajectory "
        "and recomputes wave maxima. A local B1 terminal event proxies the store. The primary B1 transfer "
        "keeps Q2048 common service and only adjusts the tuned component.",
        table(e8, "service_stress", ["K", "Perturbation", "P3 ms", "Model B1 ×", "Measured B1 ×", "Scan-late"],
              ((k, name, ms(r["complete"]), r["ratio"], r["native_ratio"], r.get("scan_later"))
               for k, x in sens.items() for name, r in x["service"].items())),
        "Slow scan or consumer increases duration by 25%. Half scan rate doubles its duration. Fast scan "
        "reduces duration by 20%. The combined case slows both services by 25%. Repeat and schedule replace "
        "the isolated event scale. Unscaled transfers impose the same 512K probe pressure even at shorter "
        "lengths. Volume transfers scale the extra service by replay Key payload divided by the native "
        "probe's 65,536 × 512 × 1,088 bytes. These are stress cases without feedback into arbitration.",
        table(e8, "full_perturbations", ["K", "Replay", "P3 complete ms", "Model B1 ×", "Measured B1 ×",
                                        "DRAM reads GB", "Staging misses %"],
              ((k, name, ms(r["arm"]["complete"]), r["speedup"]["complete"],
                op[k]["native"]["B1"]/r["arm"]["complete"], r["counters"]["dram_read_bytes"]/1e9,
                100*(1-r["counters"]["staging_service"]))
               for k, x in sens.items() for name, r in x["full_replays"].items())),
        "These points rerun the joint cache, finite queues and backpressure. The low-bandwidth case uses "
        "65% of peak DRAM. At 128K the unique-address controls force every Key sector to miss with no "
        "merging, first at calibrated bandwidth and then at 65% of peak. They test the short-context margin.",
        table(e8, "prefixes", ["K", "Prefix", "Two waves ms", "Key hit %", "Key merge %", "DRAM reads GB"],
              ((k, n, ms(r["two_wave_cycles"]), 100*r["key"]["hit_fraction"], 100*r["key"]["merge_fraction"],
                r["dram_read_bytes"]/1e9) for k, x in sens.items() for n, r in x["prefix_only"].items())),
        "Each prefix contains the fill and the first mixed wave only. Dense runs check event skipping. "
        "Disjoint keys disable address sharing. Latency125 multiplies the fixed memory response terms by "
        "1.25. None of these prefixes is extrapolated to a full operator.",
        table(e8, "break_even", ["K", "Scan scale ×", "Consumer scale ×", "Model slack ms", "Native slack ms",
                                 "First switch ×", "Median switch ×", "Last switch ×"],
              ((k, t["scan_scale"], t["consumer_scale"], ms(t["extra_cycles"]), ms(t["native_B1_extra_cycles"]),
                *(t["mixed_consumer_crossing"][key] for key in ("first", "median", "last")))
               for k, x in sens.items() for t in [x["break_even"]])),
        "The first two columns vary one calibrated service at a time until the model reaches complete B1 "
        "latency. Slack is extra elapsed time available before parity. Switches use the nominal consumer "
        "envelope at which each mixed wave changes its critical side. The trajectory is fixed, so these "
        "thresholds do not model feedback from new request timings.")


def finish(paths, stages, op, abl, design, sens, validation, ms):
    record = read(paths[1] / "record.json")
    intro = ["# Evaluating Andante against an optimized RTX 5090 software baseline",
             f"Source `{record['revision']}` · B32 · Q1024 · SM120 · 170 SMs · progress feedback off",
             "## Findings",
             table(paths[1], "headline", ["K", "Measured B1 ms", "Model B1 ms", "Model P3 ms", "B1/P3 ×",
                                          "Measured B1/P3 ×", "Index→out ×", "First QK→store ×"],
                   ((k, ms(o["native"]["B1"]), ms(o["B1"]["complete"]), ms(o["P3"]["complete"]),
                     o["speedup"]["complete"], o["native"]["B1"]/o["P3"]["complete"],
                     o["speedup"]["index_to_output"], o["speedup"]["sparse"]) for k, o in op.items()))]
    err = validation["fresh"]["max_abs_error_pct"]
    repeat = max(abs(x["persistent"]["repeat_error_pct"]) for x in op.values())
    comp = validation["B1"]["max_abs_error_pct"]["complete"]
    stress = sens["128"]["service"]["framed_unscaled"]
    volume = sens["128"]["service"]["framed_by_volume"]
    unique = sens["128"]["full_replays"]["unique_slow"]["arm"]["complete"]
    intro.extend([
        f"**Software credibility.** The largest retrospective B0 errors on the second board are "
        f"{err['complete']:.2f}% for complete latency and {err['index_to_output']:.2f}% after preparation. "
        f"The largest complete B1 error is {comp:.2f}%. The persistent component repeats within {repeat:.2f}%. "
        "Using measured B1 as the external comparator reduces the estimated gain. The measured graph is "
        "never an input to the predicted software latency.",
        "**Attribution.** With software Top-K and a materialized FP32 stream, the net complete-time changes "
        "from matched B1 to P1 are " + ", ".join(
            f"{ms(abl[k]['effects']['scoring_net']['saved']['complete']):+.2f} ms at {k}K"
            for k in CONTEXTS) + ". Negative savings mean a slowdown. Holding the exposed stream fixed "
            "isolates the improvement in the scoring engine. Counting that improvement alone overstates "
            "the value of an architecture that leaves selection in software.",
        "**Where time goes.** " + " ".join(
            f"At {k}K, scans finish later in {design[k]['joint']['p3_mixed_waves']['scan_later']} of "
            f"24 mixed waves and overlap saves {ms(abl[k]['effects']['overlap']['saved']['complete']):.2f} ms."
            for k in CONTEXTS) + " The P1 materialization charge can offset faster scoring. The separate "
            "split control isolates that cost. P2 versus P3 is the direct scheduling comparison.",
        "**Sensitivity to calibration.** Replacing both consumer services with local isolated measurements "
        "gives complete ratios of " + ", ".join(
            f"{sens[k]['matched_calibration']['both_local']:.3f}× at {k}K" for k in CONTEXTS) +
        ". Transferring both consumer costs from the other two lengths gives " + ", ".join(
            f"{sens[k]['matched_calibration']['both_cross_context']:.3f}×" for k in CONTEXTS) +
        " in the same order. This comparison separates asymmetric calibration from the effect of overlap.",
        f"**Where the claim can fail.** At 128K, transferring the entire framed 512K pressure gives "
        f"{stress['ratio']:.3f}× against predicted B1 and {stress['native_ratio']:.3f}× against measured "
        f"B1. Scaling the extra service by payload gives {volume['native_ratio']:.3f}× against the board. "
        f"Removing Key reuse at 65% peak DRAM in a full replay gives {op['128']['native']['B1']/unique:.3f}×. "
        "The unscaled probe moves roughly four times the 128K Key volume through software warps. "
        "Short-context improvement is conditional on the interference model.",
        "**Longer contexts.** The smallest measured-B1 ratios across the fixed-service stresses and "
        "full resource replays are " + ", ".join(
            f"{min([r['native_ratio'] for r in sens[k]['service'].values()] + [op[k]['native']['B1']/r['arm']['complete'] for r in sens[k]['full_replays'].values()]):.3f}× at {k}K"
            for k in ("256", "512")) + ". Only the tested service conditions are covered.",
        "**Scope of the evidence.** The experiments support a hardware-calibrated architecture projection "
        "for these three fixtures. The baseline is retrospective. The joint cache and finite Indexer are "
        "models. Full-batch attention timing uses native traces. Instruction replay covers small prefixes. "
        "A mechanism-level validation would require measured interference on the proposed path or an "
        "independent implementation with comparable queues and service. There is no area, power, RTL or "
        "end-to-end serving result here."])
    for path, content in zip(paths, stages, strict=True):
        (path / "tables.md").write_text("\n\n".join(content)+"\n")
        title = content[0].removeprefix("## ")
        text = [f"# {title}", f"Revision `{record['revision']}`",
                "The input archive, exact invocation, profile and SHA-256 identities are in `record.json`. "
                "All event captures are RTX 5090 measurements. All paper cases use B32, Q1024, 64 heads, "
                "seed 713, Top-512 and 128K, 256K and 512K final lengths. The model uses 170 SMs, 2,895 "
                "core cycles per microsecond and disabled peer feedback. Statistics use recorded medians. "
                "This is retrospective validation.",
                "The stage passed the integrated checks. See `summary.json` for unrounded records and "
                "`tables.md` plus the corresponding CSV files for evidence supporting each table. "
                "The E5 report joins the five stages. Scope and unverified assumptions accompany the claims."]
        (path / "RUN.md").write_text("\n\n".join(text)+"\n")
    report = intro + [item for stage in stages for item in stage]
    paper.render(paths[1], report)
    (paths[1] / "REPORT.md").write_text("\n\n".join(report)+"\n")
    # Individual stage notes should render without cross-directory figure links.
    (paths[4] / "sensitivity.svg").write_bytes((paths[1] / "sensitivity.svg").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    generate([args.out / n for n in STAGES])
