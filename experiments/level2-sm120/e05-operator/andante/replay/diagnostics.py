"""Reconcile a full matched P2/P3 pair and bound shared tensor dispatch."""
import argparse
import json
from pathlib import Path

if __package__:
    from .check import verify
else:
    from check import verify


def ratio(x, y):
    return x / y if y else None


def cache(c):
    n = c["hit"] + c["merge"] + c["forward"]
    return dict(accepted=n, retry_attempts=c["retry"], hit_fraction=ratio(c["hit"], n),
                merge_fraction=ratio(c["merge"], n), forwarded=c["forward"])


def dispatch(w, h):
    """Per-wave resource floors from placement and tensor shapes alone."""
    # Per row, 64 heads attend to 640 entries. 512 QK and 64 rotary XV
    # dimensions use K16. The other 448 XV dimensions use K32.
    bf16 = 64 * 640 * (512 + 64) // (16 * 8 * 16)
    fp8 = 64 * 640 * 448 // (16 * 8 * 32)
    attention = 8 * (32 * bf16 + 16 * fp8) // 4
    independent = shared = groups = 0
    for j in range(max(w["scans"], w["consumers"])):
        scan = 0
        if j < w["scans"]:
            pair = 85 * (w["wave"] - 1) + j // 2
            final_position = h - 1024 + 16 * (pair // 32) + 8 * (j % 2) + 7
            visible = (final_position + 1) // 4
            count = (visible + 15) // 16
            groups += count
            scan = 512 * count
        consume = attention if j < w["consumers"] else 0
        independent = max(independent, scan, consume)
        shared = max(shared, scan + consume)
    assert groups == w["groups"]
    return independent, shared


def summarize(d):
    """Charge the trailing grid release only on the event-completion boundary."""
    verify(d)
    assert len(d["waves"]) == 26 and not d["peer_feedback"]
    waves = d["waves"]
    last = d["calibrated_last_output"]
    release = d["calibrated_release"]
    overlap = 0
    for w in waves:
        if w["scans"] and w["consumers"]:
            # Translate CTA starts into the corrected epoch, keeping the P2 gate.
            start = max(w["begin"], w["consumer_begin"]) - w["origin"] + w["calibrated_origin"]
            end = min(w["calibrated_scan_end"], w["calibrated_consumer_end"])
            overlap += max(0, end - start)
    controls = release - d["scan_sum"] - d["calibrated_consumer_sum"] + overlap
    assert controls == (5501 + (25 if d.get("no_overlap") else 24) * 1337
                        + (24 if d.get("no_overlap") else 0)
                        + d["barrier_sum"])
    scan = d["scan_sm_cycles"]
    queues = {}
    for name in ("fifo", "pending"):
        queues[name] = dict(peak=d["peak_" + name],
                            mean=ratio(d[name + "_entry_cycles"], scan)
                            if name + "_entry_cycles" in d else None,
                            full_fraction=ratio(d[name + "_full_sm_cycles"], scan)
                            if name + "_full_sm_cycles" in d else None)
    return dict(
        index_to_output=release, index_to_last_store=last, retirement_tail=release-last,
        first_qk_to_output=last - d["calibrated_first_grant"],
        raw_index_to_output=d["release"], raw_index_to_last_store=d["last_output"],
        raw_first_qk_to_output=d["last_output"] - d["first_grant"], scan=d["scan_sum"],
        consumer=d["calibrated_consumer_sum"], controls=controls, overlap=overlap,
        fill=waves[0]["calibrated_release"] - waves[0]["calibrated_origin"],
        drain=last - waves[-1]["calibrated_origin"],
        consumer_delta=d["calibrated_consumer_sum"] - d["nominal_consumer_sum"],
        consumer_extension_sm_cycles=d["consumer_stall_sum"] - d["control_stall_sum"],
        k64_busy_during_scan=ratio(4 * d["grants"], scan),
        k64_busy_whole_interval=ratio(4 * d["grants"], 170 * d["release"]),
        attention_dispatch_lower_fraction=ratio(110080 * d["maps"], d["attention_sm_cycles"]),
        scan_overlap_fraction=ratio(d["overlap_sm_cycles"], scan),
        staging_service=1 - d["misses"] / d["checks"],
        staging_during_attention=ratio(d["attention_checks"] - d["attention_misses"],
                                       d["attention_checks"]),
        queue=queues, blocked_replies=d.get("blocked_replies"),
        dram_read_bytes=32*d["dram_reads"], dram_write_bytes=32*d["dram_writes"],
        control_read_bytes=32*d["control_dram_reads"], control_write_bytes=32*d["control_dram_writes"],
        sectors={field: cache(d[field]) for field in ("key", "kv", "control_kv")})


def analyze(p2, p3):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for validation")
    assert p2["no_overlap"] and not p3.get("no_overlap", False)
    assert not p2.get("disjoint_key") and not p3.get("disjoint_key")
    assert p2["slots"] == p3.get("slots", 6)
    for k in ("H", "consumer_ms", "clock_scale", "launch_credit", "latency", "efficiency",
              "panels", "registers", "allocation", "rows", "sms", "groups", "grants", "ranks",
              "key_useful_bytes", "id_bytes", "maps", "passes", "first_grant", "barrier_sum"):
        assert p2[k] == p3[k], k
    for field in ("key", "setup", "ids", "kv", "attention_other", "attention_stores"):
        assert cache(p2[field])["accepted"] == cache(p3[field])["accepted"], field
    a, b = summarize(p2), summarize(p3)
    assert a["overlap"] == 0
    assert p2["waves"][0]["scan_end"] == p3["waves"][0]["scan_end"]
    attribution = dict(overlap=b["overlap"], scan_change=a["scan"] - b["scan"],
                       consumer_change=a["consumer"] - b["consumer"],
                       control_change=a["controls"] - b["controls"])
    saved = a["index_to_output"] - b["index_to_output"]
    assert saved == sum(attribution.values())
    floors = dict(independent=0, shared=0, shared_floor_excess_over_p3=0)
    mixed = dict(scan_later=0, consumer_later=0, equal=0)
    for v, w in zip(p2["waves"], p3["waves"]):
        assert v["barrier"] == w["barrier"]
        independent, shared = dispatch(w, p3["H"])
        active = max(w["calibrated_scan_end"], w["calibrated_consumer_end"]) - w["calibrated_origin"]
        assert independent <= active
        floors["independent"] += independent
        floors["shared"] += shared
        floors["shared_floor_excess_over_p3"] += max(0, shared - active)
        if w["scans"] and w["consumers"]:
            delta = w["calibrated_scan_end"] - w["calibrated_consumer_end"]
            mixed["scan_later" if delta > 0 else "consumer_later" if delta < 0 else "equal"] += 1
    return dict(context=p3["H"], unit="core cycles unless dimensioned", p2=a, p3=b,
                saved_cycles=saved, saved_breakdown=attribution, p3_mixed_waves=mixed,
                dispatch_only_floors=floors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("p2", type=Path)
    cli.add_argument("p3", type=Path)
    args = cli.parse_args()
    print(json.dumps(analyze(json.loads(args.p2.read_text()), json.loads(args.p3.read_text())),
                     indent=2, allow_nan=False))
