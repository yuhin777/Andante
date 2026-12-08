"""Verify replay accounting and optionally compare against a dense prefix."""
import argparse
import json
from pathlib import Path


def verify(data):
    if not __debug__:
        raise RuntimeError("Run this check with assertions enabled")
    waves = data["waves"]
    if data.get("disjoint_key"):
        assert not data["key"]["hit"] and not data["key"]["merge"]
        assert data["key"]["forward"] == data["wave_unique_key_sectors"]
        assert data["paired_double_forward"] == data["paired_sectors"]
    assert 1 <= len(waves) <= 26
    no_overlap = data.get("no_overlap", False)
    measured = "score_sum" in data
    raw = calibrated = 5501
    mixed = adjusted = 0
    for w, step in enumerate(waves):
        readers = min(170, max(0, 4096 - 170*w))
        consumers = min(170, max(0, 4096 - 170*(w-1))) if w else 0
        assert (step["scans"], step["consumers"]) == (readers, consumers)
        assert step["origin"] == raw and step["calibrated_origin"] == calibrated
        assert step["begin"] == raw + (1337 if readers else 0)
        if no_overlap and readers and consumers:
            assert step["consumer_begin"] == step["scan_end"] + 1
            assert step["control_origin"] >= step["consumer_begin"]
        else:
            assert step["consumer_begin"] == (raw if consumers > readers else step["begin"])
        if no_overlap:
            assert step["overlap_cycles"] == step["overlap_sm_cycles"] == 0
            assert step["attention_checks"] == step["attention_misses"] == 0
        if measured:
            assert step["begin"] <= step["score_end"] <= step["scan_end"]
            assert (step["score_end"] > step["begin"]) == bool(readers)
            for queue, capacity in (("fifo", 8), ("pending", 204)):
                full = step[queue + "_full_sm_cycles"]
                integral = step[queue + "_entry_cycles"]
                assert full * capacity <= integral <= step["scan_sm_cycles"] * capacity
            assert step["blocked_replies"] <= step["scan_sm_cycles"]
        assert step["calibrated_scan_end"] - calibrated == step["scan_end"] - raw
        assert step["calibrated_consumer_end"] - calibrated <= step["consumer_end"] - raw
        assert step["attention_first_misses"] <= step["attention_first_checks"]
        assert step["attention_first_misses"] <= step["attention_misses"] <= step["misses"]
        assert step["attention_checks"] - step["attention_misses"] <= step["groups"]
        assert step["attention_overlap_sm_cycles"] <= step["overlap_sm_cycles"]
        assert step["overlap_sm_cycles"] <= min(step["scan_sm_cycles"], step["consumer_sm_cycles"])
        if readers and consumers:
            mixed += max(0, step["scan_end"] - step["consumer_end"])
            adjusted += max(0, step["calibrated_scan_end"] - step["calibrated_consumer_end"])
        raw = max(step["scan_end"], step["consumer_end"]) + step["barrier"]
        calibrated = max(step["calibrated_scan_end"], step["calibrated_consumer_end"]) + step["barrier"]
        assert step["release"] == raw and step["calibrated_release"] == calibrated
    assert data["release"] == raw and data["calibrated_release"] == calibrated
    assert data["scan_overrun"] == mixed and data["calibrated_scan_overrun"] == adjusted
    assert data["checks"] - data["misses"] == data["first_checks"] == data["groups"]
    assert data["grants"] == data["results"] == data["groups"] * 128
    assert data["scan_sum"] == data["overlap_cycles"] + data["exposed_scan_cycles"]
    assert data["consumer_sum"] == data["overlap_cycles"] + data["exposed_consumer_cycles"]
    for key in ("hit", "merge", "forward"):
        assert data["key"][key] == sum(s["key_" + key] for s in waves)
    if measured:
        assert waves[0]["begin"] <= data["first_grant"] <= waves[0]["score_end"]
        assert data["calibrated_first_grant"] == data["first_grant"]
        assert 4 <= data["slots"] <= 6
        assert data["score_sum"] == sum(s["score_end"] - s["begin"] for s in waves)
        assert data["native_k64_grants"] == 0
        assert data["k64_dispatch_sm_cycles"] == 4*data["grants"] <= data["scan_sm_cycles"]
        assert data["attention_dispatch_floor_sm_cycles"] == 110080*data["maps"]
        for field in ("fifo_entry_cycles", "pending_entry_cycles", "fifo_full_sm_cycles",
                      "pending_full_sm_cycles", "blocked_replies"):
            assert data[field] == sum(s[field] for s in waves)
        assert data["dram_reads"] == sum(data[k]["forward"] for k in
                                         ("key", "setup", "kv", "attention_other"))
        assert data["control_dram_reads"] == sum(data[k]["forward"] for k in
                                                 ("control_kv", "control_attention_other"))
        if no_overlap:
            assert data["overlap_cycles"] == data["overlap_sm_cycles"] == 0
            wait = sum(int(bool(s["scans"] and s["consumers"])) for s in waves)
            overhead = 5501 + 1337*min(25, len(waves)) + data["barrier_sum"] + wait
            assert data["release"] == overhead + data["scan_sum"] + data["consumer_sum"]
            assert data["calibrated_release"] == (overhead + data["scan_sum"]
                                                   + data["calibrated_consumer_sum"])
    if len(waves) == 26:
        if measured:
            assert data["score_elements"] == 32*sum((data["H"]-i)//4 for i in range(1024))
        assert data["last_output"] == raw - waves[-1]["barrier"]
        assert data["calibrated_last_output"] == calibrated - waves[-1]["barrier"]
        assert data["consumers"] == data["scans"] == 4096
        assert data["maps"] == 32768 and data["passes"] == 65536
        assert data["id_elements"] == 32768 * 512


def verify_pair(p2, p3):
    """Compare work, timing and traffic that must stay fixed across schedules."""
    if not __debug__:
        raise RuntimeError("Enable Python assertions for validation")
    assert p2["no_overlap"] and not p3.get("no_overlap", False)
    assert not p2.get("disjoint_key") and not p3.get("disjoint_key")
    assert p2["slots"] == p3.get("slots", 6)
    for k in ("H", "consumer_ms", "clock_scale", "launch_credit", "latency", "efficiency",
              "panels", "registers", "allocation", "rows", "sms", "groups", "grants", "ranks",
              "key_useful_bytes", "id_bytes", "maps", "passes", "first_grant", "barrier_sum"):
        assert p2[k] == p3[k], k

    def accepted(cache):
        return cache["hit"] + cache["merge"] + cache["forward"]

    for field in ("key", "setup", "ids", "kv", "attention_other", "attention_stores"):
        assert accepted(p2[field]) == accepted(p3[field]), field
    assert p2["waves"][0]["scan_end"] == p3["waves"][0]["scan_end"]
    assert [w["barrier"] for w in p2["waves"]] == [w["barrier"] for w in p3["waves"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--dense", type=Path)
    args = parser.parse_args()
    data = json.loads(args.replay.read_text())
    verify(data)
    if args.dense:
        dense = json.loads(args.dense.read_text())
        verify(dense)
        assert bool(data.get("disjoint_key")) == bool(dense.get("disjoint_key"))
        assert data.get("no_overlap", False) == dense.get("no_overlap", False)
        assert data.get("slots", 6) == dense.get("slots", 6)
        n = len(dense["waves"])
        assert dense["waves"] == data["waves"][:n]
        if n == len(data["waves"]):
            assert dense == data
    print("Replay accounting passed")


if __name__ == "__main__":
    main()
