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
    raw = calibrated = 5501
    mixed = adjusted = 0
    for w, step in enumerate(waves):
        readers = min(170, max(0, 4096 - 170*w))
        consumers = min(170, max(0, 4096 - 170*(w-1))) if w else 0
        assert (step["scans"], step["consumers"]) == (readers, consumers)
        assert step["origin"] == raw and step["calibrated_origin"] == calibrated
        assert step["begin"] == raw + (1337 if readers else 0)
        assert step["consumer_begin"] == (raw if consumers > readers else step["begin"])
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
    if len(waves) == 26:
        assert data["last_output"] == raw - waves[-1]["barrier"]
        assert data["calibrated_last_output"] == calibrated - waves[-1]["barrier"]
        assert data["consumers"] == data["scans"] == 4096
        assert data["maps"] == 32768 and data["passes"] == 65536
        assert data["id_elements"] == 32768 * 512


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
        n = len(dense["waves"])
        assert dense["waves"] == data["waves"][:n]
        if n == len(data["waves"]):
            assert dense == data
    print("Replay accounting passed")


if __name__ == "__main__":
    main()
