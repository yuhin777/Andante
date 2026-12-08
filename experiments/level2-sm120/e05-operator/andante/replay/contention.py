"""Stress 512K P3 with paired native one-panel traffic probes."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .check import verify
else:
    from check import verify


def transfer(p3, ratio):
    """Replace the mixed-wave consumer extension. Keep the scanner trajectory."""
    assert math.isfinite(ratio) and ratio > 0
    change = 0
    scan_late = 0
    for wave in p3["waves"]:
        if not (wave["scans"] and wave["consumers"]):
            continue
        # The transfer covers the entire map + attention envelope, even on
        # the last mixed wave with only 16 active readers.
        nominal = wave["nominal_consumer_end"] - wave["consumer_begin"]
        start = wave["consumer_begin"] - wave["origin"]
        consumer = start + round(nominal * ratio)
        scan = wave["scan_end"] - wave["origin"]
        scan_late += scan > consumer
        original = wave["calibrated_release"] - wave["calibrated_origin"] - wave["barrier"]
        change += max(scan, consumer) - original
    return dict(index_to_output=p3["calibrated_release"] + change,
                first_qk_to_output=p3["calibrated_last_output"] - p3["calibrated_first_grant"] + change,
                delta_cycles=change, mixed_scan_later=scan_late)


def paired(probe, arm):
    assert probe["verified"] is True and probe["matched"] == [32] * 3
    assert "5090" in probe["gpu"] and probe["sms"] == 170
    assert probe["warmup_rounds"] == 4 and probe["seed"] == 31279
    rounds = probe["rounds"]
    assert len(rounds) == 15
    idle = [r["idle_m2"]["post_ms"] for r in rounds]
    active = [r[arm + "_m2"]["post_ms"] for r in rounds]
    assert all(math.isfinite(t) and t > 0 for t in idle + active)
    ratios = [b/a for a, b in zip(idle, active)]
    return dict(n=len(rounds), idle_ms=median(idle), active_ms=median(active),
                paired_ratio=median(ratios), paired_ratio_min=min(ratios),
                paired_ratio_max=max(ratios))


def analyze(p3, adjacent, framed, manifest=None):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for validation")
    verify(p3)
    assert len(p3["waves"]) == 26 and p3["H"] == 512 * 1024 and p3["panels"] == 2
    assert not p3.get("no_overlap") and not p3.get("disjoint_key") and not p3["peer_feedback"]
    hashes = adjacent["output_and_lse_hashes"]
    assert hashes == framed["output_and_lse_hashes"] and len(hashes) == 2
    assert all(len(row) == 32 and all(len(x) == 64 for x in row) for row in hashes)
    if manifest is not None:
        identity = manifest["identity"]
        assert identity["length"] == p3["H"] and identity["seed"] == 713
        assert identity["replay_hashes"]["output_sha256"] == hashes[0]
    result = dict(context=p3["H"], unit="core cycles unless dimensioned",
                  fixture_checked=manifest is not None, no_increment=transfer(p3, 1))
    for name, record, arm in (("adjacent", adjacent, "stream"), ("framed", framed, "framed")):
        values = paired(record, arm)
        result[name] = {**values, **transfer(p3, values["paired_ratio"])}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("p3", "adjacent", "framed"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--manifest", type=Path)
    args = cli.parse_args()
    report = analyze(*(json.loads(path.read_text()) for path in (args.p3, args.adjacent, args.framed)),
                     manifest=json.loads(args.manifest.read_text()) if args.manifest else None)
    print(json.dumps(report, indent=2, allow_nan=False))
