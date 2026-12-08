"""Bind independent untimed numerical replays to historical and forced evidence."""
import argparse
import json
from math import isfinite
from pathlib import Path
import re

import custody


def read(folder,name):
    return custody.parse((folder/(name+".json")).read_bytes())


def evidence(run, rows):
    """Recheck the fixed bounds of Batch.validate and its untimed LSE oracle."""
    items, lse = run["correctness"], run["lse"]
    def digest(s):
        return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None

    if (run["environment"]["flashinfer_revision"] != "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"
            or len(items) != run["batch"] or len({x["ids_sha256"] for x in items}) != run["batch"]
            or any(not digest(x[key]) for x in items for key in ("ids_sha256","slots_sha256","output_sha256"))
            or not digest(lse["sha256"])):
        raise ValueError("wrong source or incomplete request digests")
    # The device-side fixture checks the causal window and the physical
    # translation before recording a request. Replay hashes bind those checks
    # to the timed arms. A hash alone cannot reconstruct the logical mask.
    checks = dict(
        ids=all(x["unique_winner_lists"] == rows for x in items),
        pages=all(digest(x["slots_sha256"]) for x in items),
        causal=all(x["rows"] == rows and 0 <= x["selected_incoming"] <= rows*512 for x in items),
        precision=all(x["index_arithmetic"]["winner_substitutions_vs_fp64"] == 0 and
                      0 <= x["index_arithmetic"]["max_score_difference_vs_fp64"] < float("inf") for x in items),
        fp32_lse=(lse["base"] == 2 and lse["elements"] == run["batch"]*rows*64
                  and lse["tolerance"] == .005 and 0 <= lse["max_abs"] < .005),
        bf16=all(a["elements"] == rows*64*512 and a["fp8_weight_bound_violations"] == 0
                 and (a["atol"],a["rtol"],a["relative_rms_limit"],a["archive_miss_fraction_limit"])
                 == (.005,.03,.05,.0001) and 0 <= a["relative_rms"] < .05
                 and all(isfinite(a[k]) and a[k] >= 0 for k in ("rms","max_abs"))
                 and 0 <= a["archive_tolerance_misses"] <= .0001*a["elements"]
                 for a in (x["attention"] for x in items)))
    if not all(checks.values()):
        raise ValueError("failed numerical checks: " + ", ".join(k for k,v in checks.items() if not v))
    return checks


def validate(run,cfg):
    fields = ("batch","rows","length","seed","locality","design","tied")
    expected = (cfg["batch"],cfg["rows"],1024*cfg["context_k"],cfg["seed"],
                cfg.get("locality","random"),cfg["design"],cfg["path"]=="exact7")
    if (tuple(run[k] for k in fields) != expected or run["protocol_sha256"] != custody.PROTOCOL_SHA
            or run["environment"]["gpu"] != "NVIDIA GeForce RTX 5090" or run["environment"]["sms"] != 170
            or run["environment"]["flashinfer_revision"] != "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"):
        raise ValueError("wrong untimed evidence")
    return evidence(run, run["rows"])


def study(root,legacy,fresh,forced):
    records = []
    cases = {}
    for c in custody.manifest("development"):
        b,q,k = (c.get(a) for a in ("batch","rows","context_k"))
        if c["family"] == "legacy":
            tag = stem = f"b{b}-h{k}k"
            saved = read(legacy,tag)
        elif c["family"] in ("operator","exact") and c["design"]=="B1":
            stem = f'B1-b{b}-q{q}-h{k}k-{c["locality"]}'
            if c["family"]=="exact":
                tag = stem+"-"+c["path"]
                saved = read(forced,tag)
                if c["path"]=="exact7":
                    stem += "-tie"
            else:
                tag = stem
                saved = read(fresh,tag)
        else:
            continue
        run = read(root,stem)
        validate(run,c)
        cases[stem] = run
        checks = {"status":saved["status"]=="ok"}
        if c["family"]=="exact":
            for key in ("weights_sha256","ids_sha256","map_sha256"):
                checks[key] = run[key] == saved[key]
            checks["forced_passes"] = saved["score_passes"] == int(c["path"][-1])
        else:
            for key in ("ids_sha256","slots_sha256","output_sha256"):
                checks[key] = ([v[key] for v in run["correctness"]] ==
                               [v[key] for v in saved["correctness"]] ==
                               saved["uninstrumented"]["replay_hashes"][key])
            if c["family"]=="legacy":
                checks["fixture"] = run["fixture_sha256"] == saved["fixture_sha256"]
            else:
                checks["lse"] = run["lse"]["sha256"] == saved["lse"]["sha256"]
        records.append(dict(tag=tag, oracle=stem, checks=checks, match=all(checks.values())))
    if {f.stem for f in root.glob("*.json")} != set(cases):
        raise ValueError("unexpected numerical files")
    rows = [v for run in cases.values() for v in run["correctness"]]
    return dict(scope="untimed numerical equivalence, no forced operator durations",accepted=False,
                distinct=len(cases), linked=len(records), matched=sum(p["match"] for p in records),
                lse_elements=sum(run["lse"]["elements"] for run in cases.values()),
                lse_max=max(run["lse"]["max_abs"] for run in cases.values()),
                rows=sum(v["rows"] for v in rows), bf16_elements=sum(v["attention"]["elements"] for v in rows),
                bf16_misses=sum(v["attention"]["archive_tolerance_misses"] for v in rows),
                bf16_max_relative_rms=max(v["attention"]["relative_rms"] for v in rows),
                score_max=max(v["index_arithmetic"]["max_score_difference_vs_fp64"] for v in rows),
                fp64_winner_changes=sum(v["index_arithmetic"]["winner_substitutions_vs_fp64"] for v in rows),
                records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","legacy","fresh","forced","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    report = study(a.root,a.legacy,a.fresh,a.forced)
    with a.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print({k:v for k,v in report.items() if k!="records"})
    if report["matched"] != report["linked"]:
        raise SystemExit("unmatched numerical observations")
