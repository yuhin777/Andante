"""Bind independent untimed numerical replays to historical and forced evidence."""
import argparse
import json
from pathlib import Path

import custody


def read(folder,name):
    return custody.parse((folder/(name+".json")).read_bytes())


def validate(run,cfg):
    fields = ("batch","rows","length","seed","locality","design","tied")
    expected = (cfg["batch"],cfg["rows"],1024*cfg["context_k"],cfg["seed"],
                cfg.get("locality","random"),cfg["design"],cfg["path"]=="exact7")
    if (tuple(run[k] for k in fields) != expected or run["protocol_sha256"] != custody.PROTOCOL_SHA
            or run["environment"]["gpu"] != "NVIDIA GeForce RTX 5090" or run["environment"]["sms"] != 170
            or run["environment"]["flashinfer_revision"] != "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"):
        raise ValueError("wrong untimed evidence")
    lse = run["lse"]
    if (lse["base"] != 2 or lse["elements"] != run["batch"]*run["rows"]*64
            or not 0 <= lse["max_abs"] < .005 or len(run["correctness"]) != run["batch"]):
        raise ValueError("incomplete LSE or request evidence")
    for item in run["correctness"]:
        att = item["attention"]
        if (item["unique_winner_lists"] != run["rows"] or att["fp8_weight_bound_violations"]
                or att["elements"] != run["rows"]*64*512 or not 0 <= att["relative_rms"] <= .05
                or not 0 <= att["archive_tolerance_misses"] <= .0001*att["elements"]):
            raise ValueError("incomplete or failed numerical oracle")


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
