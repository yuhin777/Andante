"""Registered CUDA stream placement experiment on RTX 5080."""

import csv
import hashlib
import json
from pathlib import Path
import sys

CASES = (("mistral",131072), ("ax",524288), ("kimi",262144), ("dots_bf",131072),
         ("glm",524288), ("ernie",262144), ("csa",1048576))
MODES = ("I","A","IA","AI","joint","plus25","minus25","control_I","control_joint",
         "control_plus25","control_minus25")
REF = "9649f32b5c30af3ebb9b23cffab4348bd2d00ccf9c2ec25654ebf81f5befe23f"
MAPS = "ab2112f92eea638cc2d004b0504d3ed224d54987d0f31bcfc3a442efe7fe254e"
BUNDLE = "4a9914e53c97c4245018bfa5dba0a9873ea232c2dc7955563e035d5ccf5c19c0"
GPU = "GPU-4cef5ba9-8906-ed7d-9ef2-217d35a99a4b"
def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(profile, length):
    local = 128 if profile == "ernie" else 0
    ratio = 4 if profile in ("glm", "csa") else 1
    p = 16 if profile in ("glm", "kimi", "mistral") else 32
    stride = length // ratio // 16 * 1088
    return local, ratio, p, stride


def groups(profile, length):
    local, ratio, _, _ = geometry(profile, length)
    return [((length - 1024 + 8*(t+1) - local)//ratio + 15)//16 for t in range(128)]


def rows(panel):
    check(panel in ("test","smoke"), "Unknown panel")
    smoke = panel=="smoke"
    offset = 200000 if smoke else 400000
    shapes = (("ax",131072),("kimi",131072),("csa",131072)) if smoke else CASES
    for profile, length in shapes:
        local, ratio, p, stride = geometry(profile, length)
        reads = 1088 * sum(groups(profile, length))
        for fan in ((8,) if smoke else (2,8,128)):
            for n in (8,64):
                for policy in ("shared","green"):
                    setup = f"{policy}{n}-cold{fan}"
                    for mode in MODES:
                        lag = {"plus25":25,"minus25":-25}.get(mode.removeprefix("control_"),0)
                        yield dict(case=f"{profile}-{length}-{offset}-{setup}",
                            key=f"{offset}/{length}/{profile}", profile=profile, length=length,
                            offset=offset, setup=setup, policy=policy, fan=fan, state="cold",
                            n_i=n, n_a=84-n if policy=="green" else 84,
                            i_capacity=n if policy=="green" else 84, warps=128//n, tiles=128,
                            ratio=ratio, local=local, p=p, history_stride=stride, k_bytes=reads,
                            mode=mode, lag_pct=lag)


def write(path, records):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def stage(panel, archive, out):
    out.mkdir(parents=True, exist_ok=True)
    sources = archive / "e07-design-space/results"
    prior = sources / "20261221-model-audit/calibration/stage/reference.json"
    manifest = sources / "20261224-v11/maps/SHA256SUMS"
    check(sha(prior) == REF and sha(manifest) == MAPS, "Historical index changed")
    refs = json.loads(prior.read_bytes())
    hashes = {v.split()[1]: v.split()[0] for v in manifest.read_text().splitlines()}
    plan, table = list(rows(panel)), {}
    for r in plan:
        key = r["key"]
        if key in table:
            continue
        name = f"{r['profile']}-{r['length']}-{r['offset']}.bin"
        raw = archive / "e05-operator/results/20261221-prepared-batch/gpu/artifacts/confirmed" / key
        ref = refs[key]
        check(ref["bundle"] == BUNDLE and sha(raw / "run.json") == ref["raw_sha256"]
              and sha(raw / "first.i32") == ref["request"]["ids_sha256"] and
              sha(manifest.with_name(name)) == hashes[name], f"Changed fixture {key}")
        table[key] = {**ref, "map_sha256": hashes[name], "file": name}
    write(out / "design.csv", plan)
    (out / "sources.json").write_text(json.dumps(table, indent=2) + "\n")
    print(panel, len(table), "fixtures,", len({r["case"] for r in plan}), "conditions,",
          len(plan), "modes")


if __name__ == "__main__":
    stage(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
