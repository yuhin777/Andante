"""Registered CUDA stream placement experiment without profiling."""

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
SOLOS = ("I", "A", "control_I")
VARIANTS = ("M5","admit","sm","dual","l2only","dramonly","strong")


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


def rows(sms, green=(8,64)):
    check(sms in (84,170), "Unsupported SM count")
    offset = 200000
    for profile, length in CASES:
        local, ratio, p, stride = geometry(profile, length)
        reads = 1088 * sum(groups(profile, length))
        for fan in (2,128):
            for n in (8,64):
                for policy in ("shared","green"):
                    if policy=="green" and n not in green:
                        continue
                    setup = f"{policy}{n}-cold{fan}"
                    for mode in MODES:
                        lag = {"plus25":25,"minus25":-25}.get(mode.removeprefix("control_"),0)
                        yield dict(case=f"{profile}-{length}-{offset}-{setup}",
                            key=f"{offset}/{length}/{profile}", profile=profile, length=length,
                            offset=offset, setup=setup, policy=policy, fan=fan, state="cold",
                            n_i=n, n_a=sms-n if policy=="green" else sms,
                            i_capacity=n if policy=="green" else sms, warps=128//n, tiles=128,
                            ratio=ratio, local=local, p=p, history_stride=stride, k_bytes=reads,
                            mode=mode, lag_pct=lag)


def write(path, records):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


