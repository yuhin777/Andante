"""Timing and device checks shared by E4 and E9."""

import json
import math
from pathlib import Path
import sys

import dispatch as kernels

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "package4"))

ARMS = ("serial", "pipeline")
REPEATS = {"check": 2, "confirm": 21}
HOLDOUT = (200000, 300000, 400000)
EXTRA = {"ax": 262144, "dots_bf": 524288}


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def check_args(args):
    if not __debug__:
        raise ValueError("Functional checks require Python assertions")
    if tuple(sorted(set(args.counts))) != tuple(args.counts):
        raise ValueError("B must be strictly increasing")
    if (args.tier == "confirm") != (args.offset in HOLDOUT):
        raise ValueError("Only confirmation can use the three reserved offsets")
    if args.tier != "check" and not args.uuid:
        raise ValueError("A physical target UUID is required")
    if args.offset not in (0, 100000, *HOLDOUT) and not (
            args.tier == "check" and args.offset in (110000, 120000)):
        raise ValueError("Use a declared seed range")


def order(i):
    return ARMS if i % 2 == 0 else ARMS[::-1]


def interval(start, end):
    us = 1000.0 * start.elapsed_time(end)
    if not math.isfinite(us) or us <= 0:
        raise ValueError("Nonpositive or nonfinite GPU window")
    return us


def dispatch(torch, r):
    """Record actual kernel symbols in a separate replay, never in timing."""
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            r.serial.replay()
            torch.cuda.synchronize()
        names = [e.name for e in prof.events() if str(e.device_type).endswith("CUDA")]
    except (RuntimeError, AssertionError) as err:
        torch.cuda.synchronize()
        return dict(status="unavailable", reason=str(err))
    r.verify()
    return dict(status="recorded" if names else "unavailable", kernels=names)
