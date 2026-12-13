"""E4 prefix launches and producer layouts for the optional timing client."""

from random import Random
from typing import NamedTuple


class Case(NamedTuple):
    rows: int
    frame: int = 0  # Zero selects an attention-only control.
    groups: int = 0
    held: bool = False
    variant: str = "uniform"
    phase: int = 0


CASES = {
    "stock1": Case(1), "off1": Case(1), "smoke": Case(1, 576, 6),
    "stock85": Case(85), "off85": Case(85), "stock86": Case(86),
    "D": Case(1, 576, 320, held=True), "D85": Case(85, 576, 320, held=True),
    "J": Case(85, 576, 320),
    "DP": Case(1, 576, 320, held=True, variant="private"),
    "P": Case(85, 576, 320, variant="private"),
    "DH32": Case(1, 320, 576, held=True), "H32": Case(85, 320, 576),
    # Exercise completion when the only CTA grid retires before the first K issue.
    "drain": Case(1, 576, 6, phase=244000),
}
for name in ("J", "P", "H32"):
    CASES[name + "-phase"] = CASES[name]._replace(phase=CASES[name].frame // 2)

NETWORKS = ("reply-rr", "request-voq", "single")
OFFSETS = {"base32": 32, "base4k": 4096, "base64k": 65536}
OWNERS = {"r2": 2, "r4": 4, "r8": 8, "private": 128, "striped4": 4}
VARIANTS = ("uniform", "sync", "random", "permuted", "spread4", "spread8",
            "rotate", *OFFSETS, *OWNERS, *NETWORKS)


def layout(variant, frame):
    if variant not in VARIANTS or frame not in (576, 320):
        raise ValueError("Unknown scan or frame size")
    owners = OWNERS.get(variant, 1)
    span = {"sync": 0, "spread4": 4, "spread8": 8}.get(variant, 1) * frame
    rng = Random(713)
    sites = []
    for i in range(128):
        skew = rng.randrange(frame) if variant == "random" else i * span // 128
        owner = i % owners if variant == "striped4" else i * owners // 128
        # A permutation of issue order within each group, with identical bytes.
        rotation = i * 34 // 128 if variant == "rotate" else 0
        sites.append((skew, owner, rotation))
    if variant == "permuted":
        rng.shuffle(sites)  # Preserve all launch times but change the SM order.
    return owners, OFFSETS.get(variant, 0), sites


def description(variant, frame):
    owners, offset, sites = layout(variant, frame)
    return f"{owners} {offset}\n" + "".join(f"{s} {o} {r}\n" for s, o, r in sites)


def launch(name, study):
    """Return the exact environment switches and optional scan.txt contents."""
    case = CASES[name]
    switches = {}
    if name == "D85" and study != "uniform":
        raise ValueError("Use D85 with --study uniform to check the held grid")
    if study:
        if name not in ("off85", "D", "D85", "J", "DH32", "H32") or study not in VARIANTS:
            raise ValueError("Unsupported contention case")
        if name == "off85" and study not in ("uniform", *NETWORKS):
            raise ValueError("Use the uniform baseline for all calibrated layouts")
        switches["ANDANTE_METRICS"] = "1"
        if study in NETWORKS:
            switches["ANDANTE_NETWORK"] = study
    if not case.frame:
        return switches, None
    switches["ANDANTE_SCAN"] = "scan.txt"
    header = (f"{name} {2*case.rows} {int(case.held)} {case.frame} "
              f"{case.groups} {case.phase}\n")
    return switches, header + description(study or case.variant, case.frame)
