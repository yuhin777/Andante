"""Single-axis changes to the prepared K window, independent of the board."""

from random import Random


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
