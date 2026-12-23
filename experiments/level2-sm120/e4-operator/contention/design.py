"""Generate disjoint cohort manifests. Sign of delay picks the first client."""
import argparse
import itertools
from pathlib import Path
import random


def manifest(cohort, seed):
    if cohort == "traffic":
        for split, layout in itertools.product((32, 52), ("CC", "PC", "HC", "CH", "HH")):
            yield f"counter{split}{layout} {split} {layout[0]} 0 2 {layout[1]} 0 2 1 0 0"
        return
    for label, loc, reps in (("warm", "C", 300), ("L2", "H", 41), ("DRAM", "C", 41)):
        yield f"{label} 170 {loc} 0 2 C 0 2 {reps} 0"
    if cohort == "train":
        splits = [42, 84, 128]
        intensities = [(0, 0), (0, 384), (384, 0), (192, 192), (640, 640)]
        lags = "0 50 -50 145"
    else:
        splits = [60, 106, 140]
        intensities = [(0, 0), (0, 320), (320, 0), (256, 256), (512, 768)]
        lags = "0 30 -75 -145"
    cases = list(itertools.product(splits, ("CC", "PC", "HC", "CH", "HH"), intensities))
    random.Random(seed).shuffle(cases)
    for n, (split, (i, a), (x, y)) in enumerate(cases):
        # Change the duration ratio and both the working-set balance and the SM split.
        pi, pa = (2, 2) if cohort == "train" else ((3, 2) if split < 85 else (2, 3))
        yield f"{cohort}{n:03d} {split} {i} {x} {pi} {a} {y} {pa} 21 1 {lags}"
    for label, loc in (("L2_post", "H"), ("DRAM_post", "C")):
        yield f"{label} 170 {loc} 0 2 C 0 2 41 0"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    opts = p.parse_args()
    opts.directory.mkdir()
    for cohort, seed in (("train", 1222), ("test", 1223), ("repeat", 1224), ("traffic", 0)):
        (opts.directory / (cohort + ".txt")).write_text("\n".join(manifest(cohort, seed)) + "\n")
