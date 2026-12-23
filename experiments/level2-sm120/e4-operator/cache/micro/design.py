"""Predeclared eight-mode disjoint-SM capacity panels."""
from dataclasses import dataclass, astuple
import argparse
import random


@dataclass(frozen=True)
class Case:
    name: str
    split: int
    scanner_mib: int
    main_mib: int
    laps: int
    slices: int
    stride: int
    scanner_fmas: int
    main_fmas: int
    delay_pct: int


# Sixteenths of the nominal cache. Keep the closest shoulders test-only.
RATIOS = {"train": (4, 8, 12, 14, 16, 18, 20, 24, 32, 64),
          "test": (4, 8, 12, 15, 16, 17, 20, 24, 32, 64)}
# split, Main laps, Main slices, record multiplier, scanner / Main FMA, delay
PANELS = {"train": [(42, 4, 1, 1, 0, 0, 50), (28, 4, 2, 257, 128, 0, -50)],
          "test": [(56, 6, 1, 31, 0, 0, -30), (35, 4, 4, 4051, 0, 96, 70)]}


def cases(cohort, seed):
    result = []
    for panel, (split, laps, slices, stride, fi, fa, lag) in enumerate(PANELS[cohort]):
        for size in (64, 96):
            for ratio in RATIOS[cohort]:
                name = f"{cohort}{panel}-c{size}-r{ratio:02d}"
                result.append(Case(name, split, 4 * size, size * ratio // 16,
                                   laps, slices, stride, fi, fa, lag))
    random.Random(seed).shuffle(result)
    return result


def lines(cohort, seed):
    for case in cases(cohort, seed):
        yield " ".join(map(str, astuple(case)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=RATIOS)
    p.add_argument("seed", type=int)
    args = p.parse_args()
    print(*lines(args.cohort, args.seed), sep="\n")
