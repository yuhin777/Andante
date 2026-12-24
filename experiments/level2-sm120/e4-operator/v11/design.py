"""Preselected disjoint-SM physical address experiments. All sizes in MiB."""
import csv
from math import gcd
from pathlib import Path
import sys

# Each row specifies n_i, k_mib, fan, a_mib, laps, stride.
# Within a cohort two adjacent rows hold other parameters fixed for a K reuse contrast.
TRAIN = [
    (24, 16, 1, 24, 8, 17), (24, 16, 2, 24, 8, 17),
    (32, 16, 2, 48, 6, 73), (32, 16, 32, 48, 6, 73),
    (40, 8, 4, 64, 4, 137), (40, 8, 40, 64, 4, 137),
    (48, 16, 2, 96, 4, 257), (48, 16, 8, 96, 4, 257),
]
TEST = [
    (28, 12, 1, 20, 9, 43), (28, 12, 4, 20, 9, 43),
    (36, 18, 2, 36, 7, 139), (36, 18, 36, 36, 7, 139),
    (44, 12, 2, 56, 6, 155), (44, 12, 11, 56, 6, 155),
    (32, 24, 4, 60, 5, 251), (32, 24, 32, 60, 5, 251),
    (48, 10, 1, 68, 4, 59), (48, 10, 8, 68, 4, 59),
    (56, 12, 2, 88, 5, 173), (56, 12, 56, 88, 5, 173),
]
FIELDS = "case n_i n_a k_mib fan a_mib laps stride".split()


def cases(cohort):
    for j, (n, k, fan, a, laps, stride) in enumerate(
            {"train": TRAIN, "test": TEST}[cohort]):
        assert 1 <= n < 84 and n % fan == 0
        assert k * (n // fan) <= 1024 and a <= 128
        assert gcd(a * 2048, stride) == 1 and laps >= 1
        yield (cohort + str(j).zfill(2), n, 84 - n, k, fan, a, laps, stride)


if __name__ == "__main__":
    assert len(set(TRAIN + TEST)) == len(TRAIN + TEST)
    with Path("design.csv").open("x") as f, Path("design.txt").open("x") as g:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for row in cases(sys.argv[1]):
            w.writerow(row)
            print(*row, file=g)
