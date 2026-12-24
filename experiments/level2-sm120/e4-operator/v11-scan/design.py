"""Preregistered K scan panel. No measured inputs."""
from itertools import product
from pathlib import Path
import csv


def panel():
    for n, (keys, p, q) in enumerate(product((524288, 1048576), (16, 32), (0, 1, 2, 3, 5))):
        yield dict(case=f"scan{n:02}", keys=keys, p=p, lag_quarters=q,
                   lag_cycles=keys*p*q//4)


if __name__ == "__main__":
    rows = list(panel())
    with Path("design.csv").open("x") as f, Path("design.txt").open("x") as g:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        for r in rows:
            print(*r.values(), file=g)
