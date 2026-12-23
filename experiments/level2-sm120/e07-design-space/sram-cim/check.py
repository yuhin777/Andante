"""Compare grouped SRAM-CIM selection from ordered scores with the RTL log."""

import argparse
from pathlib import Path

from ceiling import frontiers, group_counts
from sm120.model.frontend.prefill import CIM_PROFILES, CONTINUOUS_PROFILES, service


def check_run(root, *, continuous=False):
    models = CONTINUOUS_PROFILES if continuous else CIM_PROFILES
    samples = group_counts(root / "scores.bin", models=models)
    with (root / "shortlist.log").open() as f:
        rows = [dict(field.split("=") for field in line.split()[1:])
                for line in f if line.startswith("replay ")]
    if len(rows) != len(samples):
        raise ValueError("Incomplete selector replay")
    checked = set()
    for row in rows:
        name = row["profile"].lower()
        key = ("csa" if name == "deepseek" else name, int(row["n"]))
        if key not in samples or key in checked:
            raise ValueError(f"Unknown or duplicate selector replay {key}")
        checked.add(key)
        p = models[key[0]]
        limits = frontiers(p, key[1])[-1]
        trace = samples[key][-1]
        work = service(p, limits, trace=trace)
        # Compressed RTL replay omits scorer bubbles and tail latency.
        regular = work.stall_cycles - trace.pauses * (p.tail_cycles + 1 + p.rows)
        cycles = (1 + sum(limits) + regular + trace.pauses * (1 + p.rows) + 1
                  + p.rows + work.drain_cycles + 2 * p.rows * p.k)
        expected = dict(candidates=sum(limits), k=p.k, pauses=trace.pauses,
                        merges=work.regular_merges, final=work.final_merges, regular_cycles=regular,
                        final_cycles=work.drain_cycles, selector_cycles=cycles)
        for field, value in expected.items():
            if value != int(row[field]):
                raise ValueError(f"{key} {field}: {value} vs {row[field]}")
    print(f"Verified {len(checked)} grouped eight-row RTL replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    check_run(args.directory, continuous=args.continuous)
