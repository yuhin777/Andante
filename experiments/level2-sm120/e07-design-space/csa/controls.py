#!/usr/bin/env python3
"""Price the E5 screen and isolate finite-wave and tail effects for the packed kernel."""

import argparse
import json
from pathlib import Path

from frontier import MHZ, SCENARIOS, Point, area, collect_inputs, div, save, service

MATRIX = Path(__file__).resolve().parents[2] / "e05-operator/csa-pipeline/screen.json"


def wave_bound(p, length, batch):
    """Unsharded, fixed consecutive groups, maximum 42 full domains per group."""
    group = 42 * p.group
    rows = batch * 1024
    times, fills, starts = [], [], []
    # Isolate requests to avoid sharing records across unrelated Key pointers.
    for _ in range(batch):
        for start in range(0, 1024, group):
            visible = [(length - 1024 + j + 1) // 4 for j in range(start, min(start + group, 1024))]
            commands = [visible[i:i+p.group] for i in range(0, len(visible), p.group)]
            times.append(max(div(sum(v) * 64, p.lanes) for v in commands))
            fills.append(sum(div(max(v) * 68, 32) * 32 for v in commands))
            starts.append(len(visible))
    # SUM over per-wave maxima describes a serialized wave policy. MAX over
    # per-domain totals also holds with independent nonblocking submissions.
    # All full waves put p.group rows on domain zero. It owns the first tail too.
    busiest_lower = sum(min(n, p.group) for n in starts) * ((length - 1024 + 1) // 4) * 64 / p.lanes
    # Assign one of the last 16 rows to each of 16 domains. Provision domains
    # identically. Keep the group and change only the tail slot assignment.
    balanced_rows = ((1024 - starts[-1]) // 42 + 1) * batch
    tail_keys = sum(div(68 * ((length - j) // 4), 32) * 32 for j in range(starts[-1]))
    return dict(wave_rows=group, waves=len(times), tail=starts[-1], tail_domains=div(starts[-1], p.group),
                balanced_dot_floor_us_per_row=balanced_rows * ((length - 1024 + 1) // 4) * 64 / p.lanes / MHZ / rows,
                spread_tail_extra_bytes_per_request=tail_keys - fills[-1],
                packed_tail_ctas=2 * starts[-1], key_fill_B_per_row=sum(fills) / rows,
                serialized_wave_dot_us=sum(times)/MHZ, fixed_domain_dot_floor_us=busiest_lower/MHZ,
                fixed_domain_dot_floor_us_per_row=busiest_lower/MHZ/rows)


def paired_screen(base):
    """Compare the provisioned die and useful peak excluding memory and rank stalls."""
    for rank in (64, 96):
        for fanout in (1, 2):
            for lanes in range(2, 65, 2):
                p = Point("B", lanes, 2, 8, 256, cmd_depth=1, rank_kib=rank,
                          lookahead=256, q_fanout=fanout)
                if not p.fits():
                    raise ValueError(p)
                peak = lanes if fanout == 1 else 128/div(128, lanes)
                yield dict(lanes=lanes, q_fanout=fanout, rank_kib=rank,
                           q_port_Bpc=72*lanes//fanout, peak_useful_dots=peak,
                           **area(p, base["center"], sms=192),
                           **{f"{sc}_pct": area(p, base[sc], sc, 192)["net_pct"]
                              for sc in SCENARIOS})


def compare(root, output):
    work, base, prim = collect_inputs(root)
    save(output/"paired-area.csv", list(paired_screen(base)))
    costs, timing = [], []
    designs = {}
    for case in json.loads(MATRIX.read_text()):
        h, f = case["hardware"], case["flags"]
        designs[case["name"]] = Point("B", h.get("fp4_lanes", 16), f["rows_per_domain"],
                                      h.get("key_banks", 2), h.get("credits", 32))
    packed = {f"B{n}-G{42*g}": Point("B", n, g, 8, 256) for n in (16, 32) for g in (2, 4)}
    designs.update(packed)
    for name, p in designs.items():
        if not p.fits():
            raise ValueError(name)
        costs.append(dict(name=name, lanes=p.lanes, banks=p.banks, credits=p.credits, rows_per_domain=p.group,
                          **area(p, base["center"]),
                          **{f"{sc}_{sms}_pct": area(p, base[sc], sc, sms)["net_pct"]
                             for sc in SCENARIOS for sms in (170, 192)}))
    save(output/"control-area.csv", costs)
    for name, p in packed.items():
        for w in work:
            a = area(p, base["center"])
            row = dict(name=name, shape=w["shape"], **wave_bound(p, w["length"], w["batch"]))
            for label, overrides in (("base", {}), ("half_dma", dict(dma_scale=.5)),
                                     ("double_dma", dict(dma_scale=2.)), ("half_rank", dict(rank_scale=.5)),
                                     ("double_rank", dict(rank_scale=2.)), ("no_reuse", dict(reuse=False))):
                s = service(p, w, a, prim, **overrides)
                row[label + "_us"] = s["service_us"]
                row[label + "_limit"] = s["bottleneck"]
                if label == "base":
                    row.update(dynamic_uj=s["dynamic_uj"], ideal_balance_dot_floor_us=s["finite_dot_bound_us_per_row"])
                    for mw in (1, 10, 50):
                        watts = area(p, base["center"], sms=192)["gross_mm2"] / base["center"]["domain_mm2"] * mw / 1000
                        row[f"static_{mw}mw_uj"] = watts * s["service_us"]
            timing.append(row)
    save(output/"control-service.csv", timing)
    draw(timing, output/"energy.svg")


def draw(rows, output):
    """Show V4 active energy and the independent area-normalized retention sweep."""
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="550" viewBox="0 0 960 550">',
             '<rect width="960" height="550" fill="white"/>',
             '<g font-family="Helvetica,Arial,sans-serif" font-size="15" fill="#20334a">']
    def label(x, y, text, attr=""):
        lines.append(f'<text x="{x}" y="{y}" {attr}>{text}</text>')
    label(32, 38, "CSA sidecar energy per query", 'font-size="24" font-weight="bold"')
    label(32, 68, "Analytical steady-state estimates for batch 1, with all 48 domains powered")
    for val in range(0, 65, 10):
        x = 230 + val * 10
        lines.append(f'<path d="M{x},106 v340" stroke="#d8e1ea"/>')
        label(x, 97, str(val), 'text-anchor="middle"')
    label(870, 97, "µJ")
    for i, row in enumerate(r for r in rows if r["shape"].startswith("b1-")):
        y = 132 + 42 * i
        label(32, y + 5, row["name"] + "   " + row["shape"].split("-")[1][1:].upper())
        end = 230 + row["dynamic_uj"] * 10
        lines.append(f'<rect x="230" y="{y-10}" width="{end-230}" height="20" fill="#1c647e"/>')
        lo, mid, hi = (end + 10 * row[f"static_{mw}mw_uj"] for mw in (1, 10, 50))
        lines.append(f'<path d="M{lo},{y} H{hi}" stroke="#b65826" stroke-width="4"/>')
        lines.append(f'<circle cx="{mid}" cy="{y}" r="5" fill="#b65826"/>')
        label(hi+10, y+5, f"{(mid-230)/10:.1f}")
    label(32, 480, "Blue shows dynamic energy. Orange spans 1–50 mW of retention per B-equivalent domain.")
    label(32, 506, "Dots and labels show the total at 10 mW. The estimate excludes the SM, L2 and DRAM.")
    lines.append("</g></svg>")
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.experiments, args.output)
