"""Price the DFFHQNx1 internal arcs from a settled, positive-edge ACT-B replay."""

import argparse
from array import array
from bisect import bisect_right
from collections import defaultdict, namedtuple
from contextlib import nullcontext
from functools import lru_cache
import gzip
import hashlib
import math
from pathlib import Path
import re

from actb import check, load, technology
from ledger import DFF, PERIOD_PS, VOLTS

sha = technology.digest
MODEL = "DFFHQNx1-edge-v1"
# In the settled early case the new D is present at the preceding falling edge.
# Late and event-wise bounds also move the matching D arc to the other half-cycle.
FIELDS = (
    "cells D_tc QN_tc D_high QN_high N00 N01 N10 N11 marginal_equal "
    "marginal_clk_fJ marginal_d_fJ marginal_qn_fJ "
    "rise_fJ fall_fJ d_fJ qn_fJ fall_late_fJ d_late_fJ low_fJ high_fJ "
    "extrapolated_d_events extrapolated_qn_events"
).split()
Charges = namedtuple("Charges", FIELDS)


def joint(ticks, kd, hd, kq, hq):
    """Pre-rise counts ordered by 2*D+QN. Include the incoming transition."""
    check(ticks > 0 and 0 <= kd <= ticks and 0 <= kq <= ticks
          and 0 <= hd <= ticks and 0 <= hq <= ticks, "invalid FF counts")
    # QN_i = !D_(i-1). Equal values mean a transition of D, including at i=0.
    delta = hd + hq - ticks
    check(abs(delta) <= 1 and (kd + delta) % 2 == 0, "D/QN endpoints or parity")
    n11 = (kd + delta) // 2  # incoming D rise, capture makes QN fall
    n00 = kd - n11
    n01, n10 = hq - n11, hd - n11
    check(min(n00, n01, n10, n11) >= 0, "negative joint count")
    # The last D transition leaves this window in QN. One earlier edge enters.
    # Removing a possible last step must leave a walk ending at its source.
    for index, count in enumerate((n00, n01, n10, n11)):
        if not count:
            continue
        end, prev = index >> 1, 1 - (index & 1)
        toggle = end ^ prev
        if end - delta not in (0, 1) or kq - kd + toggle not in (0, 1):
            continue
        if kd > toggle or (n10 if prev == 0 else n01) == 0:
            return n00, n01, n10, n11
    raise ValueError("unrealizable D/QN walk")


def interpolate(axis, values, x):
    """Extend the first or last segment outside the LUT, as in the STA control."""
    i = min(len(axis) - 2, max(0, bisect_right(axis, x) - 1))
    return values[i] + (x - axis[i]) * (values[i+1] - values[i]) / (axis[i+1] - axis[i])


def numbers(row):
    return tuple(float(x) for x in row.split(","))


def arc(text, pin, edge):
    body = text.split(edge + "_power (")[1].split("}")[0]
    axes = [numbers(s) for s in re.findall(r'index_\d \("(.*?)"\)', body)]
    rows = [numbers(s) for s in re.findall(r'"([^"]+)"', body.split("values (")[1])]
    if not axes:
        check(pin == "CLK" and rows == [(0.0,)], "unexpected scalar")
        return (), rows[0]
    check(axes[0] == (5, 10, 20, 40, 80, 160, 320), "slew grid")
    if pin == "QN":
        check(len(axes) == 2 and len(rows) == 7 and all(len(r) == 7 for r in rows), "QN table")
        return axes[1], rows[axes[0].index(20)]
    check(len(axes) == len(rows) == 1 and len(rows[0]) == 7, "input table")
    if pin == "CLK":
        return (), (rows[0][axes[0].index(20)],)
    return axes[0], rows[0]


class Liberty:
    """Only the pinned RVT TT cell, 20 ps ideal clock and fJ internal energies."""

    def __init__(self, path):
        check(sha(path) == technology.LIBRARIES["SEQ"], "SEQ Liberty identity")
        ff = path.read_text().split(f"  cell ({DFF}) {{")[1].split("\n  }")[0]
        check('clocked_on : "CLK";' in ff and 'next_state : "!D";' in ff, "FF polarity")
        conditions = {"CLK": ("(!D * !QN)", "(!D * QN)", "(D * !QN)", "(D * QN)"),
                      "D": ("CLK", "!CLK"), "QN": ("",)}
        rails = {}
        for pin, labels in conditions.items():
            block = ff.split(f"    pin ({pin}) {{")[1].split("\n    }")[0]
            if pin == "D":
                self.d_cap = float(re.search(r"\bcapacitance : ([.\d]+);", block)[1])
            for group in block.split("      internal_power () {")[1:]:
                when = re.findall(r'when : "([^"]+)";', group)
                rail = re.search(r"related_pg_pin : (VDD|VSS);", group)[1]
                check(pin != "QN" or 'related_pin : "CLK";' in group, "output arc")
                state = labels.index(when[0] if when else "")
                for edge in ("rise", "fall"):
                    key = pin, state, edge, rail
                    check(key not in rails, "duplicate power arc")
                    rails[key] = arc(group, pin, edge)
        self.lut = {}
        for pin, labels in conditions.items():
            for state in range(len(labels)):
                for edge in ("rise", "fall"):
                    key = pin, state, edge
                    (x, a), (y, b) = (rails[key + (s,)] for s in ("VDD", "VSS"))
                    check(x == y, "rail axes")
                    self.lut[key] = x, tuple(u + v for u, v in zip(a, b, strict=True))
        self.rise, self.fall = (tuple(self.lut["CLK", i, e][1][0] for i in range(4))
                                for e in ("rise", "fall"))
        self.cycle = tuple(a + b for a, b in zip(self.rise, self.fall))

    @lru_cache(maxsize=65536)
    def rates(self, sr, sf, cap):
        data = [interpolate(*self.lut["D", state, edge], slew)
                for state in (0, 1) for edge, slew in (("rise", sr), ("fall", sf))]
        output = [interpolate(*self.lut["QN", 0, edge], cap) for edge in ("rise", "fall")]
        return (*data, *output)

    def evaluate(self, ticks, kd, hd, kq, hq, sr, sf, cap):
        a, b, c, d = joint(ticks, kd, hd, kq, hq)
        dr, df, lr, lf, qr, qf = self.rates(sr, sf, cap)
        # Matched control: independent duties and average direction energy in SAIF.
        m11 = hd * hq / ticks
        m00, m01, m10 = ticks - hd - hq + m11, hq - m11, hd - m11
        old_clk = sum(v*w for v, w in zip((m00, m01, m10, m11), self.cycle))
        old_d, old_q = kd*(dr+df+lr+lf)/4, kq*(qr+qf)/2

        up = sum(v*w for v, w in zip((a, b, c, d), self.rise))
        down = sum(v*w for v, w in zip((a, b, c, d), self.fall))
        data, output = a*df + d*dr, a*qr + d*qf
        late = hq*self.fall[1] + (ticks-hq)*self.fall[2]
        # Late D fall: D was still 1 with QN=0. Late rise: D was 0 with QN=1.
        shift0 = self.fall[2] - self.fall[0] + lf - df
        shift1 = self.fall[1] - self.fall[3] + lr - dr
        total = up + down + data + output
        low = total + a*min(0, shift0) + d*min(0, shift1)
        high = total + a*max(0, shift0) + d*max(0, shift1)
        check(0 < low <= total <= high, "invalid internal energy")
        # Preserve even negative Liberty entries. Count boundary extrapolation.
        extra_d = d*int(not 5 <= sr <= 320) + a*int(not 5 <= sf <= 320)
        extra_q = kd*int(not 0.72 <= cap <= 46.08)
        return Charges(1, kd, kq, hd, hq, a, b, c, d, m00+m11, old_clk, old_d, old_q,
                       up, down, data, output, late, a*lf+d*lr, low, high, extra_d, extra_q)


def activity(path, digest, size, steps):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        tc, high = array("I"), array("I")
        for line in stream:
            h.update(line)
            k, v = map(int, line.split())
            check(0 <= k <= steps and 0 <= v <= steps, "activity range")
            tc.append(k)
            high.append(v)
    check(h.hexdigest() == digest and len(tc) == size, "activity mismatch")
    return tc, high


def check_d_charge(row, transitions, capacitance):
    """The single D input is the only non-clock receiver in this FF."""
    pin = transitions * capacitance * 0.5 * VOLTS**2 * 1e-9
    check(math.isclose(pin, row["input_switch_uJ"], rel_tol=2e-9, abs_tol=1e-13),
          f"D pin charge mismatch in {row['scope']}")


def reprice(energy, tc_path, timing, lib, window, dest, detail=False):
    """Rebuild just FF internal energy, retaining a checked legacy control."""
    price = load(energy)
    meta = load(timing / "timing.json")
    check("ff_model" not in price, "input is already repriced")
    # Replacing the total below must never hide a corrupt raw control.
    raw = math.fsum(row["internal_uJ"] for row in price["scopes"])
    check(math.isclose(raw, price["totals"]["internal_uJ"], rel_tol=2e-9, abs_tol=1e-12),
          "raw internal energy does not match scope sum")
    for key in ("netlist", "graph", "sta_sha256", "table_sha256", "liberty_sha256",
                "period_ps", "voltage_v"):
        check(price[key] == meta[key], f"electrical context mismatch: {key}")
    check(price["period_ps"] == PERIOD_PS and price["voltage_v"] == VOLTS
          and sorted(price["liberty_sha256"].values()) == sorted(technology.LIBRARIES.values()),
          "unqualified corner")
    for f in ("timing.tsv.gz", "flops.tsv.gz", "scopes.tsv"):
        check(sha(timing / f) == meta["files"][f], "changed FF inventory or timing")
    steps = price["steps"]
    check(window in ("pair", "stage", "idle") and 0 < steps < 2**32, "window")
    tc, high = activity(tc_path, price["tc_sha256"], meta["nets"], steps)
    scopes = dict(line.split() for line in (timing / "scopes.tsv").read_text().splitlines())
    timing_by_q = {}
    with gzip.open(timing / "timing.tsv.gz", "rt") as f:
        for line in f:
            i, *fields = line.split()
            q = int(i)
            rates = tuple(map(float, fields))
            check(q not in timing_by_q and 2 < q < len(tc) and len(rates) == 3
                  and all(0 <= v < math.inf for v in rates), "invalid timing record")
            timing_by_q[q] = rates
    check(len(timing_by_q) == meta["flops"] == price["counts"][DFF], "timing census")
    sums = defaultdict(lambda: [0]*len(FIELDS))
    dest.mkdir()
    output = gzip.open(dest / "edges.tsv.gz", "wt", compresslevel=4) if detail else nullcontext()
    with gzip.open(timing / "flops.tsv.gz", "rt") as f, output as rows:
        if detail:
            rows.write("qn_id\td_id\tscope_id\tN00\tN01\tN10\tN11\tinternal_fJ\n")
        for line in f:
            i, j, scope = line.split()
            q, d = int(i), int(j)
            check(0 <= d < len(tc) and d != 2, "bad D net")
            if window == "idle":
                check(tc[d] == tc[q] == 0, "flop not parked")
            add = lib.evaluate(steps, tc[d], high[d], tc[q], high[q], *timing_by_q.pop(q))
            acc = sums[scopes[scope]]
            for k, v in enumerate(add):
                acc[k] += v
            if detail:
                internal = add.rise_fJ + add.fall_fJ + add.d_fJ + add.qn_fJ
                print(q, d, scope, add.N00, add.N01, add.N10, add.N11, internal, sep="\t", file=rows)
    check(not timing_by_q, "unpriced FF")
    reports = []
    for item in price["scopes"]:
        if item["kind"] != "ff":
            continue
        name = item["scope"]
        r = dict(zip(FIELDS, sums.pop(name), strict=True))
        check(r["cells"] == item["cells"], "FF ownership")
        check_d_charge(item, r["D_tc"], lib.d_cap)
        estimate = math.fsum(r[f"marginal_{k}_fJ"] for k in ("clk", "d", "qn")) * 1e-9
        legacy = item["internal_uJ"]
        check(math.isclose(legacy, estimate, rel_tol=2e-6),
              f"SAIF control mismatch in {name}: {legacy} vs {estimate}")
        new = math.fsum(r[k+"_fJ"] for k in ("rise", "fall", "d", "qn")) * 1e-9
        item["internal_uJ"] = new
        reports.append(dict(scope=name, **r, sta_uJ=legacy, control_uJ=estimate, internal_uJ=new))
    check(not sums and reports, "scope mismatch")
    price["totals"]["internal_uJ"] = math.fsum(r["internal_uJ"] for r in price["scopes"])
    audit = dict(window=window, steps=steps, model=MODEL, graph=meta["graph"],
                 tc_sha256=price["tc_sha256"], saif_sha256=sha(energy),
                 timing_sha256=sha(timing / "timing.json"), scopes=reports)
    technology.save(dest / "ff.json", audit)
    price.update(ff_model=MODEL, ff_sha256=sha(dest / "ff.json"))
    technology.save(dest / "energy.json", price)
    print(window, "PASS", meta["flops"], "FFs", len(reports), "scopes", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for param in ("energy", "tc", "timing", "seq", "dest"):
        cli.add_argument(param, type=Path)
    cli.add_argument("--window", choices=("pair", "stage", "idle"), required=True)
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args()
    reprice(args.energy, args.tc, args.timing, Liberty(args.seq), args.window, args.dest, args.detail)
