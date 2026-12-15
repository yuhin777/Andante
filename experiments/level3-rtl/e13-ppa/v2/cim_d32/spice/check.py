"""Offline structural and truth-table checks. No circuit simulator required."""
from collections import Counter
import json

from lane import MODES, deck, expected
from sweep import tasks


def devices(text):
    parts = [s.split() for s in text.splitlines() if s.startswith("N")]
    assert len({p[0] for p in parts}) == len(parts)
    assert all(len(p) == 8 and p[-2] == "l=20n" for p in parts)
    assert all(p[4] == "0" if p[5].startswith("n") else p[4] != "0" for p in parts)
    return dict(fets=len(parts), fins=sum(int(p[-1].split("=")[1]) for p in parts),
                cells=Counter(p[5] for p in parts))


def main():
    for q in range(16):
        for k in range(16):
            h = [0, 1, 2, 3, 4, 6, 8, 12]
            b = ((k & 6) != 0) * 2 + (k & 1)
            for mode in (*MODES, "sense"):
                ll, lh, hl, hh, lo, hi, sign = expected(q, b, mode)
                assert (ll + 2*(lh+hl) + 4*hh) << (
                    max(0, 2*hi+lo-1) + max(0, (k>>1 & 3)-1)) == h[q & 7]*h[k & 7]
                if b:
                    assert sign == (q >> 3)
    assert [len(list(tasks(g))) for g in ("matrix", "six", "repeat", "stress", "sanity")] == [
        5*64, 2*64, 28, 105, 109]
    result = {}
    for mode in (*MODES, "raw", "sense"):
        base = devices(deck(mode, 3, 1, full=True))
        held = devices(deck(mode, 3, 1, full=True, old=(7, 1)))
        assert held["fets"] - base["fets"] == 4 + 8 * (4 if mode == "raw" else 7)
        full = devices(deck(mode, 3, 1, full=True, rows=128, old=(7, 1)))
        per_cell = (full["fets"] - held["fets"]) / (128 - 16)
        assert per_cell == dict(six=24, sixnear=24, near=32, raw=32, sense=32, ordinary=32,
                                split=36, clamp=42, footer=42)[mode]
        result[mode] = dict(cell_port_fets_per_nibble=int(per_cell),
                            core_fets_per_d32=int(per_cell*32*128),
                            held_lane_16=held, held_lane_128=full)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
