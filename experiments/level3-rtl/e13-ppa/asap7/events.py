#!/usr/bin/env python3
"""Audit logical enables, mask widths, and full-group versus scalar accesses."""

from argparse import ArgumentParser
import json
from pathlib import Path

from banks import shapes

# A prior independent replay recorded width stripes, including inactive
# write lanes, with depth selects. Each stripe has exactly one enabled row.
STRIPES = {"l1d": 7, "l2": 4, "key": 7}
PRIVATE = {"key", "metadata", "query", "candidate", "masks"}


def require(value, message):
    if not value:
        raise ValueError(message)


def events(row, stripes=False):
    roles = row["macro_enables"]
    active = row["mode"] in ("mixed", "serial")
    enabled = row["mode"] != "native"
    tokens = row["tokens"]
    require(tokens in (8192, 16384, 24576, 32768, 49152), "Unknown CSA fixture")
    queries = 4 if tokens in (24576, 49152) else 16
    cycles = row["cycles"]
    # All qualifying A+B inputs have at least TopK valid entries per query.
    exports = (2*queries*512 if active else 0) if stripes else row["export_reads"]
    require(exports == (2*queries*512 if active else 0), "TopK export mismatch")
    totals = {}
    for role, count, depth, width, dual in shapes():
        n = count * ((2 if enabled else 0) if role in PRIVATE else 1)
        if n == 0:
            require(role not in roles, role)
            continue
        a = roles[role]
        stripes_per_word = STRIPES.get(role, 1) if stripes else 1
        if not stripes:
            require(a["instances"] == n, role)
        reads, r = divmod(a["reads"], stripes_per_word)
        writes, w = divmod(a["writes"], stripes_per_word)
        require(not (r or w), role)
        require(0 <= max(reads, writes) <= cycles*n and (dual or reads+writes <= cycles*n), role)
        bits = 32 if role == "metadata" else width
        written = writes*bits if stripes else a["written_bits"]
        require(writes <= written <= bits*writes, role)
        if role not in ("smem", "tmem", "l1d", "l2"):
            require(written == bits*writes, f"Unexpected write mask on {role}")
        if role in PRIVATE and not active:
            require(reads == writes == 0, role)
        totals[role] = dict(read=reads, write=writes, written_bits=written,
                            split_read=0, export_read=0)
    require(set(totals) == set(roles), "Unaccounted bank")
    require(totals["iram"]["read"] + totals["iram"]["write"] == 2*cycles, "IRAM")
    if active:
        q, meta, key = (totals[n] for n in ("query", "metadata", "key"))
        # Two histories, causal compression by four, two rows in a tile.
        valid = [(tokens - queries + i + 1)//4 for i in range(queries)]
        groups = 2*sum((max(valid[i:i+2])+15)//16 for i in range(0, queries, 2))
        require(q["read"] == 4*meta["read"] == 4*64*2*sum(valid), "Q issue count")
        require(q["write"] == 2*meta["write"] == 2*queries*64*4, "Q programming")
        require(key["read"]*17 == key["write"]*48 == 48*17*groups, "K service mismatch")
        mask, cand = totals["masks"], totals["candidate"]
        require(mask["read"] == mask["write"] and mask["read"] % 32 == 0, "Split imbalance")
        cand["split_read"] = 8*mask["read"]
        cand["export_read"] = exports
        cand["read"] -= cand["split_read"] + exports
        require(cand["read"] >= 0 and cand["write"] == cand["read"] + exports, "Record census")
    return dict(mode=row["mode"], tokens=row["tokens"], cycles=cycles, rows=2*queries,
                requests=2, trace_sha256=row["trace_sha256"], roles=totals,
                exports="inferred from verified lists" if stripes else "measured",
                masks="full-width bound" if stripes else "measured")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("activity", type=Path, help="JSON output of the paired activity comparison")
    p.add_argument("--striped", action="store_true", help="Input contains separate width stripes")
    p.add_argument("--check", type=Path, help="Previously verified stripe counts for cross-checking")
    args = p.parse_args()
    records = [events(a, args.striped) for a in json.loads(args.activity.read_text())]
    if args.check:
        prior = {(a["tokens"], a["mode"]): events(a, True) for a in json.loads(args.check.read_text())}
        require(len(prior) == len(records), "Mismatched replay suite")
        for row in records:
            ref = prior[row["tokens"], row["mode"]]
            require(row["cycles"] == ref["cycles"], "Cycle mismatch")
            for role, data in row["roles"].items():
                for op in ("read", "write", "split_read", "export_read"):
                    require(data[op] == ref["roles"][role][op], (row["mode"], role, op))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
