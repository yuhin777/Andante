"""Check identities, invert a transfer, reconcile receiver counts and optional direct evidence."""

import csv
import hashlib
import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable Python assertions")


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hashed(p, want):
    value = digest(p)
    assert value == want, (p, value, want)
    return value


def counts(path):
    rows = [(k, int(n)) for k, n in map(str.split, path.read_text().splitlines())]
    assert len(rows) == len(dict(rows))
    return Counter(dict(rows))


def pin_tallies(path):
    result = {}
    with path.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k = tuple(r[i] for i in ("kind", "receiver", "pin", "source"))
            assert k not in result
            n, tc, hi = (int(r[i]) for i in ["pins", "tc", "high"])
            assert n > 0
            if k[-1] == "CLK":
                assert hi == -1
            result[k] = (n, tc, hi)
    return result


def main():
    p = ArgumentParser()
    for k in ["pre_v", "post_v", "pre_tc", "pre_json", "pre_banks", "prefix"]:
        p.add_argument(k, type=Path)
    for k in ["post-sha256", "post-tc", "post-banks", "pre-sinks", "post-sinks"]:
        p.add_argument(
            "--" + k,
            required=k in ("post-sha256", "pre-sinks", "post-sinks"),
            type=str if k == "post-sha256" else Path,
        )
    args = p.parse_args()

    def dst(s):
        return Path(str(args.prefix) + s)

    meta = json.loads(args.pre_json.read_bytes())
    proof = json.loads(dst(".proof.json").read_bytes())
    assert proof["schema"] == "ob4-activity-contraction-v1"
    assert proof["steps"] == meta["steps"] > 0
    steps = proof["steps"]
    info = {
        "pre_netlist": hashed(args.pre_v, meta["netlist"]),
        "post_netlist": digest(args.post_v),
        "pre_graph": hashed(dst(".pre.graph"), meta["graph"]),
        "post_graph": digest(dst(".graph")),
        "pre_banks": hashed(args.pre_banks, meta["bank_sha256"]),
        "post_tc": digest(dst(".tc")),
        "map_sha256": digest(dst(".map.tsv")),
        "proof_sha256": digest(dst(".proof.json")),
        "steps": steps,
    }
    assert info["post_netlist"] == args.post_sha256
    assert bool(args.post_tc) == bool(args.post_banks)
    if args.post_tc:
        info["direct_tc"] = hashed(args.post_tc, info["post_tc"])
    if args.post_banks:
        info["direct_banks"] = hashed(args.post_banks, info["pre_banks"])
    with dst(".map.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert (
        len(rows)
        == proof["post_nodes"] - proof["pre_nodes"]
        == proof["root_buffers"] + 2 * proof["ddr_pairs"]
    )
    assert meta.get("state_nets", proof["pre_nodes"]) == proof["pre_nodes"]
    for side, suffix in [("pre", ".pre.graph"), ("post", ".graph")]:
        with dst(suffix).open() as f:
            nets, pi, po, ff, comb, banks = map(int, f.readline().split())
        assert (nets, pi, po) == (
            proof[side + "_nodes"],
            proof["primary_inputs"],
            proof["primary_outputs"],
        )
        assert ff == proof["flops"] == meta["flops"]
        assert banks == proof["banks"] == meta["banks"]
        assert (
            comb
            == proof[side + "_comb"]
            == meta["comb"] + (len(rows) if side == "post" else 0)
        )
    pre_counts = counts(dst(".pre.graph.counts"))
    post_counts = counts(dst(".graph.counts"))
    assert post_counts == pre_counts + Counter(r["cell"] for r in rows)
    expected_cells = {
        "ddr_inv": "INVxp67_ASAP7_75t_R",
        "ddr_out": "INVx1_ASAP7_75t_R",
        "root_buffer": "BUFx6f_ASAP7_75t_R",
    }
    deltas = defaultdict(Counter)

    def move(key, n, tc, h):
        deltas[key].update({"pins": n, "tc": n * tc, "high": n * h})

    mapping = {int(r["post_id"]): r for r in rows}
    assert len(mapping) == len(rows) and list(mapping) == sorted(mapping)
    watch = {int(r[k]) for r in rows for k in ("post_id", "post_input")}
    old_needed = {int(r["pre_id"]) for r in rows}
    observed = {}
    saved = {}
    # Discard only inserted rows. Compare every remaining raw line with the
    # independently hashed source counters, including tied and clock nodes.
    h = hashlib.sha256()
    with args.pre_tc.open("rb") as old, dst(".tc").open("rb") as new:
        inherited = 0
        for i, line in enumerate(new):
            if i in watch:
                observed[i] = tuple(map(int, line.split()))
            if i in mapping:
                continue
            org = old.readline()
            assert line == org and line, (i, inherited)
            if inherited in old_needed:
                saved[inherited] = (i, *map(int, org.split()))
            inherited += 1
            h.update(org)
        assert not old.read(1)
        assert inherited == proof["pre_nodes"] and i + 1 == proof["post_nodes"]
    assert h.hexdigest() == meta["tc_sha256"]
    info["retained_tc_sha256"] = h.hexdigest()
    pair_in = {}
    pair_out = {}
    for post, r in mapping.items():
        role = r["role"]
        assert r["cell"] == expected_cells[role]
        old, tc, high = saved[int(r["pre_id"])]
        src = int(r["post_input"])
        inv = int(r["inverted"])
        assert inv == int(role == "ddr_inv")
        want = (tc, steps - high if inv else high)
        assert want == observed[post] == (int(r["tc"]), int(r["high"]))
        assert observed[src] == (tc, steps - high if role == "ddr_out" else high)
        if role != "ddr_out":
            assert src == old
        source = "PI" if role == "ddr_inv" else "digital"
        move(("STD", r["cell"], "A", source), 1, *observed[src])
        key = (r["scope"], int(r["index"]))
        if role == "ddr_inv":
            assert key not in pair_in and int(r["loads"]) == 1
            pair_in[key] = (old, post)
        elif role == "ddr_out":
            assert key not in pair_out
            pair_out[key] = (old, src)
            # The two receiver D pins keep identical toggles. Their immediate
            # driver class changes from PI to the second digital inverter.
            for group, sign in [("PI", -1), ("digital", 1)]:
                move(
                    ("STD", "DFFHQNx1_ASAP7_75t_R", "D", group),
                    int(r["loads"]) * sign,
                    tc,
                    high,
                )
    assert pair_in == pair_out and len(pair_in) == proof["ddr_pairs"]
    assert set(proof["ddr_bits"]) == {n for _, n in pair_in}
    hashed(args.pre_sinks, meta["sinks_sha256"])
    a, b = map(pin_tallies, [args.pre_sinks, args.post_sinks])
    for k in set(a) | set(b) | set(deltas):
        delta = tuple(y - x for x, y in zip(a.get(k, (0, 0, 0)), b.get(k, (0, 0, 0))))
        assert delta == tuple(deltas[k][j] for j in ("pins", "tc", "high")), (
            k,
            delta,
            deltas[k],
        )
    info.update(
        pre_sinks=digest(args.pre_sinks),
        post_sinks=digest(args.post_sinks),
        checked_sink_groups=len(set(a) | set(b)),
    )
    info["mapped_extra_nodes"] = len(rows)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
