"""Audit scaled NCU controls and score independent logical-ID probes."""
import argparse
import csv

from pathlib import Path

from validate import FRACTION, SLAB, evaluate, metrics, observations, require, write


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(row for row in stream if row.startswith('"') or path.name != 'counters.csv'))


def counters(root):
    units, *rows = read(root / "counters.csv")
    order = [r for r in read(root / "order.csv") if r["rep"] == "0"]
    require(len(rows) == len(order) and len(rows) % 3 == 0, "range count")
    for i, (r, t) in enumerate(zip(rows, order, strict=True)):
        require(int(r["ID"]) == i and r["Kernel Name"].startswith("pair(")
                and r["Grid Size"] == "(84, 1, 1)" and r["Block Size"] == "(512, 1, 1)"
                and int(t["mode"]) == 1+i%3, "NCU order")
        values = {}
        for port, prefix, scale in (("l2", "lts__t_sectors", 32), ("dram", "dram__bytes", 1)):
            for op in ("read", "write"):
                field = f"{prefix}_op_{op}.sum"
                require(units[field] == ("byte" if scale == 1 else "sector"), "NCU units")
                values[port+"_"+op] = int(r[field])*scale
        yield dict(case=t["case"], mode=int(t["mode"]), range_id=i, **values)


def panels(root):
    design = {s.split()[0]: s.split() for s in (root / "traffic.txt").read_text().splitlines()}
    rows = []
    for r in counters(root):
        _, n, i, _, p, a, _, q, *_ = design[r["case"]]
        ni, na = int(n) if r["mode"] != 2 else 0, 84-int(n) if r["mode"] != 1 else 0
        timed = SLAB*(ni*int(p)+na*int(q))
        preload = 65536*(ni*(i == "H")+na*(a == "H"))
        dram = SLAB*(ni*int(p)*FRACTION[i]+na*int(q)*FRACTION[a])
        rows.append(dict(**r, payload=timed, preload=preload, expected_dram=dram,
                         l2_delta_pct=100*(r["l2_read"]-timed-preload)/timed,
                         dram_delta_pct=100*(r["dram_read"]-dram)/timed))
    require(len(rows) == 30, "panel coverage")
    return rows


def score(root, timed, predictor, out):
    for filename in ("origins.csv", "winners.txt", "pair.cu", "winners.cuh", "inputs.sha256"):
        require((root/filename).read_bytes() == (timed/filename).read_bytes(), "different trace probe")
    checks = {}
    for path in (root, timed):
        for r in read(path / "order.csv"):
            if r["mode"] in ("1", "2", "3"):
                for k in ("i_digest", "a_digest"):
                    if int(r[k]):
                        require(checks.setdefault((r["case"], k), r[k]) == r[k], "cross-device digest")
    raw = list(counters(root))
    origins = read(root / "origins.csv")
    require(len(raw) == 42 and len(checks) == 28 and len(origins) == 14, "trace coverage")
    observed, _, controls = observations(timed, "winners")
    traffic = {}
    for j, origin in enumerate(origins):
        name = origin["case"]
        group = raw[3*j:3*j+3]
        require(all(r["case"] == name for r in group), "profile order")
        amounts = {}
        for r, k in zip(group, ("i", "a", "joint"), strict=True):
            for port in ("l2", "dram"):
                amounts[k+"_proxy_"+port] = r[port+"_read"]+r[port+"_write"]
        for p in ("l2", "dram"):
            alone = amounts["i_proxy_"+p]+amounts["a_proxy_"+p]
            amounts[p+"_excess_pct"] = 100*(amounts["joint_proxy_"+p]/alone-1)
        traffic[name] = dict(case=name, **amounts)
    for case in observed:
        # Pass solo offers only. Joint counts stay in a separate diagnostic table.
        case.update({k:v for k, v in traffic[case["case"]].items() if k.startswith(("i_", "a_"))})
    records = evaluate(observed, {}, predictor, ["equal_client_frozen", "per_source_frozen"])
    write(out / "trace-scores.csv", records)
    write(out / "trace-controls.csv", controls)
    write(out / "trace-metrics.csv", list(metrics(records)))
    write(out / "trace-traffic.csv", list(traffic.values()))
    write(out / "trace-counters.csv", raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels", type=Path)
    p.add_argument("trace5080", type=Path)
    p.add_argument("trace5090", type=Path)
    p.add_argument("predictor", type=Path)
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    opt.out.mkdir()
    write(opt.out / "panels.csv", panels(opt.panels))
    score(opt.trace5080, opt.trace5090, opt.predictor.resolve(), opt.out)
