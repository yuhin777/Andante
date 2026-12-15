"""Pair gate activity with measured conditional read energy, excluding shared costs."""
from pathlib import Path
import sys
import json
from hashlib import sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"spice"))
from lane import RAW_FF


def get(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


class Mat:
    """Per-bit additive fit. Validate against held mixed previous words."""
    def __init__(self, samples, mode, depth):
        tbl = {}
        for r in samples:
            cfg = r["cfg"]
            if cfg["mode"] != mode or cfg["rows"] != depth:
                continue
            assert r["valid"]
            key = cfg["q"] if cfg["b"] else -1
            old = cfg.get("old", [None])[0]
            tbl[key, old] = r["total_fj"]
        assert len(tbl) == 55
        self.tbl = tbl
        d0 = tbl[0,15] - tbl[0,0]
        self.delta = [tbl[1<<j,15] - tbl[1<<j,0] - d0 for j in range(4)]
        self.down = d0 / 4
        self.worst = max(abs(e-self.dynamic(q, old)) for (q,old), e in tbl.items()
                         if old is not None and old != 0)

    def dynamic(self, q, old):
        if old is None:
            return self.tbl[q,None]
        return self.tbl[q,0] + self.down * old.bit_count() + sum(
            d for j,d in enumerate(self.delta) if q >= 0 and ((q & old) >> j & 1))

    def energy(self, spec, pulse):
        rows = spec["reads"]
        n = spec["cycles"]
        assert sum(c for old,q,en,c in rows) * spec["m"] == 32*n
        base = sum(self.dynamic(q if en else -1,None if pulse else old)*c
                   for old,q,en,c in rows) / n
        # The nominal high-edge input load is already in the circuit deck.
        # Apply a first-order *difference* only. Do not charge both.
        corr = sum(.49*(cap-RAW_FF[i%4])*spec["q_tc"][i]/2/n
                   for i, cap in enumerate(spec["loads_ff"]))
        return round(base+corr,6), round(corr,6)


def read(root, src, job, mats):
    bundle = root/(job+".reports")
    out = bundle/"artifacts/reports"
    lock = get(src/"lock.json")
    assert lock == get(out/"lock.json")
    assert all(digest(src/k) == d for k,d in lock.items())
    manifest = get(bundle/"artifact-manifest.json")
    assert manifest["status"] == "verified"
    assert all(digest(bundle/"artifacts"/f) == r["sha256"] for f,r in manifest["files"].items())
    assert get(bundle/"run.json")["state"] == "succeeded"
    for folder in sorted(p for p in out.iterdir() if p.is_dir()):
        name = folder.name
        a = get(src/(name+".json"))
        assert a["pins"] == int((folder/"coverage.rpt").read_text().split()[1])
        watts = [float(x) for x in next(l for l in (folder/"power.rpt").read_text().splitlines()
                 if l.startswith("Total")).split()[1:5]]
        assert abs(sum(watts[:3])-watts[3])<1e-10
        clk = a["clock_ff"]*.49
        gate = watts[3]*3333000 + clk
        result = dict(gate_fj=gate, clock_fj=clk, cell_output_switching_fj=watts[1]*3333000,
                      leakage_fj=watts[2]*3333000, internal_fj=watts[0]*3333000,
                      m=a["m"], cycles=a["cycles"], k_flips=a["k_flips"], q_flips=sum(a["q_tc"]))
        for mat, cost in mats.items():
            f, corr = cost.energy(a, name.endswith("p1"))
            result[mat] = dict(read_fj=f, load_delta_fj=corr, subtotal_fj=f+gate)
        yield name, result


def main(root):
    samples = list(map(json.loads, (root/"mat/data.jsonl").read_text().splitlines()))
    assert len(samples)==220
    mats = {f"{tech}_{n}":Mat(samples, name,n)
            for tech,name in [("6T","raw6"),("8T","raw")] for n in (16,128)}
    cases={}
    for src,job in (("dense1","ob4-cim-dense-1215a"),("dense2","ob4-cim-dense-1215b"),
                    ("dense3","ob4-cim-dense-1215c")):
        for name, row in read(root, root/src, job, mats):
            assert name not in cases
            cases[name] = row
    assert len(cases) == 48
    for name, row in cases.items():
        refname = name.rsplit("_",1)[0]+"_h1"
        if refname not in cases:
            assert name.endswith("_u1")
            refname = "held_mask_" + name.rsplit("_",2)[1] + "_u1"
        row["reference"] = refname
        ref = cases[refname]
        for mat in mats:
            d=row[mat]["subtotal_fj"] - ref[mat]["subtotal_fj"]
            row[mat].update(delta_fj=d)
            if row["m"]>1:
                # Incremental unmodeled overhead per D32 divided by (1-1/m)
                # must also be recovered by avoided Q access cost.
                row[mat].update(extra_per_read_to_break_even_fj=d/(1-1/row["m"]))
    print(json.dumps(dict(cases=cases, worst_fit_fj_per_lane={
        k:v.worst for k,v in mats.items()}), indent=2, allow_nan=False))


if __name__=="__main__":
    main(Path(sys.argv[1]))
