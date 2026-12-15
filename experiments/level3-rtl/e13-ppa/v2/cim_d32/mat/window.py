"""Drive identical first-four-key D32 work through mapped graph controls."""
import argparse
from collections import Counter
import gzip
from pathlib import Path
import shutil
import sys
import json

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/x) for x in ("workload", "fused")]
from corpus import Evidence, csa, dots, restore_dots, token, require
from interleave import sweep
import activity
from power import ALL, pack, sha, save


def samples(e12, name, m, ungated=False):
    ev = Evidence(e12, name)
    image = restore_dots(ev) if name == "dots3" else None
    rows, access = [], Counter()
    for req in range(2):
        queries, keys, bounds = csa(req, ev.keys) if image is None else dots(image, req, ev.keys)
        assert min(bounds) >= 4
        for core in range(2):
            for sl in range(4):
                stream = []
                r = slice(sl*16, (sl+1)*16)
                for base in range(0, 4, m):
                    for row, h in sweep(64, m):
                        q = queries[64*(2*core+row)+h]
                        entries = []
                        mask = 0
                        for j in range(base, base+m):
                            k = keys[j]
                            x, y, _, _, _, active, a, b = [int(t, 16) for t in
                                token(q[r], k[r], q[64+sl], k[64+sl], True).split()]
                            mask |= y
                            entries.append((y, a | b<<13 | active<<26))
                        mask = sum(15<<i for i in range(0, 128, 4)
                                   if ungated or (mask>>i & 7))
                        for off, (y, z) in enumerate(entries):
                            stream.append((x & mask, y, z, off == 0, mask))
                assert len(stream) == 512
                for t, (q, k, z, read, mask) in enumerate(stream):
                    if read:
                        prev = stream[t-1][0]
                        for i in range(0, 128, 4):
                            access[prev>>i & 15, q>>i & 15, int(bool(mask>>i & 1))] += 1
                rows.append(stream)
    assert sum(access.values()) == 512*16*32//m
    return rows, sorted([*code, n] for code, n in access.items())


def measure(sim, streams, pulse, m):
    evaluate, pins, ff, loads, nr, ns = sim
    assert (nr, ns) == (128, 32)
    hist = {k:[0, 0] for k in pins}
    states = [[pack([s[t][i] for s in streams]) for i in range(3)] for t in range(512)]
    v = {y: ALL for y in ff}
    old = None
    # Warm a repeating 512-cycle trace, then include exactly one wrap.
    for t in range(-5, 515):
        resp, k, answer = states[t % 512]
        nextk = states[(t+1) % 512][1]
        v.update(read_i=ALL, load_key_i=ALL if (t+1) % 128 == 0 or m>1 or t == -5 else 0)
        v.update({f"key_i[{i}]":x for i, x in enumerate(nextk[:128])})
        for phase in ((False, True) if pulse else (True,)):
            v.update({f"response_i[{i}]":(x if phase else 0) for i,x in enumerate(resp[:128])})
            evaluate(v)
            if phase and t >= 0:
                assert [v[f"partial_o[{i}]"] for i in range(26)] + [v["active_o"]] == states[(t-3)%512][2][:27]
            if 0 <= t < 512:
                for name, h in hist.items():
                    h[0] += v[name].bit_count()
                    h[1] += (v[name]^old[name]).bit_count()
            old = v.copy()
        v = {y:ALL ^ v[d] for y, d in ff.items()}
    n = 16*512
    scale = (1+int(pulse))
    lines = ['(SAIFILE','(SAIFVERSION "2.0")','(DIRECTION "backward")','(DESIGN )','(DIVIDER /)',
             '(TIMESCALE 1 ps)',f'(DURATION {n*3333})','(INSTANCE dut','(NET']
    sub = []
    for name, pin in pins.items():
        ones, tc = hist[name]
        assert tc%2 == 0, name
        t1 = round(ones*3333/scale)
        val = f"(T0 {n*3333-t1})(T1 {t1})(TX 0)(TC {tc})(IG 0)"
        if "/" in pin:
            inst, p = pin.split("/")
            sub.append(f"(INSTANCE {inst} (NET ({p} {val})))")
        else:
            lines.append(f"({pin} {val})")
    return "\n".join(lines + [")"] + sub + ["))",""]), dict(
        cycles=n, phases=scale, k_flips=sum(hist[f"key_i[{i}]"][1] for i in range(128)),
        q_tc=[hist[f"response_i[{i}]"][1] for i in range(128)], pins=len(pins),
        clock_ff=loads["clk"], loads_ff=[loads[f"response_i[{i}]"] for i in range(128)])


def stage(e12, root, mapped, dest, modes, ablate=False):
    dest.mkdir()
    art = Path(str(mapped)+".reports")/"artifacts/reports"
    for file in ("technology.py", "reference.json"):
        shutil.copyfile(mapped/file, dest/file)
    shutil.copyfile(activity.power.HERE/"power.py", dest/"power.py")
    library = activity.power.library(root/"20261214-v2-timing-closure/t3-andante-map-a/work")
    options = [(mode, activity.CASES[mode], art) for mode in modes]
    if ablate:
        prior = root/"20261215-v2-cim-d32/digital/ob4-cim-d32-hold-1215a.reports/artifacts/reports"
        # These registered digital controls have the same data port and 532 FF
        # as held_mask. Their single read-enable output is a direct assignment.
        options += [(15, name, prior) for name in ("held_c12","held_factored","held_three")]
    for mode, label, art in options:
        require(mode in (15, 20, 21, 22, 23, 26, 27), "Only four-bit interfaces")
        folder = art/label
        net = gzip.decompress((folder/"local8/netlist.v.gz").read_bytes())
        (dest/(label+".v")).write_bytes(net)
        graph = activity.graph(net.decode(), library, mode)
        for w in ("csa", "dots3"):
            schemes = (("h1",1),("p1",1),("u1",1),("h2",2),("h4",4))
            if ablate:
                schemes = (("u1",1),) if mode==15 else (("h1",1),)
            for scheme, m in schemes:
                name = "_".join((label,w,scheme))
                streams, reads = samples(e12, w, m, scheme=="u1")
                text, summary = measure(graph, streams, scheme=="p1", m)
                summary.update(reads=reads, m=m, workload=w, mode=mode)
                save(dest/(name+".json"),summary)
                (dest/(name+".saif")).write_text(text)
                # The selected context register is in the graph. The K mux is
                # external. Avoid charging a fictitious macro load for each K.
                tcl = (folder/"screen.tcl").read_text().split("check_setup")[0].replace(
                    "work/netlist.v",label+".v")
                tcl += f"""set_load 0 [get_ports steer_o*]
read_saif -scope dut {name}.saif
report_activity_annotation -report_annotated > reports/{name}/coverage.rpt
report_power -digits 9 > reports/{name}/power.rpt
"""
                (dest/(name+".tcl")).write_text(tcl)
                print(name, summary["pins"], summary["k_flips"], flush=True)
    save(dest/"lock.json",{f.name:sha(f) for f in dest.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("e12", "root", "mapped", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--modes", type=int, nargs="+", default=[20, 21])
    p.add_argument("--ablate", action="store_true")
    a = p.parse_args()
    stage(a.e12, a.root, a.mapped, a.dest, a.modes, a.ablate)
