"""Validate independent timing and NCU passes of the fixed 84-SM probe."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

from design import cases, lines

MIB = 1 << 20
SOLO_I, SOLO_A, JOINT, STAGGER, SERIAL_IA, SERIAL_AI, MATH_A, MATH_I = range(1, 9)
MODES = ("", "I", "A", "joint", "stagger", "IA", "AI", "math_A", "math_I")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(s for s in stream if path.name != "counters.csv" or s.startswith('"')))


def write(path, rows):
    rows = list(rows)
    require(rows, path)
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def duration(r, side):
    return r[side+"_end"] - r[side+"_start"]


def elapsed(r):
    return max(r["i_end"], r["a_end"]) - min(r["i_start"], r["a_start"])


def overlap(r):
    return max(0, min(r["i_end"], r["a_end"]) - max(r["i_start"], r["a_start"]))


def mad(samples):
    center = median(samples)
    return median(abs(s / center - 1) * 100 for s in samples)


def metadata(c, board):
    capacity = {"5080": 64, "5090": 96}[board]
    scale = c.scanner_mib // 4
    return dict(case=c.name, panel=c.name.split("-")[0], scale_mib=scale,
                nominal=c.main_mib/scale, wc=c.main_mib/capacity,
                reuse_wc=c.main_mib/(capacity*c.slices), split=c.split,
                scanner_mib=c.scanner_mib, main_mib=c.main_mib, laps=c.laps,
                slices=c.slices, stride=c.stride, scanner_fmas=c.scanner_fmas, main_fmas=c.main_fmas)


def parse(path, cohort, board, kind, digests):
    b, split, acquisition, seed = (path/"args.txt").read_text().split()
    require((b, split, acquisition) == (board, cohort, kind), "wrong acquisition")
    require(list(lines(cohort, int(seed))) == (path/"design.txt").read_text().splitlines(), "design drift")
    for f in ("run.sh", "cache.cu", "design.py"):
        require((Path(__file__).parent/f).read_bytes() == (path/f).read_bytes(), f"source drift in {f}")
    design = {c.name: c for c in cases(cohort, int(seed))}
    profile = kind == "profile"
    pilots = defaultdict(list)
    grouped = defaultdict(list)
    ports = {}
    for file in (["pilot", "order"] if profile else ["time"]):
        rows = read(path/(file+".csv"))
        if file == "order":
            require([(r["case"], int(r["mode"])) for r in rows] ==
                    [(case, mode) for case in design for mode in range(1, 9)], "profiler order")
        for raw in rows:
            name = raw.pop("case")
            r = {k: int(v) for k, v in raw.items()}
            mode, rep = r["mode"], r["rep"]
            if name not in design:
                require(not profile and name in ("L2_pre", "L2_post", "DRAM_pre", "DRAM_post")
                        and mode == SOLO_I and r["unique_sm"] == 84, "unknown calibration grid")
                ports.setdefault(name, []).append(r)
                continue
            c = design[name]
            require(1 <= mode <= 8 and r["unique_sm"] ==
                    {SOLO_I: c.split, SOLO_A: 84-c.split}.get(mode, 84), "active SM count")
            require((file != "pilot" or rep < 0) and (file != "order" or rep == 0), "bad profile ID")
            for side, solo, math in (("i", SOLO_I, MATH_I), ("a", SOLO_A, MATH_A)):
                ts = [r[side+k] for k in ("_start", "_last_start", "_first_end", "_end")]
                if mode in (SOLO_I, SOLO_A) and mode != solo:
                    require(not any(ts), "inactive timestamps")
                    continue
                require(ts[0] <= ts[1] < ts[3] and ts[0] < ts[2] <= ts[3], "invalid span")
                if mode != math:
                    value = r[side+"_digest"]
                    require(digests.setdefault((name, side), value) == value, "cross-mode work digest")
            if mode == SERIAL_IA:
                require(r["a_start"] >= r["i_end"], "I then A overlap")
            if mode == SERIAL_AI:
                require(r["i_start"] >= r["a_end"], "A then I overlap")
            if rep < 0:
                require(mode in (SOLO_I, SOLO_A), "unexpected pilot mode")
                pilots[name, mode].append(r)
            else:
                grouped[name, mode].append(r)
    if profile:
        offsets = [line.split() for line in (path/"offsets.txt").read_text().splitlines()]
        require(len(offsets) == len(design), "wrong pilot count")
    for j, (name, c) in enumerate(design.items()):
        base = []
        for mode, side in ((SOLO_I, "i"), (SOLO_A, "a")):
            rows = pilots[name, mode]
            require([r["rep"] for r in rows] == [-3, -2, -1], "missing pilot")
            base.append(median(duration(r, side) for r in rows))
        if profile:
            require(offsets[j] == [name, *map(str, base)], "replay offsets")
        lag = int(c.delay_pct * base[c.delay_pct < 0] / 100)
        for mode in range(1, 9):
            rows = grouped[name, mode]
            require([r["rep"] for r in rows] == list(range(1 if profile else 21)), "repetition coverage")
            for r in rows:
                require(r["lag_ns"] == (lag if mode == STAGGER else 0)
                        and r["control_ns"] == {MATH_I: base[0], MATH_A: base[1]}.get(mode, 0),
                        "pilot agreement")
    return design, grouped, ports


def observations(path, cohort, board, digests):
    design, data, raw_ports = parse(path, cohort, board, "time", digests)
    ports, controls, timed = {}, [], []
    for name, samples in raw_ports.items():
        require([r["rep"] for r in samples] == list(range(-3, 21)), "ceiling sample count")
        spans = [duration(r, "i") for r in samples if r["rep"] >= 0]
        ports[name] = (21*48 if name.startswith("L2") else 378)*MIB/median(spans)
        ports[name+"_mad_pct"] = mad(spans)
    require(len(ports) == 8, "ceiling coverage")
    for name, c in design.items():
        meta = metadata(c, board)
        obs = {m: data[name, m] for m in range(1, 9)}
        solo_i, solo_a = ([duration(r, s) for r in obs[m]] for m, s in ((SOLO_I, "i"), (SOLO_A, "a")))
        ti, ta = median(solo_i), median(solo_a)
        meta.update(solo_i_ns=ti, solo_a_ns=ta)
        ctrl = dict(**meta, i_mad_pct=mad(solo_i), a_mad_pct=mad(solo_a))
        for mode in (SERIAL_IA, SERIAL_AI, MATH_A, MATH_I):
            row, label = obs[mode], MODES[mode]
            for side, base in (("i", ti), ("a", ta)):
                if mode == (MATH_I if side == "i" else MATH_A):
                    continue
                ctrl[f"{label}_{side}"] = median(duration(r, side) for r in row)/base
            if mode in (SERIAL_IA, SERIAL_AI):
                ctrl[label+"_ns"] = median(map(elapsed, row))
                ctrl[label+"_gap_ns"] = median(elapsed(r)-duration(r, "i")-duration(r, "a") for r in row)
        controls.append(ctrl)
        for mode in (JOINT, STAGGER):
            rows = obs[mode]
            di, da = (median(duration(r, k) for r in rows) for k in "ia")
            spans = list(map(elapsed, rows))
            lag = rows[0]["lag_ns"]
            timed.append(dict(**meta, mode=mode, lag_pct=0 if mode == JOINT else c.delay_pct, lag_ns=lag,
                              joint_i_ns=di, joint_a_ns=da, index=di/ti, main=da/ta,
                              elapsed=median(spans), elapsed_mad_pct=mad(spans),
                              actual_overlap_ns=median(map(overlap, rows)),
                              overlap_samples=sum(overlap(r) > 0 for r in rows),
                              overlap_fraction=median(overlap(r)/min(duration(r, k) for k in "ia") for r in rows),
                              start_error_ns=max(abs(r["a_start"]-r["i_start"]-lag) for r in rows),
                              start_span_ns=max(r[k+"_last_start"]-r[k+"_start"] for r in rows for k in "ia")))
    return ports, controls, timed


def counters(path, cohort, digests):
    design, data, _ = parse(path, cohort, "5080", "profile", digests)
    units, *raw = read(path/"counters.csv")
    require(len(raw) == len(data), "NCU missing grid")
    result = {}
    for j, ((name, mode), (t,)) in enumerate(data.items()):
        c, r = design[name], raw[j]
        require(int(r["ID"]) == j and r["Kernel Name"].startswith("pair(")
                and r["Grid Size"] == "(84, 1, 1)" and r["Block Size"] == "(512, 1, 1)"
                and "5080" in r["device__attribute_display_name"], "NCU order or device")
        values = {}
        for port, prefix, scale in (("l2", "lts__t_sectors", 32), ("dram", "dram__bytes", 1)):
            for op in ("read", "write"):
                metric = f"{prefix}_op_{op}.sum"
                require(units[metric] == ("sector" if scale == 32 else "byte"), "NCU units")
                values[port+"_"+op] = int(r[metric])*scale
            values[port] = values[port+"_read"] + values[port+"_write"]
        payload = MIB*((mode not in (SOLO_A, MATH_I))*c.scanner_mib +
                       (mode not in (SOLO_I, MATH_A))*c.main_mib*c.laps)
        result[name, mode] = dict(**metadata(c, "5080"), mode=mode, label=MODES[mode], range_id=j,
                                  lag_ns=t["lag_ns"], profile_overlap_ns=overlap(t),
                                  profile_i_ns=duration(t, "i"), profile_a_ns=duration(t, "a"),
                                  profile_passes=int(r["profiler__replayer_passes"]), payload=payload,
                                  l2_read_delta_pct=100*(values["l2_read"]/payload-1), **values)
    return result


def deltas(raw):
    for (name, mode), row in raw.items():
        if mode not in (JOINT, STAGGER):
            continue
        for serial in (SERIAL_IA, SERIAL_AI):
            result = dict(case=name, panel=row["panel"], wc=row["wc"], scale_mib=row["scale_mib"],
                          mode=mode, order=MODES[serial], profile_overlap_ns=row["profile_overlap_ns"])
            for port in ("l2", "dram"):
                i, a, s, j = (raw[name, m][port] for m in (SOLO_I, SOLO_A, serial, mode))
                for key, value in dict(i=i, a=a, serial=s, joint=j, history=s-i-a,
                                       overlap=j-s, excess=j-i-a).items():
                    result[port+"_"+key] = value
                    if key in ("history", "overlap", "excess"):
                        result[port+"_"+key+"_pct"] = 100*value/(i+a)
            yield result
