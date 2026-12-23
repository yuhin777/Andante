"""Validate production XRT launch logs and reduce independent full-head streams."""
import argparse
import json
import math
import statistics
from pathlib import Path


PROFILES = {
    # Main heads, Indexer heads, selected IDs per row.
    "csa": (64, 64, 512), "glm": (64, 32, 512), "ernie": (64, 64, 2048),
    "kimi": (96, 32, 2048), "mistral": (64, 32, 2048),
    "dots3": (128, 64, 2048), "axk2": (64, 64, 2048),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fields(line):
    pairs = [w.split("=", 1) for w in line.split() if "=" in w]
    require(len(dict(pairs)) == len(pairs), "duplicate field")
    return dict(pairs)


def timeline(completions):
    delta = [b-a for a, b in zip(completions, completions[1:])]
    require(len(delta) == 5 and all(x > 0 and math.isfinite(x) for x in completions + delta),
            "incomplete or non-increasing timeline")
    interior = delta[:4]
    return dict(completions=completions, fill=completions[0], interior=interior,
                span=completions[4]-completions[0], drain=delta[4], total=completions[5],
                cv=statistics.pstdev(interior)/statistics.mean(interior),
                minimum=min(interior), maximum=max(interior),
                max_to_min=max(interior)/min(interior),
                prefix_means=[statistics.mean(interior[:j]) for j in range(1, 5)])


def measure(lines, profile, mhz):
    require(profile in PROFILES and mhz == 40, "unsupported profile or CU clock")

    def single(tag):
        row, = [s for s in lines if s.startswith(tag + " ")]
        return fields(row)

    meta = single("CASE")
    n, length, size = (int(meta[k]) for k in ("requests", "history", "bytes"))
    require(tuple(int(meta[k]) for k in ("heads", "index", "k")) == PROFILES[profile],
            "full-head configuration required")
    require(n in (1, 2, 6) and int(meta["rows"]) == 4 and (1 << 24) <= size <= (1 << 32) and size % (64*n) == 0,
            "R4 or DDR aperture mismatch")
    require((n == 6 and length in (128*1024, 256*1024, 512*1024)) or
            (n == 2 and (profile, length) == ("csa", 90112)) or
            (n == 1 and profile in ("kimi", "dots3") and length == 8192), "unexpected case")
    host = single("TRANSPORT")
    require(host["bank"] == "0" and host["shell"] == "xilinx_u250_gen3x16_xdma_shell_4_1",
            "unexpected platform or memory")
    launches = [dict(name=line.split()[1], **fields(line))
                for line in lines if line.startswith("LAUNCH ")]
    labels = "ABCDEF"[:n]
    require(lines[-1].startswith("PASS "), "missing PASS")
    mode = lines[-1].split()[1]
    require(mode in ("native", "serial", "mixed") and lines[-1] == f"PASS {mode} complete stream DDR image",
            "missing successful full DDR readback")
    sequence = ([("native"+c, 0) for c in labels] if mode == "native" else
                [("scanA", 4)] + [("mixed"+c, 4) for c in labels[:-1]] + [("attend"+labels[-1], 0)])
    if mode == "serial":
        sequence = [(kind+c, rows) for c in labels for kind, rows in (("scan", 4), ("attend", 0))]
    one = any(line.startswith("PLAN ") for line in lines)
    if one:
        # All E8 Native profiles use two row CTAs per hart. The shorter
        # paired CSA simulation profile is outside this board matrix.
        ctas = n+1 if mode == "mixed" else 3*n-1
        rows = 0 if mode == "native" else 4*n
        sequence = [("one_"+mode, rows)]
        plan, = [line for line in lines if line.startswith("PLAN ")]
        require(plan == f"PLAN one_{mode} rows={rows} ctas={ctas}" and
                int(meta["watchdog"]) == 4000000000*n, "wrong batch plan or deadline")
        cmd, = launches
        require([int(cmd[k]) for k in ("ctas", "cta0", "cta1", "releases")] ==
                [ctas, ctas, ctas, 2*ctas], "incomplete batch retirement")
    require([(r["name"], int(r["rows"])) for r in launches] == sequence, "wrong launch order")
    hz = mhz * 1_000_000
    cycles, times = [], []
    previous = 0
    active = 0
    for r in launches:
        c = int(r["cycles"])
        complete = float(r["completed_s"])
        elapsed = float(r["start_to_idle_s"])
        require(0 < c <= int(meta["watchdog"]) and int(r["error"]) == int(r["addr"]) == 0 and
                int(r["drain"]) & 0x30303 == 0x30303, "invalid execution status")
        if mode != "native":
            require(int(r["tile_row"]) == int(r["id_head"]) == 0, "Folded error")
        code = float(r["code_h2d_s"])
        require(0 < code and c/hz <= elapsed and math.isfinite(complete) and
                code + elapsed <= complete-previous+1e-8,
                "inconsistent CU and host time")
        active += c
        previous = complete
        # A scan alone produces IDs. Only a launch with Main completes a request.
        if not r["name"].startswith("scan"):
            cycles.append(active)
            times.append(complete)
    up, down, wall = single("H2D"), single("D2H"), single("WALL")
    require(int(up["bytes"]) == int(down["bytes"]) == size, "incomplete transfer")
    transfer = float(up["seconds"])
    commands = float(wall["commands_s"])
    data = float(wall["data_to_data_s"])
    # A pre-command delay is possible. Bound the first command by its
    # non-overlapping code upload and Start-to-Idle interval. All later
    # intervals, including the first Main after a scan, are fully timed.
    first = launches[0]
    end = float(first["completed_s"])
    minimum = float(first["code_h2d_s"]) + float(first["start_to_idle_s"])
    download = float(down["seconds"])
    require(math.isfinite(data) and 0 < download and 0 < transfer and
            transfer + minimum <= end + 1e-8 and
            times[-1] - end + minimum <= commands + 1e-8 and
            commands + transfer + download <= data + 1e-8 and
            times[-1] + download <= data + 1e-8, "invalid transfer timeline")
    row = dict(mode=mode, profile=profile, history=length, requests=n, mhz=mhz, meta=meta,
               transport=host, device_cycles=active, device_seconds=active/hz,
               setup_seconds=float(single("SETUP")["seconds"]), h2d_seconds=transfer,
               d2h_seconds=float(down["seconds"]), commands_seconds=commands, data_seconds=data,
               code_upload_seconds=sum(float(r["code_h2d_s"]) for r in launches),
               launches=launches)
    if one:
        # Only the final completion is visible on this interface.
        row["single_command"] = True
    elif n == 6:
        # Host timestamps are taken immediately after observing Done and Idle.
        # The offset before C1 includes the initial data transfer. Remove it only
        # for the command-relative fill and total, never from interior intervals.
        observed = timeline([t-transfer for t in times])
        device = timeline(cycles)
        row.update(observed_seconds=observed, execution_cycles=device,
                   observed_prefix_rates=[1/t for t in observed["prefix_means"]],
                   active_prefix_rates=[hz/t for t in device["prefix_means"]],
                   requests_per_s=4/observed["span"], rows_per_s=16/observed["span"],
                   active_requests_per_s=4*hz/device["span"])
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("mhz", type=int, choices=(40,))
    args = parser.parse_args()
    print(json.dumps(measure(args.log.read_text().splitlines(), args.profile, args.mhz),
                     indent=2, allow_nan=False))
