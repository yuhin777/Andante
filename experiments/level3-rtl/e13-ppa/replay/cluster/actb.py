"""Replay a complete ACT-B capture, its recurring launch and the subsequent parked cluster."""

import argparse
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import windows
from tables import make, technology

HERE = Path(__file__).resolve().parent
TOP = "openbpu4_cluster_top"
PHASES = ("pair", "stage", "idle")
# The absolute service slot and all three READY masks must return to their initial phase.
READY_PERIOD = 175_000


def load(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(ports):
    """Only admit the capture ABI used by the clock-running idle continuation."""
    check(ports["module"] == TOP and ports["clock"] == "clk"
          and ports["version"] == 1 and ports["fields"] == ["drive", "observed", "mask"]
          and (ports["period_ps"], ports["slot_ps"]) == (3333, 5000), "ACT-B format")
    required = {
        "input": {
            "rst_n": (0, 1), "launch_clear_i": (1, 1), "core_run_en_i": (2, 1),
            "preload_drained_i": (3, 1), "preload_err_valid_i": (4, 1),
            "iram_preload_we_i": (368, 1), "m_axi_arready": (445, 1),
            "m_axi_rvalid": (446, 1), "m_axi_awready": (966, 1),
            "m_axi_wready": (967, 1), "m_axi_bvalid": (968, 1),
        },
        "output": {
            "cluster_done_o": (889, 1), "first_err_o": (890, 4),
            "cores_idle_o": (3327, 2), "l1d_drained_o": (3329, 2),
            "engines_idle_o": (3331, 10), "l2_drained_o": (3341, 1),
            "m_axi_arvalid": (3470, 1), "m_axi_rready": (3552, 1),
            "m_axi_awvalid": (3553, 1), "m_axi_wvalid": (3635, 1),
            "m_axi_bready": (4213, 1),
        },
    }
    result = {"module": TOP}
    for kind, width in (("input", 975), ("output", 4214)):
        bit = 0
        fields = []
        for port in ports["ports"][kind]:
            name, size = port["name"], port["width"]
            check(port["lsb"] == bit and size > 0, f"non-contiguous port {name}")
            check(required[kind].pop(name, (bit, size)) == (bit, size), f"idle pin {name}")
            fields.append([name, size])
            bit += size
        check(not required[kind] and bit == width == ports["widths"][kind], f"{kind} geometry")
        result[kind + "s"] = fields[::-1]
    return result


def check_idle(path, parent_steps, warmup, span, nets):
    """Recheck the engine's block evidence before accepting a parked activity file."""
    check(warmup > 0 and span > 0 and span % READY_PERIOD == 0, "idle service period")
    with path.open() as stream:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream, delimiter="\t")]
    check(len(rows) == 4, "expected settling block and three idle blocks")
    start = parent_steps
    for i, row in enumerate(rows):
        length = span if i else warmup
        check(row["block"] == i and row["start"] == start and row["limit"] == start + length
              and row["nets"] == nets and row["status_checks"] == row["steps"] == length
              and 3475 <= row["qualified_end_bits"] <= 4214 and row["bank_reads"] == length * 2
              and row["pending_end"] == row["bank_writes"] == 0,
              f"invalid idle evidence in block {i}")
        if i:
            stable = ("toggling", "transitions", "high", "qualified_end_bits")
            check(row["ff_transitions"] == 0 and row["transitions"] > 0
                  and all(row[k] == rows[1][k] for k in stable), "unstable idle")
        start += length


def graph_info(path, summary):
    with path.open() as stream:
        nets, pi, po, ff, comb, banks = map(int, stream.readline().split())
    check((pi, po) == (975, 4214), "cluster width")
    expected = Counter(summary["logic"]["cell_counts"])
    expected["BUFx4_ASAP7_75t_R"] += summary["buffers"]
    expected.update(summary.get("repair_cells", {}))
    with Path(str(path) + ".counts").open() as stream:
        counts = {name: int(n) for name, n in map(str.split, stream)}
    check(expected == counts and ff == summary["logic"]["flops"]
          and banks == sum(summary["banks"].values())
          and ff + comb + banks == sum(counts.values()), "graph inventory")
    return dict(state_nets=nets, flops=ff, comb=comb, banks=banks,
                graph=technology.digest(path), netlist=summary["netlist_sha256"])


def check_map(arm, summary, inputs, model, repair):
    files = load(inputs)
    build = inputs.with_name("build.json")
    check(technology.digest(inputs) == summary["inputs_sha256"]
          and technology.digest(build) == files["build.json"]
          and technology.digest(model) == files["bound/banks.json"]
          and technology.digest(repair) == summary["repair_sha256"], "map input digest")
    expected = dict(target="cluster", top=TOP, arm=arm, buffered=True, case="nominal",
                    period_ps=3333, banks=summary["banks"])
    check(expected.items() <= load(build).items(), "map configuration")
    check(not summary["bank_service_over_period"], "bank service")
    check(summary["banks"].get("l2tag") == 1 and
          bool(summary["banks"].get("query")) == (arm == "andante"), "wrong map arm")


def replay(capture, mapped, out, warmup, span):
    """Create one arm's replay. Each output directory must be new."""
    w = windows.definition(capture)
    check(warmup > 0 and span > 0 and span % READY_PERIOD == 0, "idle service period")
    pins = manifest(load(capture / "ports.json"))
    netlist = mapped / "work/netlist.v"
    model = mapped / "bound/banks.json"
    summary = load(mapped / "reports/summary.json")
    check_map(w["arm"], summary, mapped / "inputs.json", model, mapped / "reports/repair.json")
    check(technology.digest(netlist) == summary["netlist_sha256"], "mapped netlist")

    out.mkdir()
    for phase in PHASES:
        (out / phase).mkdir()
    technology.save(out / "pins.json", pins)
    technology.save(out / "summary.json", summary)
    make(pins, load(model), out / "tables")
    common = [netlist, out / "tables/cells.txt", out / "tables/pins.txt",
              out / "tables/banks.txt", TOP]
    with TemporaryDirectory(dir=out) as scratch:
        tmp = Path(scratch)
        graph = tmp / "graph.txt"
        trace = tmp / "cluster.bin"
        with gzip.open(capture / "cluster.bin.gz", "rb") as src, trace.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        check(technology.digest(trace) == w["trace_sha256"], "capture hash")
        for tool in ("graph", "event", "sinks"):
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                            HERE / f"{tool}.cpp", "-o", tmp / tool], check=True)
        subprocess.run([tmp / "graph", *common, graph], check=True)
        info = graph_info(graph, summary)
        info.update(trace_sha256=w["trace_sha256"], pins_sha256=technology.digest(out / "pins.json"),
                    bank_model_sha256=technology.digest(model))
        pair = out / "pair"
        result = subprocess.run([
            tmp / "event", graph, trace, pair / "activity.tc", "0", str(w["samples"]),
            str(w["begin"]), str(w["end"]), pair / "banks.tsv", "--xor",
            "--stage", str(w["first"]), str(w["limit"]), out / "stage",
            "--idle", str(w["reset_samples"]), str(warmup), str(span), out / "idle",
        ], stdout=subprocess.PIPE, text=True, check=True)
        (out / "event.log").write_text(result.stdout)
        match = re.search(r"PASS (\d+) samples, (\d+) checked bits, (\d+) priced intervals", result.stdout)
        check(match and tuple(map(int, match.groups())) ==
              (w["samples"], w["qualified_bits"], w["end"] - w["begin"]), "trace coverage")
        check_idle(out / "idle/stability.tsv", w["total_steps"], warmup, span, info["state_nets"])
        for phase in ("pair", "stage"):
            windows.check_banks(capture, out / phase / "banks.tsv", phase)

        for phase, steps in zip(PHASES, (w["total_steps"], w["steps"], span)):
            d = out / phase
            tc = d / "activity.tc"
            with (d / "receivers.tsv").open("w") as dest:
                subprocess.run([tmp / "sinks", *common, tmp / "check", tc, str(steps)],
                               stdout=dest, check=True)
            check(technology.digest(tmp / "check") == info["graph"], "receiver graph mismatch")
            record = dict(info, steps=steps, tc_sha256=technology.digest(tc),
                          bank_sha256=technology.digest(d / "banks.tsv"),
                          sinks_sha256=technology.digest(d / "receivers.tsv"))
            if phase == "pair":
                record["observations"] = w["qualified_bits"]
                parent = record["tc_sha256"]
            else:
                record["parent_tc"] = parent
                if phase == "stage":
                    record.update(label=w["label"], segment=[w["first"], w["limit"]])
                else:
                    record.update(warmup=warmup, parent_steps=w["total_steps"],
                                  stability_sha256=technology.digest(d / "stability.tsv"))
            technology.save(d / "measure.json", record)
    technology.save(out / "windows.json", w)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Verified full ACT-B capture directory")
    parser.add_argument("mapped", type=Path, help="Matching repaired cluster map directory")
    parser.add_argument("output", type=Path, help="New activity directory")
    parser.add_argument("--warmup", type=int, default=1024, help="Unpriced parked ticks")
    parser.add_argument("--idle-steps", type=int, default=READY_PERIOD,
                        help="Ticks per idle block, an integer multiple of the READY period")
    args = parser.parse_args()
    replay(args.capture, args.mapped, args.output, args.warmup, args.idle_steps)
