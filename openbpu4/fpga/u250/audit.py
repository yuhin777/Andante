"""Check routed evidence and bind the packaged U250 partition to its verified DCP."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from uuid import UUID
import xml.etree.ElementTree as ET

INTERFACE = "a8880c2311a2a42b5fb76899d385acee"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def crossings(text, cu):
    """Fail on waived entries, CU critical paths or unclassified critical paths."""
    summary = {(rule, severity): int(n) for rule, severity, n in
               re.findall(r"^(CDC-\d+)\s+(\w+)\s+(\d+)\s+", text, re.M)}
    seen = Counter()
    critical = active = 0
    src = dst = ""
    for line in text.splitlines():
        fields = line.split()
        if line.startswith("Source Clock:"):
            src = fields[-1]
        if line.startswith("Destination Clock:"):
            dst = fields[-1]
        if len(fields) < 4 or not fields[0].isdigit() or not fields[1].startswith("CDC"):
            continue
        rule, level = fields[1:3]
        seen[rule, level] += 1
        a, b, waived = fields[-3:]
        require(src and dst and waived == "N", "missing clock or waived crossing")
        if cu in (src, dst):
            active += 1
            require(level != "Critical", "critical CU clock crossing")
        if level == "Critical":
            critical += 1
            shell = "/ulp/" not in a+b and a.startswith("level0_i/blp/") and (
                b.startswith("level0_i/blp/") or "/plp/" in b)
            throttle = rule == "CDC-13" and all("/ulp/ss_ucs/" in k for k in (a, b)) and "clock_throttling" in b
            calib = rule == "CDC-1" and "calDone_gated_reg" in a and "ip_data_ddr4_calib_complete" in b
            require("/openbpu4_xrt_1/" not in a+b and (shell or throttle or calib), line)
    require(active and seen == summary, "incomplete CDC report")
    return critical


def route(root):
    directory = root / "route"
    text = (directory / "routed-timing.rpt").read_text()
    values = re.search(r"WNS\(ns\).*WPWS\(ns\).*\n[ -]*\n([0-9. -]+)", text)
    require(values, "missing timing summary")
    stats = list(map(float, values[1].split()))
    require(len(stats) == 12 and min(stats) >= 0 and min(stats[3::4]) > 0 and
            stats[1::4] == stats[2::4] == [0]*3, "failing or empty timing domain")
    status = (directory / "routed-status.rpt").read_text()
    nets = {k: int(n) for k, n in re.findall(r"# of (.*?)\.+\s*:\s*(\d+)\s*:", status)}
    require(nets["routable nets"] == nets["fully routed nets"] > 0 and
            nets["nets with routing errors"] == 0, "incomplete routing")
    facts = dict(row.split("\t", 1) for row in (directory / "clocks.tsv").read_text().splitlines())
    require(facts["DCP_SHA256"] == digest(directory / "routed.dcp"), "clock proof DCP")
    require(float(facts["SHELL_PERIOD"]) == 20 and float(facts["KERNEL_PERIOD"]) == 25 and
            facts["CU_TIMED_CORES"] == "0 1", "actual clocks")
    for name in ("CORE0", "CORE1", "KERNEL"):
        require(facts[name+"_PROVEN"] == "1" and all(
            0 <= float(facts[name+"_"+mode]) < math.inf for mode in ("SETUP", "HOLD")), name)
    if (root / "arm").read_text().strip() == "andante":
        with (directory / "query.tsv").open() as stream:
            paths = list(csv.DictReader(stream, delimiter="\t"))
        rams = {row["ram"] for row in paths}
        require(len(rams) == 16 and len(paths) == 64 and
                {(row["ram"], row["direction"], row["delay"]) for row in paths} ==
                {(ram, d, t) for ram in rams for d in ("in", "out") for t in ("min", "max")},
                "incomplete Query coverage")
        for row in paths:
            require(row["ref"] == "RAMB36E2" and row["start"] and row["end"] and
                    row["source_clock"] == row["target_clock"] == facts["KERNEL_CLOCK"] and
                    0 <= float(row["slack"]) < math.inf, "Query timing")
    skew = (directory / "routed-skew.rpt").read_text()
    slacks = re.findall(r"^Slack \(MET\)\s+:\s+([-0-9.]+)ns", skew, re.M)
    require("VIOLATED" not in skew and slacks and len(slacks) == skew.count("Slack (MET)")
            and min(map(float, slacks)) >= 0, "bus skew")
    for name in ("routed-drc.rpt", "bitchecks.rpt"):
        report = (directory / name).read_text()
        require(("Violations found:" in report or "No violations" in report) and
                not re.search(r"^\|\s*\S+\s*\|\s*(?:Critical Warning|Error)\s*\|", report, re.M | re.I),
                name)
    count = crossings((directory / "routed-cdc.rpt").read_text(), facts["KERNEL_CLOCK"])
    print(f"Route checks passed. Review {count} platform Critical CDC entries before board use.")


def arguments(path, protocol):
    doc = ET.parse(path)
    kernel, = doc.findall(".//kernel")
    require(kernel.get("name") == "openbpu4_xrt" and kernel.get("hwControlProtocol") == protocol, path)
    if protocol == "ap_ctrl_none":
        unit, = kernel.findall(".//instance")
        require(unit.get("name") == "openbpu4_xrt_1" and doc.find(".//core").get("target") == "bitstream",
                "embedded target")
    entries = kernel.findall(".//arg")
    args = {a.get("name"): (int(a.get("id")), int(a.get("offset"), 0), a.get("port")) for a in entries}
    require(len(args) == len(entries), "duplicate kernel arguments")
    return args


def image(root):
    arm = (root / "arm").read_text().strip()
    meta = root / "metadata"
    vpl = root / "_x/link/vivado/vpl"
    routed = digest(root / "route/routed.dcp")
    require(digest(vpl/"routed.dcp") == routed, "Vitis imported a different checkpoint")
    require(digest(vpl/".local/hw_platform/hw_bb_locked.dcp") ==
            digest_from_manifest(root/"link.sha256", "_x/link/vivado/vpl/.local/hw_platform/hw_bb_locked.dcp"),
            "platform changed")
    bit = meta / "partition.bit"
    bit_hash = digest(bit)
    require(bit.stat().st_size and bit_hash == digest(root/"_x/link/int/partial.bit"), "partition mismatch")
    _, sep, log = (vpl / "vivado.log").read_text().rpartition("Command: open_checkpoint routed.dcp")
    require(sep and "write_bitstream -cell level0_i/level1/level1_i/ulp " in log and
            "write_bitstream completed successfully" in log and
            not re.search(r"^(?:ERROR|CRITICAL WARNING):", log, re.M), "bitstream generation")
    info = (meta / "info.txt").read_text()
    require(all(token in info for token in ("xilinx_u250_gen3x16_xdma_4_1_202210_1", "--target hw",
            "--reuse_impl ", "--clock.freqHz 40000000:openbpu4_xrt_1.ap_clk")), "link command")
    uid = str(UUID(re.search(r"UUID \(xclbin\):\s+(\S+)", info)[1]))

    def section(name):
        return json.loads((meta/(name.upper()+".json")).read_text())[name]

    require(section("partition_metadata")["interfaces"] == [{"interface_uuid": INTERFACE}], "interface UUID")
    ips = section("ip_layout")["m_ip_data"]
    index, = [i for i, ip in enumerate(ips) if ip["m_type"] == "IP_KERNEL"]
    require(ips[index]["m_name"] == "openbpu4_xrt:openbpu4_xrt_1" and
            ips[index]["m_ip_control"] == "AP_CTRL_NONE", "wrong CU")
    memory = section("mem_topology")["m_mem_data"]
    bank, = [i for i, m in enumerate(memory) if m["m_tag"] in ("DDR[0]", "bank0") and int(m["m_used"])]
    require(bank == 0 and memory[bank]["m_type"] == "MEM_DDR4", "wrong DDR bank")
    connections = section("connectivity")["m_connection"]
    require(sorted((int(c["arg_index"]), int(c["m_ip_layout_index"]), int(c["mem_data_index"]))
                   for c in connections) == [(0, index, bank), (1, index, bank)], "AXI connectivity")
    clocks = section("clock_freq_topology")["m_clock_freq"]
    require({c["m_name"]: int(c["m_freq_Mhz"]) for c in clocks} == {"DATA_CLK": 300, "KERNEL_CLK": 500},
            "scalable platform clocks")
    args = arguments(root/"xo.xml", "user_managed")
    require(args == arguments(meta/"embedded.xml", "ap_ctrl_none"), "XO argument mismatch")
    require(args["code_buffer"] == (0, 16, "m_axi_gmem") and args["data_buffer"] == (1, 24, "m_axi_gmem"),
            "buffer ABI")
    require(arm in ("native", "andante") and ("scan_rows" in args) == (arm == "andante") and
            (arm == "native" or args["scan_rows"][1] == 44), "wrong arm")
    return dict(arm=arm, verified=True, uuid=uid, interface=INTERFACE, bank=bank, mhz=40,
                sha256=digest(root/"openbpu4.xclbin"), bitstream=bit_hash, routed=routed)


def digest_from_manifest(path, name):
    value, = [line[:64] for line in path.read_text().splitlines() if line[66:] == name]
    return value


if __name__ == "__main__":
    if sys.argv[1:] == ["route"]:
        route(Path.cwd())
    elif sys.argv[1:] == ["image"]:
        print(json.dumps(image(Path.cwd()), indent=2))
    else:
        sys.exit("usage: audit.py {route|image}")
