"""Frozen bank contracts, circuit assumptions and the bank/mat cost ledger."""

from collections import Counter
from dataclasses import dataclass
import math
import subprocess

# Uncertain parameters are scenarios, not confidence intervals or PVT corners.
# Each wire probability counts 0->1 charging events per bit per transfer.
CASES = {
    "low": dict(repair=False, dual_pitch=4/3, read_recharge=1/7, flip=0.25,
                control=0.25, charge=0.125, settle_rc=1, leakage=0.75,
                route_space=0, wire_scale=0.5, delivery_um=10, nearby_um=6, lane_um=2),
    "nominal": dict(repair=True, dual_pitch=1.5, read_recharge=0.5, flip=0.5,
                    control=0.5, charge=0.25, settle_rc=2, leakage=1,
                    route_space=0.10, wire_scale=1, delivery_um=40, nearby_um=12, lane_um=4),
    "high": dict(repair=True, dual_pitch=2, read_recharge=1, flip=1,
                 control=1, charge=0.5, settle_rc=4, leakage=1.5,
                 route_space=0.25, wire_scale=2, delivery_um=80, nearby_um=32, lane_um=16),
}


@dataclass(frozen=True)
class Bank:
    words: int
    width: int
    rows: int
    cols: tuple
    dual: bool = False
    mask: int = 0       # Bits per physical write enable, zero for full-word writes.
    role: str = ""
    count: int = 1      # Per cluster for common memory and per engine for private.
    post_mux: int = 1


SHARED = {
    "iram": Bank(4096, 64, 256, (64,), count=2),
    "smem": Bank(512, 32, 256, (32,), dual=True, mask=8, count=64),
    "tmem": Bank(256, 128, 256, (128,), dual=True, mask=8, count=32),
    "l1d": Bank(64, 512, 64, (128,)*4, mask=8, count=8),
    "l2": Bank(512, 512, 256, (128,)*4, mask=8, count=4),
}
ENGINE = {
    "query": Bank(128, 128, 128, (128,), role="query", count=4),
    "metadata": Bank(128, 64, 128, (64,), mask=32, role="metadata"),
    "key": Bank(17, 512, 32, (128,)*4, count=2),
    "candidate": Bank(640, 51, 128, (51,), role="candidate", count=8),
    "masks": Bank(320, 16, 64, (16,), dual=True),
}
ALTERNATIVES = {
    "optimized_key": Bank(34, 512, 34, (128,)*4, dual=True, role="optimized_key"),
    "optimized_candidate": Bank(640, 51, 128, (32, 19), role="optimized_candidate", count=8),
    "optimized_query": Bank(128, 128, 128, (128,), role="optimized_query", count=4),
    "q_cim": Bank(128, 128, 128, (16,)*8, role="q_cim", count=4),
    "candidate_cim": Bank(640, 51, 128, (8, 8, 8, 8, 19), role="candidate_cim", count=8),
}


def primitive(words, width, rows=None, cols=None, dual=False, mask=0, post_mux=1):
    if words <= 0 or width <= 0 or mask < 0:
        raise ValueError("Positive capacity and nonnegative write grain required")
    if post_mux not in (1, 2, 4, 8) or words % post_mux:
        raise ValueError("Column mux must divide the depth and be 1, 2, 4 or 8")
    if post_mux > 1 and mask:
        raise ValueError("Post-sense column mux assumes full logical writes")
    if rows is None:
        rows = min(256, max(16, 1 << (words // post_mux - 1).bit_length()))
    if cols is None:
        cols = min(256, max(8, width*post_mux))
    if not (16 <= rows <= 256 and 8 <= cols <= 256):
        raise ValueError("Supported mats have 16..256 rows and 8..256 columns")
    if rows & (rows - 1) and words > rows*post_mux:
        raise ValueError("Use a power-of-two row tile for multi-depth banks")
    return Bank(words, width, rows, (cols,)*math.ceil(width*post_mux / cols), dual,
                width if post_mux > 1 else mask, post_mux=post_mux)


class Circuit:
    def __init__(self, exe):
        self.exe = exe
        self.raw = {}

    def mat(self, bank, cols, p):
        args = [bank.rows, cols, int(bank.dual), p["dual_pitch"] if bank.dual else 1, int(p["repair"])]
        key = "_".join(map(str, args))
        if key not in self.raw:
            lines = subprocess.check_output([self.exe, *map(str, args)], text=True).splitlines()
            self.raw[key] = {k: float(v) for k, v in (line.split() for line in lines)}
        return key, self.raw[key]


def bank_cost(circuit, bank, case, **overrides):
    p = dict(CASES[case], **overrides)
    keys, mats = zip(*(circuit.mat(bank, c, p) for c in bank.cols))
    m = mats[0]
    depth = math.ceil(bank.words / (bank.rows*bank.post_mux))
    cols = sum(bank.cols)
    masked = math.ceil(bank.width*bank.post_mux / bank.mask) if bank.mask else 0
    addr = (bank.words - 1).bit_length()
    ports = 1 + int(bank.dual)
    packed = bank.role == "optimized_key"
    query = bank.role in ("query", "optimized_query", "q_cim")
    segmented = bank.role in ("optimized_candidate", "candidate_cim")
    write_fraction = 0.5 if bank.role == "metadata" else 1.0
    lg_depth = (depth - 1).bit_length()
    fanout = len(mats)
    # A differential port pair has separate decoders and prechargers. The
    # control tree distributes enables and addresses to every mat group.
    decode = (2*depth*lg_depth + 2*depth*fanout + 2*addr*(fanout - 1))
    # Two NAND2 levels per 2:1 MUX. Charge a shared select inverter as one NAND.
    mux = (depth - 1)*(3*cols + 1) + (bank.post_mux - 1)*(3*bank.width + 1)
    mask = (2*masked + cols)*depth if masked else 0
    # Rank/ID mode gates include separate read enables. The byte-select
    # predecoder has four outputs and two complement gates per depth.
    group = depth*(2*fanout + (10 if bank.role == "candidate_cim" else 0)) if segmented else 0
    # Shared input captures, internal read-hold latches, estimated as DFFs.
    # A packed key is a single 1R1W array with two independently held results.
    captures = ports*addr + 2 + masked + bank.width*(2 + int(packed))
    gates = {"address_control": decode*ports, "depth_mux": mux, "write_mask": mask,
             "rank_enables": group, "slot_enable": 4*int(packed)}
    area, leak = {}, {}
    for item in ("cell", "decoder", "precharge", "sense", "driver"):
        area[item] = depth*sum(a[item + "_m2"] for a in mats)
        leak[item] = depth*sum(a[item + "_w"] for a in mats)
    for item, number in gates.items():
        area[item] = number*m["nand_m2"]
        leak[item] = number*m["nand_w"]
    area["captures"] = captures*m["dff_m2"]
    leak["captures"] = captures*m["dff_w"]
    area["route_allowance"] = p["route_space"]*sum(area.values())

    v2 = m["vdd_v"]**2
    # All the wire segments below are external to the mat's WL/BL. Use one
    # charge probability for a transfer, including a read of a repeated word.
    pitch_um = max(m["col_m"], sum(a["row_m"] for a in mats))*1e6
    route_um = 0.5*pitch_um*math.sqrt(depth)*p["wire_scale"]
    delivery_um = {"optimized_query": p["nearby_um"], "q_cim": p["lane_um"],
                   "optimized_candidate": p["nearby_um"], "candidate_cim": p["lane_um"]
                   }.get(bank.role, p["delivery_um"])
    wire_f_um = 0.2e-15
    wire_j = wire_f_um*v2*p["charge"]
    nand_j = (2*m["nand_in_f"] + m["nand_out_f"])*v2*p["charge"]
    inv_s = math.log(2)*m["inv_ohm"]*(m["inv_out_f"] + 4*m["inv_in_f"])
    nand_s = math.log(2)*m["nand_ohm"]*(m["nand_out_f"] + 2*m["nand_in_f"])

    def wire_s(length_um):
        cap = length_um*wire_f_um
        resistance = length_um*1e-6*m["m1_ohm_m"]
        # Relative to a driver with ideal wiring. Endpoint gate loading is
        # assigned to the receiving gate, never charged again in this term.
        return math.log(2)*(m["inv_ohm"] + resistance/2)*cap

    def event(name):
        write = name == "write"
        active, width = mats, cols
        if segmented:
            if name == "split_read":
                active, width = mats[:1], bank.cols[0]
            if name == "export_read":
                active, width = mats[-1:], bank.cols[-1]
        path = "write" if write else "read"
        e = Counter()
        critical = 0
        for a in active:
            e["decoder"] += p["control"]*a[f"decoder_{path}_j"]
            e["row"] += a["row_j"]
            e["precharge"] += a[f"precharge_{path}_j"]*(1 if write else p["read_recharge"])
            if write:
                critical = max(critical, a["precharge_write_s"] +
                               max(a["decoder_write_s"], a["driver_s"]) + p["settle_rc"]*a["cell_rc_s"])
                e["driver"] += write_fraction*a["driver_j"]/bank.post_mux
            else:
                critical = max(critical, a["decoder_read_s"] + a["precharge_read_s"]
                               + a["col_discharge_s"] + a["sense_s"])
                e["sense"] += a["sense_j"]
        if write:
            e["cell_flips"] = m["cell_flip_j"]*bank.width*write_fraction*p["flip"]
            e["mask"] = mask/depth*nand_j
        else:
            e["depth_mux"] = mux*(width/cols)*nand_j
        e["address_control"] = decode*nand_j
        e["rank_enables"] = group*nand_j
        e["slot_enable"] = gates["slot_enable"]*nand_j
        e["captures"] = (addr + 1 + (masked if write else 0)
                         + (bank.width if write else min(width, bank.width)))*m["dff_j"]
        e["address_wire"] = (addr + 1 + masked*write)*route_um*wire_j
        e["data_wire"] = width*route_um*wire_j if depth > 1 or write else 0
        if not write:
            e["delivery_wire"] = min(width, bank.width)*delivery_um*wire_j
            if query:
                # Mapped K input registers, quads and 2x13+1 result bits have
                # disjoint wire costs. Do not add a second arithmetic estimate.
                e["key_wire"] = 128*p["delivery_um"]*wire_j
                e["quad_wire"] = 88*p["nearby_um"]*wire_j
                e["partial_wire"] = 27*p["delivery_um"]*wire_j
        # The command is captured on the rising edge. A clocked sense latch
        # holds its result during disabled reads. No second clock is inserted.
        logic = 2*inv_s + nand_s*(2 + lg_depth + (2 if group or packed else 0))
        if write:
            logic += (2*nand_s if masked else 0)
            wires = wire_s(route_um)
        else:
            logic += 2*inv_s + 2*(lg_depth + bank.post_mux.bit_length() - 1)*nand_s
            wires = (1 + int(depth > 1))*wire_s(route_um) + wire_s(delivery_um)
        timing = dict(mat=critical, interface=logic, wire=wires)
        active_clock = e["captures"]*m["dff_clock_j"]/m["dff_j"]
        return {"columns": width, "mats": len(active), "components_pj": scale(e, 1e12),
                "included_capture_clock_pj": active_clock*1e12,
                "path_ps": scale(timing, 1e12)}

    result = {
        "words": bank.words, "width": bank.width, "dual": bank.dual, "count": bank.count,
        "role": bank.role, "mat_rows": bank.rows, "mat_columns": bank.cols, "mat_keys": keys,
        "depth_tiles": depth, "post_mux": bank.post_mux, "installed_bits": depth*bank.rows*cols,
        "mask_grain": bank.mask, "write_bits": int(bank.width*write_fraction),
        "area_components_um2": scale(area, 1e12),
        "leakage_components_uw": scale(leak, 1e6*p["leakage"]),
        "ungated_internal_clock_pj": captures*m["dff_clock_j"]*1e12,
        "route_um": route_um, "delivery_um": delivery_um,
        "other_stage_wire_ps": (max(wire_s(p["nearby_um"]), wire_s(p["delivery_um"]))*1e12
                                if query else 0),
        "events": {},
    }
    for metric in ("area", "leakage"):
        unit = "um2" if metric == "area" else "uw"
        result[f"{metric}_{unit}"] = sum(result[f"{metric}_components_{unit}"].values())
    for name in ("read", "write", "split_read", "export_read"):
        ev = result["events"][name] = event(name)
        result[name + "_ps"] = sum(ev["path_ps"].values())
        result[name + "_pj"] = sum(ev["components_pj"].values())
    write = result["events"]["write"]["components_pj"]
    variable = write["driver"] + write["cell_flips"]
    result["write_fixed_pj"] = result["write_pj"] - variable
    result["write_per_bit_pj"] = variable / result["write_bits"]
    return result


def scale(d, factor):
    return {k: v*factor for k, v in d.items()}


def selected_candidate(circuit, case, *, isolated=False):
    """Conditionally gate a lane inside one selected rank byte on split reads.

    Keep the full byte's cell loading, charge redistribution allowance, depth
    mux and internal data route. Only the active SA and observed output change.
    The isolated probe assumes ideal suppression of seven BL recharge terms.
    """
    b = bank_cost(circuit, ALTERNATIVES["candidate_cim"], case)
    b["role"] = "selected_candidate_cim"
    p = CASES[case]
    m = circuit.raw[b["mat_keys"][0]]
    if b["mat_columns"] != (8, 8, 8, 8, 19) or b["dual"]:
        raise ValueError("Review rank columns and bypass")
    rank_mats = 4*b["depth_tiles"]
    # Three complemented bits and eight AND3s, each as two AND2s.
    decoder = 3 + 8*4
    # full || (split && selected_lane) with one shared complemented full.
    bypass = 1 + 8*2
    # Eight fanout-four enable trees driving all rank mats.
    stages = math.ceil(math.log(rank_mats, 4))
    distribution = 2*8*sum(math.ceil(rank_mats/(4**i)) for i in range(1, stages))
    # Two AND2 controls per physical column for precharge and sensing,
    # plus one per rank response bit to hold the previous value when inactive.
    gates = 4*8*rank_mats + 2*32
    extra = decoder + bypass + distribution + gates
    b["rank_control"] = dict(decoder_nand2=decoder, bypass_nand2=bypass,
                             distribution_nand2=distribution, column_nand2=gates,
                             captures=4, ideal_recharge_isolation=isolated)
    area = (extra*m["nand_m2"] + 4*m["dff_m2"])*1e12
    b["area_components_um2"]["column_control"] = area
    b["area_components_um2"]["route_allowance"] += p["route_space"]*area
    b["area_um2"] = sum(b["area_components_um2"].values())
    b["leakage_components_uw"]["column_control"] = (
        extra*m["nand_w"] + 4*m["dff_w"])*1e6*p["leakage"]
    b["leakage_uw"] = sum(b["leakage_components_uw"].values())
    b["ungated_internal_clock_pj"] += 4*m["dff_clock_j"]*1e12

    c = 2*m["nand_in_f"] + m["nand_out_f"]
    nand_ps = math.log(2)*m["nand_ohm"]*c*1e12
    wire = b["route_um"]*0.2e-15
    wire_ps = math.log(2)*(m["inv_ohm"] + m["m1_ohm_m"]*b["route_um"]*0.5e-6)*wire*1e12
    for name in ("split_read", "read", "write"):
        split = name == "split_read"
        ev = b["events"][name]
        e = ev["components_pj"]
        if split:
            ev.update(sense_columns=1, precharge_enables=1, equivalent_recharge_columns=1 if isolated else 8)
            e["sense"] /= 8
            if isolated:
                e["precharge"] /= 8
            e["delivery_wire"] /= 8
            e["captures"] -= 7*m["dff_j"]*1e12
        # Common mode plus three low rank bits only on a split. Full bypass
        # drives all ranks for scalar copy or write. ID-only export is unchanged.
        signals = 4 if split else 1
        e["captures"] += signals*m["dff_j"]*1e12
        ev["included_capture_clock_pj"] += (signals - 7*split)*m["dff_clock_j"]*1e12
        local = 4*(8 if split else 32) + 2*(1 if split else 32)
        switched = decoder*split + bypass + distribution + local
        e["column_control"] = (switched*c + (signals + 8)*wire)*p["charge"]*m["vdd_v"]**2*1e12
        stages_nand = 5*split + 2 + 2*(stages - 1) + 2
        ev["path_ps"]["column_control"] = stages_nand*nand_ps + wire_ps
        b[name + "_ps"] = sum(ev["path_ps"].values())
        b[name + "_pj"] = sum(e.values())
    b["write_fixed_pj"] = b["write_pj"] - b["write_per_bit_pj"]*b["write_bits"]
    return b


def reference_2rw(circuit, case):
    """One specific 512×64 2RW capacity check. No cluster bank uses it."""
    b = bank_cost(circuit, primitive(512, 64, dual=True, post_mux=2), case)
    b["role"] = "512x64_2rw_mux2"
    b["port_contract"] = "2RW, independent commands, distinct physical rows"
    m = circuit.raw[b["mat_keys"][0]]
    p = CASES[case]
    # Both ports already have full row decoders, prechargers and BL pairs.
    # Each now needs its own read AND write periphery, mask and MUX, one
    # additional CE/WE capture, and two AND2 direction enables.
    extra_dffs = 2*64 + 2 + 2
    for field, suffix, factor in (("area", "m2", 1e12), ("leakage", "w", 1e6*p["leakage"])):
        parts = b[field + "_components_" + ("um2" if field == "area" else "uw")]
        for name in ("sense", "driver", "depth_mux", "write_mask"):
            parts[name] *= 2
        parts["captures"] += extra_dffs*m["dff_" + suffix]*factor
        parts["direction"] = 8*m["nand_" + suffix]*factor
        if field == "area":
            parts["route_allowance"] = 0
            parts["route_allowance"] = p["route_space"]*sum(parts.values())
            b["area_um2"] = sum(parts.values())
        else:
            b["leakage_uw"] = sum(parts.values())
    b["ungated_internal_clock_pj"] += extra_dffs*m["dff_clock_j"]*1e12
    c = 2*m["nand_in_f"] + m["nand_out_f"]
    for name, ev in b["events"].items():
        e = ev["components_pj"]
        e["direction"] = 4*c*m["vdd_v"]**2*p["charge"]*1e12
        e["captures"] += m["dff_j"]*1e12
        ev["included_capture_clock_pj"] += m["dff_clock_j"]*1e12
        ev["path_ps"]["direction"] = 2*math.log(2)*m["nand_ohm"]*c*1e12
        b[name + "_ps"] = sum(ev["path_ps"].values())
        b[name + "_pj"] = sum(e.values())
    b["write_fixed_pj"] = b["write_pj"] - b["write_per_bit_pj"]*b["write_bits"]
    b["two_active_pj"] = {"RR": 2*b["read_pj"], "RW": b["read_pj"] + b["write_pj"],
                          "WW": 2*b["write_pj"]}
    # Diagnostic only. The primary model retains the same charging convention
    # as 1R1W. This separate sensitivity adds explicit capacitance estimates.
    drains = (m["probe_precharge_drain_f"] + m["probe_driver_drain_f"] +
              m["probe_isolation_drain_f"])*m["vdd_v"]**2*128*1e12
    pre = m["probe_precharge_control_j"]*1e12
    sense = m["probe_sense_control_j"]*1e12
    b["terminal_probe"] = dict(
        control_precharge_pj=pre, control_sense_pj=sense, full_swing_drain_pj=drains,
        read_pj=b["read_pj"] + pre + sense + drains*p["read_recharge"],
        write_pj=b["write_pj"] + pre + drains)
    return b
