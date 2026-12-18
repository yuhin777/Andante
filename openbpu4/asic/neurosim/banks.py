"""Frozen bank contracts, circuit assumptions and the bank/mat cost ledger."""

from collections import Counter
from dataclasses import dataclass
import math
import subprocess

# Uncertain parameters are scenarios, not confidence intervals or PVT corners.
# Each wire probability counts 0->1 charging events per bit per transfer.
# Keep lane_um in the serialized price contract. Current banks use delivery_um
# and the retained-key scorer also uses nearby_um for four-product sums.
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


SHARED = {
    "l2tag": Bank(512, 196, 256, (196,), mask=49),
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


def primitive(words, width, rows, cols, dual, mask):
    if words <= 0 or width <= 0 or mask < 0:
        raise ValueError("Positive capacity and nonnegative write grain required")
    if not (16 <= rows <= 256 and 8 <= cols <= 256):
        raise ValueError("Supported mats have 16..256 rows and 8..256 columns")
    if rows & (rows - 1) and words > rows:
        raise ValueError("Use a power-of-two row tile for multi-depth banks")
    return Bank(words, width, rows, (cols,)*math.ceil(width / cols), dual, mask)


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


def bank_cost(circuit, bank, case):
    p = CASES[case]
    keys, mats = zip(*(circuit.mat(bank, c, p) for c in bank.cols))
    m = mats[0]
    depth = math.ceil(bank.words / bank.rows)
    cols = sum(bank.cols)
    masked = math.ceil(bank.width / bank.mask) if bank.mask else 0
    addr = (bank.words - 1).bit_length()
    ports = 1 + int(bank.dual)
    query = bank.role == "query"
    write_fraction = 0.5 if bank.role == "metadata" else 1.0
    lg_depth = (depth - 1).bit_length()
    fanout = len(mats)
    # A differential port pair has separate decoders and prechargers. The
    # control tree distributes enables and addresses to every mat group.
    decode = (2*depth*lg_depth + 2*depth*fanout + 2*addr*(fanout - 1))
    # Two NAND2 levels per 2:1 MUX. Charge a shared select inverter as one NAND.
    mux = (depth - 1)*(3*cols + 1)
    mask = (2*masked + cols)*depth if masked else 0
    # Shared input captures, internal read-hold latches, estimated as DFFs.
    captures = ports*addr + 2 + masked + 2*bank.width
    gates = {"address_control": decode*ports, "depth_mux": mux, "write_mask": mask,
             "rank_enables": 0, "slot_enable": 0}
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
    delivery_um = p["delivery_um"]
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
        path = "write" if write else "read"
        e = Counter()
        critical = 0
        for a in mats:
            e["decoder"] += p["control"]*a[f"decoder_{path}_j"]
            e["row"] += a["row_j"]
            e["precharge"] += a[f"precharge_{path}_j"]*(1 if write else p["read_recharge"])
            if write:
                critical = max(critical, a["precharge_write_s"] +
                               max(a["decoder_write_s"], a["driver_s"]) + p["settle_rc"]*a["cell_rc_s"])
                e["driver"] += write_fraction*a["driver_j"]
            else:
                critical = max(critical, a["decoder_read_s"] + a["precharge_read_s"]
                               + a["col_discharge_s"] + a["sense_s"])
                e["sense"] += a["sense_j"]
        if write:
            e["cell_flips"] = m["cell_flip_j"]*bank.width*write_fraction*p["flip"]
            e["mask"] = mask/depth*nand_j
        else:
            e["depth_mux"] = mux*nand_j
        e["address_control"] = decode*nand_j
        e["rank_enables"] = 0.0
        e["slot_enable"] = 0.0
        e["captures"] = (addr + 1 + (masked if write else 0)
                         + bank.width)*m["dff_j"]
        e["address_wire"] = (addr + 1 + masked*write)*route_um*wire_j
        e["data_wire"] = cols*route_um*wire_j if depth > 1 or write else 0
        if not write:
            e["delivery_wire"] = bank.width*delivery_um*wire_j
            if query:
                # Mapped K input registers, quads and 2x13+1 result bits have
                # disjoint wire costs. Do not add a second arithmetic estimate.
                e["key_wire"] = 128*p["delivery_um"]*wire_j
                e["quad_wire"] = 88*p["nearby_um"]*wire_j
                e["partial_wire"] = 27*p["delivery_um"]*wire_j
        # The command is captured on the rising edge. A clocked sense latch
        # holds its result during disabled reads. No second clock is inserted.
        logic = 2*inv_s + nand_s*(2 + lg_depth)
        if write:
            logic += (2*nand_s if masked else 0)
            wires = wire_s(route_um)
        else:
            logic += 2*inv_s + 2*lg_depth*nand_s
            wires = (1 + int(depth > 1))*wire_s(route_um) + wire_s(delivery_um)
        timing = dict(mat=critical, interface=logic, wire=wires)
        active_clock = e["captures"]*m["dff_clock_j"]/m["dff_j"]
        return {"columns": cols, "mats": len(mats), "components_pj": scale(e, 1e12),
                "included_capture_clock_pj": active_clock*1e12,
                "path_ps": scale(timing, 1e12)}

    result = {
        "words": bank.words, "width": bank.width, "dual": bank.dual, "count": bank.count,
        "role": bank.role, "mat_rows": bank.rows, "mat_columns": bank.cols, "mat_keys": keys,
        "depth_tiles": depth, "post_mux": 1, "installed_bits": depth*bank.rows*cols,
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
    # Preserve the price schema. All reads sense the full physical word.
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
