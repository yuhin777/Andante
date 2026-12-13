#!/usr/bin/env python3
"""Emit timing-only bank arcs and enumerate bank pins in a mapped netlist."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys

from banks import ports, shapes
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "activity"))
from saif import instance_paths


def view(delays, setup, cap, slew):
    yield """library (OB4_INTERFACE) {
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, ff);
  leakage_power_unit : "1pW";
  nom_process : 1;
  nom_voltage : 0.7;
  nom_temperature : 25;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  slew_lower_threshold_pct_rise : 10;
  slew_upper_threshold_pct_rise : 90;
  slew_lower_threshold_pct_fall : 10;
  slew_upper_threshold_pct_fall : 90;
  bus_naming_style : "%s[%d]";"""
    widths = {n for _, _, d, w, dual in shapes() for _, n in ports(d, w, dual) if n > 1}
    for n in sorted(widths):
        yield f"""  type (V{n}) {{
    base_type : array; data_type : bit; bit_width : {n};
    bit_from : {n-1}; bit_to : 0; downto : true;
  }}"""
    for role, _, words, width, dual in shapes():
        yield f"  cell (OB4RAM_{role}) {{"
        for name, n in ports(words, width, dual):
            if n == 1:
                yield f"    pin ({name}) {{"
            else:
                yield f"    bus ({name}) {{ bus_type : V{n};"
            if name == "rd":
                delay = delays[role]
                yield f"""      direction : output;
      timing () {{
        related_pin : "clk"; timing_type : rising_edge; timing_sense : non_unate;
        cell_rise (scalar) {{ values ("{delay}"); }}
        cell_fall (scalar) {{ values ("{delay}"); }}
        rise_transition (scalar) {{ values ("{slew}"); }}
        fall_transition (scalar) {{ values ("{slew}"); }}
      }}"""
            else:
                yield f"      direction : input; capacitance : {cap};"
                if name == "clk":
                    yield "      clock : true;"
                else:
                    for check, value in (("setup", setup), ("hold", 0)):
                        yield f"""      timing () {{
        related_pin : "clk"; timing_type : {check}_rising;
        rise_constraint (scalar) {{ values ("{value}"); }}
        fall_constraint (scalar) {{ values ("{value}"); }}
      }}"""
            yield "    }"
        yield "  }"
    yield "}"


def paths(stats, top):
    by_name = instance_paths(stats, top)
    groups = {}
    for key, data in stats["modules"].items():
        for cell, count in data["num_cells_by_type"].items():
            if not cell.startswith("OB4RAM_"):
                continue
            if count != 1 or not key.lstrip("\\").startswith("ob4_logical_bank$"):
                raise ValueError(key)
            name = key.split("$" + top + ".")[1]
            role = cell.removeprefix("OB4RAM_")
            path = "/".join((*by_name[name], "g_" + role + ".u_mem"))
            groups.setdefault(role, []).append(path)
    for role, names in groups.items():
        if len(names) != stats["design"]["num_cells_by_type"]["OB4RAM_" + role]:
            raise ValueError(role)
        yield f"set banks({role}) [list " + " ".join("{" + n + "}" for n in names) + "]"


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("out", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--costs", type=Path)
    source.add_argument("--probe-ps", type=float, help="Uniform timing probe without model costs")
    p.add_argument("--scenario", default="nominal")
    p.add_argument("--setup-ps", type=float, default=50)
    p.add_argument("--cap-ff", type=float, default=1)
    p.add_argument("--slew-ps", type=float, default=20)
    args = p.parse_args()
    if args.costs:
        costs = json.loads(args.costs.read_text())["scenarios"][args.scenario]["sram"]
        delays = {role: costs[role]["read_ps"] for role, *_ in shapes()}
    else:
        delays = {role: args.probe_ps for role, *_ in shapes()}
    if not all(math.isfinite(v) and v > 0 for v in (*delays.values(), args.setup_ps, args.cap_ff, args.slew_ps)):
        p.error("All delays, input capacitance and slew must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    lib = view(delays, args.setup_ps, args.cap_ff, args.slew_ps)
    (args.out / "interface.lib").write_text("\n".join(lib) + "\n")
    stats = json.loads((args.reports / "area.json").read_text())
    top = (args.reports / "top").read_text().strip()
    (args.out / "banks.tcl").write_text("\n".join(paths(stats, top)) + "\n")


if __name__ == "__main__":
    main()
