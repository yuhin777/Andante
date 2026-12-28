"""One synchronous macro boundary per physical instance, with timing-only arcs."""
from neurosim.banks import ENGINE, SHARED


def shapes():
    for role, bank in {**SHARED, **ENGINE}.items():
        yield role, bank.count, bank.words, bank.width, bank.dual


def ports(words, width, dual):
    aw = (words - 1).bit_length()
    yield "clk", 1
    yield "re", 1
    yield "we", 1
    yield "ra" if dual else "addr", aw
    if dual:
        yield "wa", aw
    yield "wd", width
    grain = {(512, 196): 49, (1024, 104): 52}.get((words, width), 8)
    yield "mask", (width + grain - 1) // grain
    yield "rd", width


def instance_paths(stats, top):
    """Recover the hierarchy from read_slang's per-instance module names."""
    modules = {k.lstrip("\\"): v for k, v in stats["modules"].items()}
    paths = {}

    def walk(kind, prefix, parts):
        paths[prefix] = parts
        for child, count in modules[kind]["num_cells_by_type"].items():
            if child not in modules:
                continue
            if count != 1 or "$" not in child:
                raise ValueError(f"Non-unique instance {child}")
            full = child.split("$", 1)[1]
            stem = top + "." + (prefix + "." if prefix else "")
            if not full.startswith(stem):
                raise ValueError((full, stem))
            walk(child, full[len(top)+1:], parts + (full[len(stem):],))

    walk(top, "", ())
    return paths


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
