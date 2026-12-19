"""Reduce one complete E13 cluster window from matched price and replay files."""

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "openbpu4/asic"))
import memory
import technology
from flow import profile
from graph import CELL
from interface import ports

# Electrical assumptions shared with price.py and project.cpp.
PERIOD_PS = 3333
VOLTS = 0.70
OUTPUT_FF = 3.898
DFF = "DFFHQNx1_ASAP7_75t_R"
CELL_TERMS = {
    "cell_internal": "internal_uJ",
    "cell_input": "input_switch_uJ",
    "cell_leakage": "leakage_uJ",
}
BANK_OWNER = {
    "l2tag": "l2",
    "query": "fold_scorer",
    "metadata": "fold_scorer",
    "key": "fold_fetch",
    "candidate": "fold_selector",
    "masks": "fold_selector",
}
Pin = tuple[str, str, str]
Terms = dict[str, dict[str, float]]


def owner(scope: str) -> str:
    """Assign a specialized module to its physical owner, including shared FP4."""
    top, *path = scope.split("$")[-1].split(".")
    assert top == "openbpu4_cluster_top" and not scope.startswith("openbpu4_l2_tags$")
    if not path:
        return "cluster_shell"
    if path[0] == "u_l2_cache":
        return "l2"
    core, instance, *path = path
    assert core in ("gen_core[0]", "gen_core[1]") and instance == "core"
    if not path:
        return "core_shell"
    if path[0] != "u_async_subsystem_top":
        return {
            "u_simt_core": "simt", "u_iram": "iram",
            "u_counters": "counters", "u_l1d_cache": "l1d",
        }[path[0]]
    match path[1:]:
        case []:
            return "async_shell"
        case ["u_tensor", "g_vector", *_]:
            return "vector"
        case ["u_tensor", "tmem", *_]:
            return "tmem"
        case ["u_tensor", *_]:
            return "tensor"
        case ["gen_fold", "ctrl", *_]:
            return "fold_ctrl"
        case ["gen_fold", "engine"]:
            return "fold_shell"
        case ["gen_fold", "engine", unit, *_]:
            assert unit in ("scorer", "fetch", "selector")
            return "fold_" + unit
        case [unit, *_]:
            return {
                "u_barrier_unit": "barrier", "u_cmd_router": "router",
                "u_smem_fabric": "smem", "u_tma_engine": "tma",
                "u_tc_commit_tracker": "commit",
            }[unit]


def standard_caps(caps: Path, cells):
    """Yield input capacitances in fF for the selected cell types."""
    for line in caps.read_text().splitlines():
        name, *fields = line.split()
        if name in cells:
            for pin, value in zip(fields[::2], fields[1::2], strict=True):
                cap = float(value)
                assert 0 < cap < math.inf
                yield name, pin, cap


def _inventory(price: dict, trace: dict, model: dict, counts: dict,
               caps: Path) -> dict[Pin, tuple[int, float]]:
    """Rebuild the priced tables and physical receiver multiplicities."""
    hashes = price["table_sha256"]
    assert technology.digest(caps) == hashes["caps.txt"]
    assert sum(w for _, w in trace["inputs"]) == 975
    assert sum(w for _, w in trace["outputs"]) == 4214
    pins = "".join(
        f"{kind[0]} {name} {width}\n"
        for kind in ("inputs", "outputs") for name, width in trace[kind]
    )
    geometry = "".join(
        f"{role} {s['words']} {s['width']}\n" for role, s in model["specs"].items()
    )
    assert hashlib.sha256(pins.encode()).hexdigest() == hashes["pins.txt"]
    assert hashlib.sha256(geometry.encode()).hexdigest() == hashes["banks.txt"]

    cells = price["counts"]
    inventory = {}
    for name, pin, cap in standard_caps(caps, cells):
        key = ("STD", name, pin)
        assert key not in inventory
        inventory[key] = cells[name], cap
    assert {name for _, name, _ in inventory} == cells.keys()
    for role, count in counts.items():
        spec = model["specs"][role]
        for pin, width in ports(spec["words"], spec["width"], spec["ports"] == "1R1W"):
            if pin != "rd":
                inventory["RAM", role, pin] = width * count, 1.0
    for name, width in trace["outputs"]:
        for bit in range(width):
            inventory["OUT", name, str(bit)] = 1, OUTPUT_FF
    return inventory


def _receiver_costs(path: Path, inventory: dict[Pin, tuple[int, float]], steps: int,
                    terms: Terms) -> tuple[float, float, Counter[tuple[str, str]]]:
    """Charge SRAM inputs and external loads, and reconcile standard-cell pins."""
    seen = set()
    pins = Counter()
    enables = Counter()
    signal = clock = 0.0
    with path.open() as stream:
        rows = csv.reader(stream, delimiter="\t")
        assert next(rows) == "kind receiver pin source pins tc high".split()
        for kind, name, pin, driver, n, tc, high in rows:
            key = kind, name, pin
            n, tc, high = int(n), int(tc), int(high)
            assert n > 0 and (key, driver) not in seen and key in inventory, key
            seen.add((key, driver))
            pins[key] += n
            assert driver in ("CLK", "PI", "RAM", "digital", "tie")
            is_clock = (kind, pin) in (("STD", "CLK"), ("RAM", "clk"))
            assert is_clock == (driver == "CLK")
            if is_clock:
                assert high == -1 and tc == 2 * n * steps, key
            else:
                assert 0 <= high <= n * steps and (tc != 0 or high % steps == 0)
                assert 0 <= tc <= min(n * steps, 2 * min(high, n * steps - high) + n)
                if driver == "tie":
                    assert tc == 0
            cost = 0.5 * VOLTS**2 * inventory[key][1] * tc * 1e-9  # fF to uJ
            if kind == "STD":
                if is_clock:
                    assert name == DFF
                    clock += cost
                else:
                    signal += cost
            elif kind == "RAM":
                unit = BANK_OWNER.get(name, name)
                terms[unit]["ram_clock_pins" if is_clock else "ram_inputs"] += cost
                if pin in ("re", "we"):
                    enables[name, pin] += high
            else:
                terms["cluster_outputs"]["output_loads"] += cost
    assert pins == {k: n for k, (n, _) in inventory.items()}, "Receiver census mismatch"
    assert clock > 0
    return signal, clock, enables


def _storage(path: Path, model: dict, counts: dict, steps: int, preloads: int,
             enables: Counter[tuple[str, str]], terms: Terms) -> None:
    seen = Counter()
    accesses = Counter()
    for line in path.read_text().splitlines():
        role, *fields = line.split()
        r, w, bits, both = map(int, fields)
        assert role in counts
        seen[role] += 1
        accesses[role, "re"] += r
        accesses[role, "we"] += w
        spec = model["specs"][role]
        if role == "iram":
            # The hardware reads on every non-write edge, including idle.
            assert w == spec["words"] * preloads and r + w == steps
        elif not preloads:
            assert r == w == 0, "Non-IRAM activity during idle"
        activity = dict(reads=r, writes=w, written_bits=bits, concurrent_rw=both,
                        same_row_rw=0, max_reads_per_tick=int(r > 0), max_writes_per_tick=int(w > 0))
        view = model["costs"][role]["nominal"]
        # energy_pj checks each bank's service and mask and removes scorer wires.
        # Delivery loads already enter the receiver totals. Keep internal capture.
        bill = memory.energy_pj(spec, view, activity, steps, PERIOD_PS)
        assert math.isclose(view["write_fixed_pj"] + view["write_per_bit_pj"] * view["write_bits"],
                            view["write_pj"])
        row = terms[BANK_OWNER.get(role, role)]
        row["ram_leakage"] += bill["standby"] * 1e-6
        for op, count in (("read", r), ("write", w)):
            components = view["events"][op]["components_pj"]
            delivery = components.get("delivery_wire", 0)
            assert 0 <= delivery and math.isclose(sum(components.values()), view[op + "_pj"])
            assert bill[op] >= count * delivery
            row["ram_" + op] += (bill[op] - count * delivery) * 1e-6
    assert seen == counts, "Bank census mismatch"
    assert accesses == enables, "Bank events disagree with enabled receiver pins"


def _standard(price: dict, summary: dict, clock: float, terms: Terms) -> None:
    """Charge internal and leakage energy plus receiver switching once."""
    cells = price["counts"]
    counted = Counter()
    seen = set()
    for entry in price["scopes"]:
        scope, kind, n = entry["scope"], entry["kind"], entry["cells"]
        assert scope in summary["logic"]["hierarchy"] and (scope, kind) not in seen
        assert kind in ("ff", "logic", "buf") and n > 0
        seen.add((scope, kind))
        counted[kind] += n
        row = terms[owner(scope)]
        for term, field in CELL_TERMS.items():
            row[term] += entry[field]
        if kind == "ff":
            row["ff_clock_pins"] += clock / cells[DFF] * n
    assert "cell_internal" in terms["l2"], "Missing L2 scope"
    assert counted["ff"] == cells[DFF] == summary["logic"]["flops"]
    assert counted["buf"] == sum(n for k, n in cells.items() if k.startswith("BUF"))
    assert counted.total() == sum(cells.values()) == price["totals"]["cells"]
    end = targets = 0
    for part in price["coverage"]:
        assert end <= part["begin"] < part["end"] and part["annotations"] > 0
        assert len(part["coverage"]) == 64 and 0 < part["targets"] <= part["end"] - part["begin"]
        end = part["end"]
        targets += part["targets"]
    assert targets == counted.total(), "Incomplete pricing coverage"


def reduce_window(*, energy: Path, summary: Path, pins: Path, banks: Path, caps: Path,
                  receivers: Path, events: Path, arm: str, window: str) -> dict:
    """Return a disjoint physical ledger for a matched pair, stage or idle window.

    The caller authenticates the model and raw activity against the replay receipt.
    The nominal SRAM bill includes masked writes, event clocks and standby.
    """
    # A full Andante pair preloads Scan A, Mixed, and Attend B.
    requests = {"pair": 2, "stage": 1, "idle": 0}[window]
    preloads = requests + int(window == "pair" and arm == "andante")
    price, design, trace, model = (json.loads(p.read_bytes()) for p in (energy, summary, pins, banks))
    memory.validate(model)
    config = profile("cluster", arm)
    assert trace["module"] == config["top"]
    assert design["banks"] == config["banks"] and not design["bank_service_over_period"]
    assert price["period_ps"] == PERIOD_PS and price["voltage_v"] == VOLTS
    assert price["netlist"] == design["netlist_sha256"]
    assert sorted(price["liberty_sha256"].values()) == sorted(technology.LIBRARIES.values())
    steps = price["steps"]
    assert type(steps) is int and 0 < steps < 2**32
    counts = Counter(design["logic"]["cell_counts"])
    counts[CELL.decode()] += design["buffers"]
    counts.update(design.get("repair_cells", {}))
    bank_cells = {"OB4RAM_" + k: v for k, v in design["banks"].items()}
    assert counts == (price["counts"] | bank_cells), "Cell census differs from buffered map"

    terms: Terms = defaultdict(lambda: defaultdict(float))
    inventory = _inventory(price, trace, model, design["banks"], caps)
    signal, clock, enables = _receiver_costs(receivers, inventory, steps, terms)
    _storage(events, model, design["banks"], steps, preloads, enables, terms)
    _standard(price, design, clock, terms)

    totals = Counter()
    for row in terms.values():
        assert all(0 <= v < math.inf for v in row.values())
        totals.update(row)
    for term, field in CELL_TERMS.items():
        assert math.isclose(totals[term], price["totals"][field], rel_tol=2e-9, abs_tol=1e-12)
    assert math.isclose(totals["cell_input"], signal, rel_tol=2e-9, abs_tol=1e-12)
    assert math.isclose(totals["ff_clock_pins"], clock)
    standby = design["bank_leakage_uw"] * steps * PERIOD_PS * 1e-12
    assert math.isclose(totals["ram_leakage"], standby), "SRAM standby disagrees with map"
    owners = {unit: math.fsum(row.values()) for unit, row in terms.items()}
    total = math.fsum(totals.values())
    assert math.isclose(math.fsum(owners.values()), total)
    leakage = totals["cell_leakage"] + totals["ram_leakage"]
    time_ms = steps * PERIOD_PS * 1e-9
    return dict(
        arm=arm, window=window, steps=steps, period_ps=PERIOD_PS, time_ms=time_ms, requests=requests,
        netlist=price["netlist"], graph=price["graph"], tc_sha256=price["tc_sha256"],
        total_uJ=total, dynamic_uJ=total - leakage, leakage_uJ=leakage, total_mW=total / time_ms,
        terms_uJ=dict(totals), owners_uJ=owners,
        owner_terms_uJ={unit: dict(row) for unit, row in terms.items()},
    )
