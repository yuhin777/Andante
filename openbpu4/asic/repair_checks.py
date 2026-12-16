"""Read detailed OpenSTA data paths and qualify DDR receiver coverage."""

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class Pin:
    name: str
    cell: str
    edge: str
    slew: float
    cap: float | None

    @property
    def owner(self):
        return self.name if self.cell in ("in", "out") else self.name.rpartition("/")[0]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value):
    result = float(value)
    _require(math.isfinite(result), f"Nonfinite timing value {value}")
    return result


def _one(pattern, data, path):
    matches = re.findall(pattern, data, re.MULTILINE)
    _require(len(matches) == 1, f"{path}: missing or repeated {pattern}")
    return matches[0]


def _paths(path):
    """Read the slew/cap/fanout/input_pin format emitted by timing.tcl."""
    data = path.read_text().strip()
    if data == "No paths found.":
        return
    blocks = re.split(r"^Startpoint: ", data, flags=re.MULTILINE)
    _require(len(blocks) > 1 and not blocks[0], f"{path}: missing path header")
    for block in blocks[1:]:
        start = block.split()[0]
        end = _one(r"^Endpoint: (\S+)", block, path)
        mode = _one(r"^Path Type: (min|max)$", block, path)
        _require(path.stem.split("_")[-1] == mode, f"{path}: inconsistent path mode")
        slack, status = _one(r"^ *(\S+) +slack \((MET|VIOLATED)\)$", block, path)
        slack = _number(slack)
        violated = status == "VIOLATED"
        _require(slack == 0 or (slack < 0) == violated, f"{path}: inconsistent slack")
        stages, marker, tail = block.partition("data arrival time")
        _require(marker and "data required time" in tail, f"{path}: incomplete path")
        pins = []
        for line in stages.splitlines():
            fields = line.split()
            if not fields or line.endswith("input external delay"):
                continue
            if not ("^" in fields or "v" in fields):
                continue
            _require(len(fields) in (6, 8) and fields[-3] in ("^", "v")
                     and re.fullmatch(r"\(\w+\)", fields[-1]), f"{path}: bad pin row {line}")
            slew, _, _ = map(_number, fields[-6:-3])
            cap = _number(fields[1]) if len(fields) == 8 else None
            _require(slew >= 0 and (cap is None or (fields[0].isdigit() and cap >= 0)),
                     f"{path}: bad slew or load")
            pins.append(Pin(fields[-2], fields[-1][1:-1], fields[-3], slew, cap))
        _require(len(pins) >= 2 and pins[0].owner == start and pins[-1].owner == end,
                 f"{path}: path endpoint or startpoint mismatch")
        yield start, end, mode, slack, violated, pins


def observations(reports: Path, axes: dict, names=None):
    """Collect real electrical violations and all printed above-grid data arcs.

    A driver may have many reported receiver pins and occur on several paths.
    Keep each observation until the graph tracer resolves aliases and owners.
    """
    refs = defaultdict(list)
    visible = []

    def add(name, **detail):
        stem, _, pin = name.rpartition("/")
        scope, _, inst = stem.rpartition("/")
        _require(inst and pin, f"Review boundary pin {name}")
        refs[scope.replace("/", "."), inst, pin].append(dict(pin=name, **detail))

    kind = None
    for line in (reports / "violations.rpt").read_text().splitlines():
        row = line.strip()
        if not row or row.startswith("Pin ") or not row.strip("-"):
            continue
        if row in ("max slew", "max capacitance", "max fanout"):
            kind = row[4:]
            continue
        fields = row.split()
        _require(kind and len(fields) == 5 and fields[-1] == "(VIOLATED)",
                 f"Unrecognized electrical check {row}")
        name, limit, value, slack, _ = fields
        _require(_number(slack) <= 0, f"Inconsistent electrical violation {name}")
        add(name, kind=kind, value=_number(value), limit=_number(limit))

    paths = (reports / p for p in names if p.endswith(".rpt")) if names else reports.glob("*.rpt")
    for path in sorted(paths):
        if path.name in ("check_setup.rpt", "violations.rpt", "stress.rpt"):
            continue
        for _, _, mode, _, _, pins in _paths(path):
            # The source PI and the terminal capture pin are not propagation
            # arcs. Each remaining pair is the input and output of one cell.
            arcs = pins[int(pins[0].cell == "in"):-1]
            _require(len(arcs) % 2 == 0, f"{path}: incomplete timing arc")
            for a, b in zip(arcs[::2], arcs[1::2]):
                _require(a.owner == b.owner and a.cell == b.cell and a.cap is None and b.cap is not None,
                         f"{path}: broken arc at {a.name}")
                if b.cell.startswith("OB4RAM_"):
                    continue
                _require(b.cell in axes, f"{path}: missing Liberty axes for {b.cell}")
                for key, pin, value in (("slew", a, a.slew), ("cap", b, b.cap)):
                    lo, hi = axes[b.cell][key]
                    _require(0 <= lo < hi and math.isfinite(hi), f"Bad {b.cell} {key} range")
                    if value > hi:
                        visible.append(dict(report=path.name, mode=mode, pin=pin.name, cell=b.cell,
                                            quantity=key, value=value, bounds=[lo, hi], side="high"))
                        add(pin.name, kind="high_" + key, value=value, limit=hi,
                            report=path.name, mode=mode)
    return refs, visible


def ddr(reports: Path):
    """Require the same full size-bus receiver map for both edges and modes."""
    expected = None
    failing = set()
    summary = {}
    flop = "DFFHQNx1_ASAP7_75t_R"
    for edge, symbol in (("rise", "^"), ("fall", "v")):
        for mode in ("min", "max"):
            label = f"{edge}_{mode}"
            path = reports / f"ddr_{label}.rpt"
            receivers = {i: set() for i in range(64)}
            unique = set()
            slacks = []
            violations = 0
            for start, end, _, slack, bad, pins in _paths(path):
                match = re.fullmatch(r"ddr_bytes_i\[(\d+)\]", start)
                _require(match and int(match[1]) in receivers, f"{path}: unexpected source {start}")
                bit = int(match[1])
                first, last = pins[0], pins[-1]
                _require(first.cell == "in" and last.cell == flop and last.name == end + "/D"
                         and first.edge == last.edge == symbol, f"{path}: invalid DDR path to {end}")
                scope, _, inst = end.rpartition("/")
                key = scope.replace("/", "."), inst
                _require(scope and inst and key not in unique, f"{path}: invalid or duplicate receiver {end}")
                unique.add(key)
                receivers[bit].add(key)
                slacks.append(slack)
                violations += bad
                if mode == "min" and bad:
                    failing.add(bit)
            scopes = {scope for scope, _ in unique}
            _require(len(scopes) == 2 and all(len(items) == 2 and {s for s, _ in items} == scopes
                                             for items in receivers.values()),
                     f"{path}: expected both receiver scopes for every bit")
            if expected is None:
                expected = receivers
            _require(expected == receivers, f"{path}: inconsistent DDR endpoint map")
            summary[label] = dict(paths=len(slacks), min_slack_ps=min(slacks), violations=violations)
    return expected, failing, summary
