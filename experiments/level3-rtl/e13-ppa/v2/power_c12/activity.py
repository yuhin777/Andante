"""Exact two-state, pre-edge activity windows for the C12 cluster."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re


def require(ok, error):
    if not ok:
        raise ValueError(error)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Window:
    ticks: int
    core_ps: int
    slot_ps: int = 5000
    start: int = 0

    def __post_init__(self):
        require(all(type(x) is int for x in (self.ticks, self.core_ps, self.slot_ps, self.start))
                and self.ticks > 0 and self.start >= 0 and self.core_ps in (5000, 3333, 2500, 2000)
                and self.slot_ps == 5000 and self.duration < 2**63, "Invalid service or duration")

    @property
    def duration(self):
        return self.ticks * self.core_ps


@dataclass(frozen=True)
class Bit:
    ones: int
    tc: int
    first: int
    last: int

    def check(self, ticks):
        require(all(type(x) is int for x in (self.ones, self.tc, self.first, self.last))
                and 0 <= self.ones <= ticks and 0 <= self.tc < ticks
                and self.first in (0, 1) and self.last == self.first ^ (self.tc & 1),
                "Impossible count, transition or endpoint")
        for b, dwell in enumerate((ticks - self.ones, self.ones)):
            runs = (self.tc + 1 + (self.first == b)) // 2
            require(dwell >= runs and (runs or not dwell), "Inconsistent run lengths")
        return self

    def invert(self, ticks):
        self.check(ticks)
        return Bit(ticks - self.ones, self.tc, 1 - self.first, 1 - self.last)

    def join(self, other):
        return Bit(self.ones + other.ones, self.tc + other.tc + (self.last != other.first),
                   self.first, other.last)


def bit_name(base, msb, lsb, offset):
    """Map an LSB-first packed sampler offset only for declared descending buses."""
    require(all(type(x) is int for x in (msb, lsb, offset)) and msb >= lsb >= 0
            and 0 <= offset <= msb - lsb, "Unsupported range or offset")
    return base if msb == lsb == 0 else f'{base}[{lsb+offset}]'


def put(data, pin, value):
    require(pin not in data and re.fullmatch(r'[a-zA-Z_][\w.$]*(?:\[\d+\][\w.$]*)*(?:/[a-zA-Z_][\w.$]*(?:\[\d+\][\w.$]*)*)*', pin),
            f"Duplicate or unsafe pin {pin}")
    data[pin] = value


def stitch(parts):
    """Reconstruct a continuous history from disjoint samples. Never split aggregates."""
    require(bool(parts), "Missing sample windows")
    first, combined = parts[0]
    require(combined and first.start == 0, "Missing prefix")
    combined = {key: b.check(first.ticks) for key, b in combined.items()}
    end = first.ticks
    for w, bits in parts[1:]:
        require(w.start == end and w.core_ps == first.core_ps and set(bits) == set(combined),
                "Discontinuous samples")
        combined = {key: b.join(bits[key].check(w.ticks)) for key, b in combined.items()}
        end += w.ticks
    return Window(end, first.core_ps), combined


def saif(w, bits, previous=None):
    """Charge an incoming transition exactly once to the receiving segment."""
    require(bits and ((w.start == 0 and previous is None)
                      or (w.start > 0 and previous is not None and set(previous) == set(bits))),
            "Missing boundary states")
    text = ['(SAIFILE', '(SAIFVERSION "2.0")', '(DIRECTION "backward")', '(DESIGN )',
            '(VENDOR "Andante")', '(PROGRAM_NAME "C12")', '(VERSION "1.0")', '(DIVIDER /)',
            '(TIMESCALE 1 ps)', f'(DURATION {w.duration})', '(INSTANCE dut']
    stack = None
    observed = {}
    for pieces in sorted(tuple(pin.split('/')) for pin in bits):
        name = '/'.join(pieces)
        b = bits[name].check(w.ticks)
        put(observed, name, b)
        parent, leaf = pieces[:-1], pieces[-1]
        if parent != stack:
            i = 0
            if stack is not None:
                while i < min(len(stack), len(parent)) and stack[i] == parent[i]:
                    i += 1
                text.extend([')'] * (1 + len(stack) - i))
            text.extend('(INSTANCE ' + path for path in parent[i:])
            text.append('(NET')
            stack = parent
        tc = b.tc
        if previous is not None:
            require(previous[name] in (0, 1), "Unknown boundary state")
            tc += (previous[name] != b.first)
        t1 = b.ones * w.core_ps
        text.append(f'({leaf} (T0 {w.duration-t1})(T1 {t1})(TX 0)(TC {tc})(IG 0))')
    text.extend([')'] * (3 + len(stack)))
    return '\n'.join(text) + '\n'


def verify(blob, w, bits, previous=None):
    # Require exact scope, duration, polarity, pin set, all dwell fields and TC.
    require(blob == saif(w, bits, previous), "SAIF differs from validated source histories")


def clock_check(log, period):
    rows = re.findall(r'^core\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', log, re.M)
    require(len(rows) == 1 and tuple(map(float, rows[0])) == (period, 0, period/2),
            "Executed clock waveform mismatch")
    for kind, units in [('time', '1ps'), ('capacitance', '1fF'), ('voltage', '1v')]:
        require(re.findall(rf'^\s*{kind}\s+(\S+)\s*$', log, re.M) == [units],
                "Unexpected " + kind + " units")
