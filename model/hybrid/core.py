"""Pure workload evaluation. Collection, calibration and scoring run outside this module."""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from pkgutil import iter_modules

from . import workloads
from .service import positive


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def _deep_merge(base, updates):
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


@dataclass(frozen=True)
class Hardware:
    name: str
    spec: dict

    @classmethod
    def load(cls, name):
        root = Path(__file__).with_name("hardware")
        if not isinstance(name, str) or not name.isidentifier() or not (root / f"{name}.json").is_file():
            raise ValueError(f"Unknown hardware profile {name!r}")
        return cls(name, json.loads((root / f"{name}.json").read_text()))

    @classmethod
    def from_spec(cls, name, spec):
        if not isinstance(name, str) or not name.strip() or not isinstance(spec, dict):
            raise ValueError("Expected hardware name and specification mapping")
        return cls(name, deepcopy(spec))

    def with_overrides(self, **overrides):
        return type(self)(self.name, _deep_merge(self.spec, overrides))

    @property
    def mhz(self):
        return positive(self.spec["mhz"]["core"], "core MHz")

    @property
    def peak_gbs(self):
        mem = self.spec["dram"]
        channels = positive(mem["channels"], "DRAM channels")
        bytes_per_burst = positive(mem["bytes_per_burst"], "bytes per burst")
        dram_mhz = positive(self.spec["mhz"]["dram"], "DRAM MHz")
        ticks_per_burst = positive(mem["ticks_per_burst"], "ticks per burst")
        return channels * bytes_per_burst * dram_mhz / (1000 * ticks_per_burst)

    def ms(self, cycles):
        return cycles / (self.mhz * 1000)

    def cycles(self, ms):
        return max(1, round(positive(ms, "service in ms") * self.mhz * 1000))


@dataclass(frozen=True)
class Prediction:
    case: str
    design: str
    method: str
    cycles: dict[str, int]

    def record(self, device):
        if not all(isinstance(x, str) and x.strip() for x in (self.case, self.design, self.method)):
            raise ValueError("Expected a case, design and estimation method")
        complete = self.cycles.get("complete") if isinstance(self.cycles, dict) else None
        if type(complete) is not int or complete <= 0 or any(
                not isinstance(k, str) or not k or type(t) is not int or t < 0 or t > complete
                for k, t in self.cycles.items()):
            raise ValueError("Report non-negative integer intervals within positive complete service")
        return dict(case=self.case, design=self.design, method=self.method, cycles=self.cycles,
                    ms={name: device.ms(t) for name, t in self.cycles.items()})


def available():
    return sorted(entry.name for entry in iter_modules(workloads.__path__)
                  if entry.ispkg and entry.name.isidentifier() and not entry.name.startswith("_"))


def request(workload, device, calibration, inputs):
    """Freeze a portable request with explicit profile and calibration identities."""
    return dict(schema="andante.request.v1", workload=workload, hardware=device.name,
                hardware_sha256=digest(device.spec), calibration=calibration, inputs=inputs)


def evaluate(job):
    """Return the uniform prediction and any workload-specific analysis separately."""
    if not isinstance(job, dict) or set(job) != {
            "schema", "workload", "hardware", "hardware_sha256", "calibration", "inputs"} or (
            job["schema"] != "andante.request.v1" or not isinstance(job["inputs"], dict)
            or not isinstance(job["calibration"], dict)):
        raise ValueError("Invalid workload request")
    name = job["workload"]
    if name not in available():
        raise ValueError(f"Unknown workload {name!r}")
    device = Hardware.load(job["hardware"])
    if job["hardware_sha256"] != digest(device.spec):
        raise ValueError("Hardware profile changed since calibration")
    adapter = import_module(f"{workloads.__name__}.{name}")
    rows = []
    seen = set()
    estimates, analysis = adapter.evaluate(device, job["calibration"], job["inputs"])
    for estimate in estimates:
        rows.append(estimate.record(device))
        key = (estimate.case, estimate.design)
        if key in seen:
            raise ValueError(f"Duplicate estimate for {key}")
        seen.add(key)
    if not rows:
        raise ValueError("Empty workload")
    result = dict(schema="andante.prediction.v1", workload=name, hardware=device.name,
                  hardware_sha256=job["hardware_sha256"], core_mhz=device.mhz,
                  request_sha256=digest(job), calibration_sha256=digest(job["calibration"]), results=rows)
    return result, analysis


def predict(job):
    """Return only the portable result. Hardware observations stay outside the request."""
    return evaluate(job)[0]
