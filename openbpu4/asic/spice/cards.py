"""Translate the original ASAP7 level-72 cards to ngspice OSDI. No refit."""
from pathlib import Path
import argparse
import hashlib
import re
import subprocess


CARDS = {
    "TT": "684708eec0f7d5960be1df6a045de811c8dd2d6b0e1ed7d0f805a3f697f262fc",
    "SS": "ae06193a1a31e72d759a852dabda5b4c02b631068a34a02731e7285fa7e7b302",
    "FF": "cdb1f67e81cbfb49cd9f570c276dcdbab860cd1f06deb1878d0e1137911c5b56",
}


def cards(corner):
    raw = Path(corner + ".pm").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CARDS[corner]:
        raise ValueError(f"Review the ASAP7 {corner} card before simulation")
    src = raw.decode()
    out = [src.split(".model")[0].strip()]
    seen = set()
    for chunk in src.split(".model")[1:]:
        name, kind, values = chunk.strip().split(maxsplit=2)
        if name not in ("nmos_sram", "pmos_sram", "nmos_rvt", "pmos_rvt"):
            continue
        assert name.startswith(kind + "_") and name not in seen
        seen.add(name)
        lines = [s.strip().lstrip("+") for s in values.splitlines()
                 if s.strip() and not s.strip().startswith("*")]
        params = {}
        for line in lines:
            while line.strip():
                m = re.match(r"\s*(\w+)\s*=\s*([+\-0-9.eE]+)", line)
                assert m, (name, line)
                key, value = m.groups()
                assert key not in params, key
                params[key] = value
                line = line[m.end():]
        assert params.pop("level") == "72" and params.pop("version") == "107"
        out.append(f".model {name} bsimcmg devtype={int(kind == 'nmos')}")
        out.extend(f"+ {k}={v}" for k, v in params.items())
    assert len(seen) == 4
    return "\n".join(out)


def campaign(*, load_sweep=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("workers", type=int, help="number of reserved CPUs")
    if load_sweep:
        parser.add_argument("scope", choices=("light", "full"), nargs="?", default="full")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Reserve at least one CPU")
    return args


def simulate(path, deck):
    path.mkdir(parents=True)
    (path / "deck.sp").write_text(deck)
    root = Path.cwd()
    with (path / "log").open("w") as f:
        ret = subprocess.run([root / "ngspice", "-n", "-b", "deck.sp"], cwd=path,
                             stdout=f, stderr=subprocess.STDOUT, timeout=180)
    log = (path / "log").read_text()
    # This standalone binary has no system init file. The OSDI module
    # is loaded explicitly. Only tolerate recovered DC startup iterations.
    checked = log.replace("Warning: can't find the initialization file spinit.", "")
    checked = re.sub(r"(?:Warning: singular matrix:[^\n]*\n|\s)*"
                     r"Note: Starting dynamic gmin stepping"
                     r"(?:Warning: singular matrix:[^\n]*\n|\s)*"
                     r"Note: Dynamic gmin stepping completed", "", checked)
    if "Note: Source stepping completed" in checked:
        prefix, checked_tail = checked.split("Note: Source stepping completed", 1)
        prefix = re.sub(r"(?m)^Warning: (?:singular matrix:.*|(?:True|Dynamic) gmin stepping failed)$", "", prefix)
        checked = prefix + checked_tail
    if ret.returncode or re.search(
            r"error|warning|unknown|unrecognized|singular|ignored|aborted|failed", checked, re.I):
        raise RuntimeError(f"{path}: {log[:1300]}\n{log[-300:]}")


def device(d, g, s, b, p=False, fins=1, model="rvt"):
    return f"{d} {g} {s} {b} {'p' if p else 'n'}mos_{model} l=20n nfin={fins}"


def sanity(corner):
    path = Path("reports") / corner
    lines = ["ASAP7 CMG DC and FO4 sanity", cards(corner), ".temp 25", "Vdd v 0 0.7"]
    for model in ("sram", "rvt"):
        for p in (False, True):
            d = ("p" if p else "n") + model
            source, gate = ("v", "0") if p else ("0", "v")
            lines.extend([f"V{d} {d} 0 {0 if p else 0.7}",
                          f"N{d} " + device(d, gate, source, source, p, 1, model)])
    lines.append("Vin in 0 pulse(0 .7 50p 10p 10p 100p 250p)")
    for i in range(5):
        g = "in" if not i else "y0"
        lines.append(f"Nn{i} " + device(f"y{i}", g, "0", "0"))
        lines.append(f"Np{i} " + device(f"y{i}", g, "v", "v", True))
    lines.extend([".control", f"pre_osdi {Path.cwd()}/bsimcmg.osdi", "op",
                  "print i(vnsram) i(vpsram) i(vnrvt) i(vprvt)",
                  "tran .2p 300p", "meas tran tf trig v(in) val=.35 rise=1 targ v(y0) val=.35 fall=1",
                  "meas tran tr trig v(in) val=.35 fall=1 targ v(y0) val=.35 rise=1",
                  "quit", ".endc", ".end"])
    simulate(path, "\n".join(lines) + "\n")
    log = (path / "log").read_text()
    for key, expected in (("i(vnsram)", -1), ("i(vpsram)", 1), ("i(vnrvt)", -1),
                          ("i(vprvt)", 1), ("tf", 1), ("tr", 1)):
        v = float(re.search("^" + re.escape(key) + r"\s*=\s*(\S+)", log, re.M).group(1))
        assert 0 < expected * v < (1e-3 if key.startswith("i") else 1e-10)
        print(corner, key, v)


if __name__ == "__main__":
    for process in ("TT", "SS", "FF"):
        sanity(process)
