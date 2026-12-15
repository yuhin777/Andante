"""Check the elaborated native arithmetic under every production SIMT core."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from xml.etree.ElementTree import iterparse


def cells(path):
    """Yield (instance path, original module name) from Verilator JSON or XML."""
    if Path(path).suffix == ".xml":
        for _, cell in iterparse(path, events=("start",)):
            if cell.tag == "netlist":
                break
            if cell.tag == "cell":
                yield cell.get("hier", ""), cell.get("submodname", "").split("__", 1)[0]
        return

    with open(path) as f:
        modules = {m["addr"]: m for m in json.load(f)["modulesp"] if m["type"] == "MODULE"}
    top, = [m for m in modules.values() if m["level"] == 1]

    # JSON lists parameter specializations once. Walk from the selected
    # top so each generated instance counts, even if it shares a module.
    def walk(nodes, parent):
        for node in nodes:
            if node["type"] == "GENBLOCK":
                yield from walk(node["itemsp"], parent + "." + node["name"])
            elif node["type"] == "CELL":
                module = modules[node["modp"]]
                hier = parent + "." + node["name"]
                yield hier, module["origName"]
                yield from walk(module["stmtsp"], hier)

    yield from walk(top["stmtsp"], top["name"])


def check(path, cores):
    # Each FMA PE has separate S and D datapaths. DIV/SQRT, CVT and NCP
    # handle both precisions in one unit. Count only the native SIMT FPU.
    width = 4 if cores == 2 else 8
    expected = Counter(VX_fma_unit=2 * width, VX_fdivsqrt_unit=1 if cores == 2 else 8,
                       VX_fcvt_unit=width, VX_fncp_unit=width)
    actual = defaultdict(Counter)
    for hier, kind in cells(path):
        owner, sep, _ = hier.partition(".u_simt_core.fpu.")
        if sep and kind in expected:
            actual[owner][kind] += 1
    if len(actual) != cores or any(counts != expected for counts in actual.values()):
        raise ValueError(f"expected {cores} cores with {expected}, observed {dict(actual)}")
    print(f"PASS native arithmetic in {cores} cores, units per core {dict(expected)}")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]))
