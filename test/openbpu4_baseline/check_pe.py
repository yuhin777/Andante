"""Check the elaborated native arithmetic under every production SIMT core."""
from collections import Counter, defaultdict
import sys
from xml.etree.ElementTree import iterparse


def check(path, cores):
    # Each FMA PE has separate S and D datapaths. DIV/SQRT, CVT and NCP
    # handle both precisions in one unit. Exclude dedicated IDX arithmetic.
    width = 4 if cores == 2 else 8
    expected = Counter(VX_fma_unit=2 * width, VX_fdivsqrt_unit=1 if cores == 2 else 8,
                       VX_fcvt_unit=width, VX_fncp_unit=width)
    actual = defaultdict(Counter)
    for _, cell in iterparse(path, events=("start",)):
        if cell.tag == "netlist":
            break  # The elaborated instance tree precedes the module bodies.
        if cell.tag != "cell":
            continue
        owner, sep, _ = cell.get("hier", "").partition(".u_simt_core.fpu.")
        kind = cell.get("submodname", "").split("__", 1)[0]
        if sep and kind in expected:
            actual[owner][kind] += 1
    if len(actual) != cores or any(counts != expected for counts in actual.values()):
        raise ValueError(f"expected {cores} cores with {expected}, observed {dict(actual)}")
    print(f"PASS native arithmetic in {cores} cores, units per core {dict(expected)}")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]))
