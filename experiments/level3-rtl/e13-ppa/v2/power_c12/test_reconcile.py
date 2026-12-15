"""Exercise known-answer monitor reports and corrupted accounting on a local copy."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from reconcile import controls, reconcile, require


def check(reader, legacy):
    result = controls(reader, legacy)
    require(len(result["bounded"]) == 9 and len(result["rejected_legacy"]) == 2, "Missing controls")
    owners = {"pair": "Sequential", **{f"check{i}": "Combinational" for i in range(7)}}
    data = reader / "e12_native"
    report = (data / "total.rpt").read_text()
    cells = (data / "cells.rpt").read_text()
    rows = cells.splitlines(keepends=True)
    with TemporaryDirectory() as tmp:
        one, two = Path(tmp)/"total.rpt", Path(tmp)/"cells.rpt"

        def reject(label, a=report, b=cells, expected=owners):
            one.write_text(a)
            two.write_text(b)
            try:
                reconcile(one, two, expected)
            except ValueError as exc:
                print("Rejected", label, exc)
                return
            raise AssertionError(label)

        reject("unit", a=report.replace("Watts", "mW"))
        reject("extra row", b=cells + rows[-1])
        reject("missing instance", b="".join(rows[:-1]))
        reject("renamed pin", b=cells.replace("check0", "check9"))
        reject("double counting", b=cells.replace(rows[3], rows[4].replace("check4", "check2")))
        reject("wrong group", expected=dict(owners, check2="Sequential"))
        reject("missing power group", a=report.replace("Clock", "Unknown"))
        reject("non-finite power", b=cells.replace(rows[3].split()[1], "nan", 1))
    print("PASS monitor cells and group accounting")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("legacy", type=Path)
    args = parser.parse_args()
    check(args.reader, args.legacy)
