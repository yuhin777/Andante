"""Negative tests against one archived point. Everything modified lives in a temporary directory."""
import argparse
from pathlib import Path
import shutil
import tempfile
from c12_point import read, require, store
from c12_point_audit import audit


def test(prior, pair, stage, reports, arm):
    result = audit(prior, pair, stage, reports, arm)
    require(result["ddr_checks"] == 512 and result["zero_slack_hold"] == 140, "Coverage")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "reports"
        shutil.copytree(reports, scratch)

        def reject(label, candidate=arm):
            try:
                audit(prior, pair, stage, scratch, candidate)
            except ValueError as error:
                print("rejected", label, str(error)[:70])
                return
            raise AssertionError(label)

        def tamper(file, before, after):
            path = scratch / file
            saved = path.read_text()
            require(before in saved, (file, before))
            path.write_text(saved.replace(before, after, 1))
            reject(file)
            path.write_text(saved)

        reject("arm", "andante" if arm == "native" else "native")
        for key in ("period_ps", "axi_slot_ps", "clock_slew_ps"):
            point = read(reports / "point.json")
            point[key] += 1
            store(scratch / "point.json", point)
            reject(key)
            shutil.copyfile(reports / "point.json", scratch / "point.json")
        tamper("repair.json", result["graph"], "0" * 64)
        tamper("screen.tcl", "set_input_delay -min 0", "set_input_delay -min 10")
        tamper("sta.log", "1666.50", "1667.00")
        tamper("sta.log", "tns max 0.000000", "tns max -1.000000")
        tamper("ddr_rise_min.rpt", "ddr_bytes_i[0]", "ddr_bytes_i[1]")
        tamper("ddr_fall_max.rpt", "Startpoint:", "Missing:")
        tamper("ddr_fall_min.rpt", "INVxp67", "INVx1")
        tamper("failing.txt", "(MET)", "(VIOLATED)")
        tamper("pulse.txt", "No paths found.", "0.01 (VIOLATED)")
        tamper("reg_min.rpt", "20.0000", "0.0000")
        (scratch / "violations.rpt").write_text("new endpoint")
        reject("electrical")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "pair", "stage", "reports"):
        parser.add_argument(key, type=Path)
    parser.add_argument("arm", choices=["native", "andante"])
    args = parser.parse_args()
    test(args.prior, args.pair, args.stage, args.reports, args.arm)
