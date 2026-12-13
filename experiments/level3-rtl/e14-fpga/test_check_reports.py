"""Synthetic report acceptance and negative tests. No Vivado required."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from check_reports import check


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stage, self.mode = "routed", "engine"
        self.status = dict(clock="clk", period_ns=20, kernel_registers=10, data_inputs=1035,
                           outputs=668, clock_site="BUFGCE_X0Y116", fully_routed=1, route_errors=0,
                           global_min=0.1, global_max=1, kernel_min=0.1, kernel_max=1)
        keys = ("no_clock constant_clock pulse_width_clock unconstrained_internal_endpoints "
                "no_input_delay no_output_delay multiple_clock generated_clocks loops "
                "partial_input_delay partial_output_delay latch_loops")
        self.text = "".join(f"checking {k} (0)\n" for k in keys.split()) + (
            "Design State : Fully Routed\nDesign Timing Summary\n"
            "WNS(ns) ... TPWS Total Endpoints\n-----------------\n1 0 0 8 0.1 0 0 8 0 0 0 8\n")

    def write(self, name, value):
        (self.root / f"{self.stage}.{name}").write_text(value)

    def run_check(self):
        self.write("status.tsv", "".join(f"{k}\t{v}\n" for k, v in self.status.items()))
        self.write("timing.rpt", self.text)
        self.write("check_timing.rpt", self.text)
        self.write("clocks.rpt", "clk")
        with contextlib.redirect_stdout(io.StringIO()):
            check(self.root, self.stage, self.mode)

    def linked(self):
        self.stage, self.mode = "final", "folded"
        self.status.update(engine0="core0/engine", engine1="core1/engine", pcie_period_ns=4,
                           core0_registers=2, core1_registers=2, core0_min=0, core0_max=0,
                           core1_min=0, core1_max=0, dfx_errors=0)
        for delay in ("min", "max"):
            self.write(f"pcie.{delay}.rpt", "Slack (MET)")
        self.write("slr.rpt", "SLR0")
        self.write("dfx.rpt", "HDPR")
        unit = dict(cu_name="openbpu4_xrt_1", kernel_name="openbpu4_xrt",
                    clocks=[dict(port_name="ap_clk", id="not_specified")])
        clock = dict(id=2, type="FIXED", orig_name="ii_level1_wire_ulp_m_aclk_ctrl_00",
                     spec_frequency=50, spec_period=20)
        design = dict(xsa=dict(clocks=[clock]),
                      xclbin=dict(user_regions=[dict(compute_units=[unit])]))
        self.write("system.json", json.dumps(dict(system_diagram_metadata=design)))
        self.write("connections.txt", "Compute Unit: openbpu4_xrt_1\n"
                   "Source Pin: ii_level1_wire/ulp_m_aclk_ctrl_00\n"
                   "Destination Pin: openbpu4_xrt_1/ap_clk\n")

    def test_ooc(self):
        self.run_check()
        for field, value in dict(clock_site="other", data_inputs=1034, outputs=667, period_ns=10,
                                 fully_routed=0, route_errors=1, kernel_min=-0.02).items():
            old = self.status[field]
            self.status[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_check()
            self.status[field] = old

    def test_coverage_and_slack(self):
        original = self.text
        for field in ("no_clock", "no_input_delay", "partial_output_delay"):
            self.text = original.replace(f"{field} (0)", f"{field} (1)")
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_check()
        for summary in ("1 0 0 8 0 0 0 8", "1 0 0 8 0.1 0 0 8 -1 -1 1 8"):
            self.text = original.rsplit("\n", 2)[0] + "\n" + summary
            with self.assertRaises(ValueError):
                self.run_check()

    def test_linked(self):
        self.linked()
        self.run_check()
        self.write("pcie.min.rpt", "Slack (VIOLATED)")
        with self.assertRaises(ValueError):
            self.run_check()
        self.write("pcie.min.rpt", "Slack (MET)")
        for field, value in dict(pcie_period_ns=20, engine1=self.status["engine0"],
                                 core1_max=-0.1, core0_registers=0, dfx_errors=1).items():
            old = self.status[field]
            self.status[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_check()
            self.status[field] = old
        self.write("connections.txt", "no binding")
        with self.assertRaises(ValueError):
            self.run_check()


if __name__ == "__main__":
    unittest.main()
