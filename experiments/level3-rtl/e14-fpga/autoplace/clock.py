"""Check the generated U250 link before starting the physical experiment."""
import json
import re
import sys
from pathlib import Path


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check(root, mhz):
    require(mhz in (25, 40), "unsupported CU frequency")
    text = (root / "int/automation_summary_pre_synthesis.txt").read_text()
    rows = [list(map(str.strip, line.strip().strip("|").split("|"))) for line in text.splitlines()]
    require(sum(row[:5] == ["openbpu4_xrt_1", "openbpu4_xrt", "ap_clk", "N/A", f"{mhz}.00"]
                for row in rows) == 1, "invalid automation clock")
    base = root / "vivado/vpl/prj"
    bd = base / "prj.srcs/my_rm/bd/ulp"
    reset = f"rst_clk_wiz_{mhz}M"
    wrapper = (base / "prj.gen/my_rm/bd/ulp/synth/ulp.v").read_text()
    require(wrapper.count(".ap_clk(clk_wiz_clk_out1)") == 1 and
            wrapper.count(f".ap_rst_n({reset}_peripheral_aresetn)") == 1, "CU wiring")
    design = json.loads((bd / "ulp.bd").read_text())["design"]
    ports = {k: set(v.get("ports", [])) for k, v in design["nets"].items()}
    for k, expected in {
        "clk_wiz_clk_out1": {"clk_wiz/clk_out1", "openbpu4_xrt_1/ap_clk",
                             reset + "/slowest_sync_clk", "memory_subsystem/aclk4",
                             "ict_axi_ctrl_user_00/M01_ACLK"},
        "clk_wiz_locked": {"clk_wiz/locked", reset + "/dcm_locked"},
        reset + "_peripheral_aresetn": {reset + "/peripheral_aresetn", "openbpu4_xrt_1/ap_rst_n",
                                        "ict_axi_ctrl_user_00/M01_ARESETN"},
    }.items():
        require(ports[k] == expected, k)
    require({"clk_wiz/clk_in1", "ii_level1_wire/ulp_m_aclk_freerun_ref_00"} <=
            ports["ii_level1_wire_ulp_m_aclk_freerun_ref_00"], "MMCM reference")
    require({"ip_rs_axi_data_h2c_03/aclk", "ip_rs_axi_ctrl_user_03/aclk", "memory_subsystem/aclk2"}
            <= ports["ii_level1_wire_ulp_m_aclk_pcie_user_00"], "PCIe domain")
    require({"ss_ucs/aclk_kernel_00", "memory_subsystem/aclk1"} <= ports["ss_ucs_aclk_kernel_00"],
            "platform kernel domain")
    require("memory_subsystem/aresetn" in ports["ss_ucs_aresetn_kernel_00_slr0"], "DDR reset")
    interfaces = design["interface_nets"]
    require(set(interfaces["openbpu4_xrt_1_m_axi_gmem"]["interface_ports"]) ==
            {"openbpu4_xrt_1/m_axi_gmem", "memory_subsystem/S04_AXI"}, "memory port")
    require(set(interfaces["ict_axi_ctrl_user_00_M01_AXI"]["interface_ports"]) ==
            {"ict_axi_ctrl_user_00/M01_AXI", "openbpu4_xrt_1/s_axi_control"}, "control port")

    def ip(name):
        return json.loads((bd / "ip" / name / (name + ".xci")).read_text())["ip_inst"]

    wiz = ip("ulp_clk_wiz_0")["parameters"]
    params = wiz["component_parameters"]
    require(params["PRIMITIVE"][0]["value"] == "MMCM", "clock generator")
    factors = [float(params[k][0]["value"]) for k in (
        "PRIM_IN_FREQ", "MMCM_CLKFBOUT_MULT_F", "MMCM_DIVCLK_DIVIDE", "MMCM_CLKOUT0_DIVIDE_F")]
    require(factors == [100, 8, 1, 800 // mhz], "wizard settings")
    require(float(wiz["model_parameters"]["C_CLKOUT0_ACTUAL_FREQ"][0]["value"]) == mhz, "wizard output")
    cu = json.dumps(ip("ulp_openbpu4_xrt_1_0"))
    require(set(re.findall(r'"FREQ_HZ":\s*\[\s*\{\s*"value":\s*"(\d+)"', cu)) ==
            {str(mhz * 1000000)}, "CU metadata")
    print("Generated clock configuration verified", mhz, "MHz", factors)


if __name__ == "__main__":
    check(Path(sys.argv[1]), int(sys.argv[2]))
