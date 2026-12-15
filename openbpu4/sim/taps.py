"""Generate passive, fixed-width packed probes for the E12 observation window."""
from pathlib import Path
import sys


def probes(fold, boundary=True):
    cluster = "dut.kernel.cluster."
    if boundary:
        # The clock is accounted for separately using the absolute tick count.
        # Observe the cluster pins directly through preload and launch clear.
        for item in ("rst_n launch_clear_i core_run_en_i preload_drained_i preload_err_valid_i "
                     "preload_err_addr_i/64 code_buffer_i/64 data_buffer_i/64 ddr_bytes_i/64 "
                     "expected_ctas_per_core_i/32 scan_rows_i/11 timeout_cycles_i/64 "
                     "iram_preload_we_i iram_preload_addr_i/12 iram_preload_wdata_i/64 "
                     "cluster_done_o first_err_o/4 err_core_id_o err_addr_o/64 elapsed_cycles_o/64 "
                     "cores_idle_o/2 l1d_drained_o/2 engines_idle_o/10 l2_drained_o").split():
            name, _, width = item.partition("/")
            yield cluster+name, int(width or 1)
    for bus in ["s_axi_control", "m_axi_gmem"]:
        names = {
            "awaddr": 12 if bus == "s_axi_control" else 64,
            "araddr": 12 if bus == "s_axi_control" else 64,
            "wdata": 32 if bus == "s_axi_control" else 512,
            "rdata": 32 if bus == "s_axi_control" else 512,
            "wstrb": 4 if bus == "s_axi_control" else 64, "bresp": 2, "rresp": 2,
        }
        for ch in ["ar", "aw", "r", "w", "b"]:
            names[ch+"valid"] = names[ch+"ready"] = 1
        if bus == "m_axi_gmem":
            for ch in ["ar", "aw", "b", "r"]:
                names[ch+"id"] = 4
            names["wlast"] = names["rlast"] = 1
            for ch in ["aw", "ar"]:
                names[ch+"size"], names[ch+"len"], names[ch+"burst"] = 3, 8, 2
        for name, width in names.items():
            yield "dut."+bus+"_"+name, width
            if boundary and bus == "m_axi_gmem":
                yield cluster+"m_axi_"+name, width
    for c in range(2):
        core = f"dut.kernel.cluster.gen_core[{c}].core."
        sub = core + "u_async_subsystem_top."
        tc = sub + "u_tensor."
        for prefix, fields in [
            (core+"u_simt_core.", "pc/64 wid/3 active_q/8 pending_q/8 exec_q issue"),
            (tc, "mma_cmd/97 mma_cmd_valid mma_cmd_ready vec_cmd/97 vec_cmd_valid vec_cmd_ready "
                 "vec_active/97 vec_busy vec_done vec_flags/5 vec_slot_live/2 "
                 "tc_smem_rd_req/14 tc_smem_rd_req_valid tc_smem_rd_req_ready "
                 "tc_smem_rd_rsp/1029 tc_smem_rd_rsp_valid "
                 "wide_beat/850 wide_beat_valid wide_beat_ready k32_beat_valid k32_beat_ready "
                 "fp4_beat/897 fp4_beat_valid fp4_beat_ready d_slice/1036 d_slice_valid d_slice_ready "
                 "win_rd_req/224 win_rd_req_valid/16 win_rd_req_ready/16 "
                 "win_wr_req/2336 win_wr_req_valid/16 win_wr_req_ready/16 win_wr_ack_valid/16 "
                 "tc_d_wr_req_valid/16 tc_d_wr_req_ready/16 tc_d_wr_ack_valid/16"),
            (tc+"engine.", "copy_valid copy_ready copy_data/1024 raw_valid raw_ready "
                           "first_beat end_slice block_short operands_ready"),
            (sub+"u_smem_fabric.", "read_enable/32 write_enable/32 read_addr/288 write_addr/288 "
                                    "read_q/1024 write_data/1024 write_byte_mask/128"),
            (tc+"tmem.", "rd_en_q/16 wr_en_q/16 rd_addr_q/128 wr_addr_q/128 "
                         "rd_data/2048 wr_data_q/2048 wr_mask_q/256"),
            (sub+"gen_fold.engine.", "busy_o issue live input_wait rank_valid rank/32 "
                                     "scorer.low_dot/32 scorer.high_dot/32" if fold else ""),
        ]:
            for item in fields.split():
                path, _, width = item.partition("/")
                yield prefix+path, int(width or 1)


def generate(out, fold):
    ports, wires, bindings = [], [], []
    for i, (path, width) in enumerate(probes(fold)):
        # Round small probes up to three words for uniform VlWide access.
        pad = max(0, 96-width)
        name = f"observed_{i}"
        ports.append(f"output wire [{width+pad-1}:0] {name},")
        expr = f"{{{pad}'d0,{path}}}" if pad else path
        wires.append(f"assign {name} = {expr};")
        bindings.append(f'add("{path}", {width}, &d.{name}[0]);')
    for name, content in (("tap_ports.svh", ports), ("tap_wires.svh", wires),
                          ("tap_bind.inc", bindings)):
        (out/name).write_text("\n".join(content)+"\n")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), int(sys.argv[2]))
