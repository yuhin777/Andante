"""Wire format and manifest checks for simulation counters."""

import re


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


JOIN = """start done status_end preload_bytes read_bytes write_bytes ar_denied aw_denied w_denied
          r_pending b_pending tma0 tma1 l1r0 l1r1 l1w0 l1w1 idx0 idx1 fold0 fold1
          l2_write l2_hit l2_alloc l2_join l2_install l2_fill l2_read_full l2_write_full"""
AXI = "strobe_bytes r_denied b_denied concurrent0 concurrent1"
HART = """fold_start fold_last fold_busy fold_issue fold_live fold_wait fold_clear groups service
          main_while_fold_busy instructions fp_start wide fp4 tma_live window_live mma_live
          waiting smem_blocked gmem_blocked pending exec hazard wb_stall fp_denied idx_start
          mma_accept l1w_wait l1r_wait tma_wait idx_wait fold_wait_store fold_retire"""
STATES = """issue fp_denied hazard wb_stall exec_other available closing_or_idle
            warp_waiting pending smem_blocked gmem_blocked other"""
V2 = """k16 k32 k64 k16_return k32_return k64_return pop end_slice slice_return guard executing
        a_unavailable b_unavailable c_unavailable no_credit queue_not_ready accepted raw_denied
        raw_grant stripe_fill stripe_write copy_denied copy_fire vec_smem_denied vec_smem_grant
        mulmax pack update vec_launch vec_busy vec_done commit smem_mask_bytes tmem_mask_bytes
        d_ack f_write_lanes x_write_lanes warp0 warp1 warp2 warp3 warp4 warp5 warp6 warp7"""


def fields(keys, values):
    keys = keys.split()
    require(len(keys) == len(values), f"bad record for {keys[0]}")
    return dict(zip(keys, map(int, values)))


def hashes(path):
    result = {}
    for line in path.read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name not in result and re.fullmatch("[0-9a-f]{64}", sha), f"bad digest entry {name}")
        result[name] = sha
    return result
