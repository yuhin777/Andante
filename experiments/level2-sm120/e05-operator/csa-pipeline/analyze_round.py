#!/usr/bin/env python3
"""Parse FlashGPU-Sim logs, verification reports, and Andante B trace artifacts.

Computes exact pre-registered metrics for SM120 closed-loop CSA evaluation:
  - T_native, T_serial, T_pipeline (total timed operator cycles via gpu_tot_sim_cycle,
    plus active kernel cycles excluding the 5,500-cycle per-launch latency).
  - Exact Serial per-group decomposition from events.csv and kernel boundaries:
      T_pre, P_g, C_g (both raw event span and launch-free active Consumer span),
      inter_gap_g, and T_post, verifying cycle conservation:
      T_pre + sum_g (P_g + C_g + inter_gap_g) + T_post == T_serial.
  - Zero-contention two-stage ideal pipeline recurrence T_ideal.
  - Shared-resource service lower bounds T_LB_DRAM (nominal & calibrated simple-DRAM),
    T_LB_L2, T_LB_ICNT, and composite T_LB.
  - S_main = T_native / T_pipeline, S_sched = T_serial / T_pipeline,
    eta = (T_serial - T_pipeline) / (T_serial - T_ideal) ('N/A' when M == 1 or denom == 0),
    and steady-state completion interval delta_T_ss across interior groups g in [2, M - 2].
  - ConcurrentProducer-Consumer timeline & hardware stall breakdown.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

# Calibrated sparse-5090 architectural constants (PREREGISTRATION.md Section 2.1 & 3.2)
CORE_FREQ_MHZ = 2895.0
ICNT_FREQ_MHZ = 2895.0
L2_FREQ_MHZ = 2317.0
DRAM_FREQ_MHZ = 13801.0

CORE_TO_L2_RATIO = CORE_FREQ_MHZ / L2_FREQ_MHZ  # 2895 / 2317
LAUNCH_LATENCY_CYCLES = 5500
SECTOR_BYTES = 32
NUM_SMS = 170
DOMAIN_LINK_BYTES_PER_CYCLE = 64.0

# GDDR7 board bandwidth vs calibrated simple-DRAM ceiling in bytes per 2.895 GHz core cycle
DRAM_NOM_GBPS = 1792.0
DRAM_SIM_GBPS = 1766.528  # 16 channels * 32 B * 13.801 GHz / 4
DRAM_NOM_BYTES_PER_CORE_CYCLE = DRAM_NOM_GBPS / (CORE_FREQ_MHZ / 1000.0)  # ~618.998273
DRAM_SIM_BYTES_PER_CORE_CYCLE = DRAM_SIM_GBPS / (CORE_FREQ_MHZ / 1000.0)  # ~610.199655

L2_READ_ACC_TYPES = {
    "GLOBAL_ACC_R",
    "CONST_ACC_R",
    "INST_ACC_R",
    "TEXTURE_ACC_R",
    "LOCAL_ACC_R",
    "TMA_ACC_R",
    "CP_ASYNC_ACC_R",
    "L1_WR_ALLOC_R",
}

L2_WRITE_ACC_TYPES = {
    "GLOBAL_ACC_W",
    "LOCAL_ACC_W",
    "L1_WRBK_ACC",
    "TMA_ACC_W",
}

RE_KERNEL_NAME = re.compile(r"^\s*kernel_name\s*=\s*(\S+)")
RE_KERNEL_UID = re.compile(r"^\s*kernel_launch_uid\s*=\s*(\d+)")
RE_GPU_SIM_CYCLE = re.compile(r"^\s*gpu_sim_cycle\s*=\s*(\d+)")
RE_GPU_TOT_CYCLE = re.compile(r"^\s*gpu_tot_sim_cycle\s*=\s*(\d+)")
RE_L1D_STAT = re.compile(r"^\s*L1D_total_cache_(accesses|misses|pending_hits|reservation_fails)\s*=\s*(\d+)")
RE_L2_STAT = re.compile(r"^\s*L2_total_cache_(accesses|misses|pending_hits|reservation_fails)\s*=\s*(\d+)")
RE_L2_BD = re.compile(r"^\s*L2_cache_stats_breakdown\[([A-Z0-9_]+)\]\[([A-Z0-9_]+)\]\s*=\s*(\d+)")
RE_DRAM_LINE = re.compile(
    r"^\s*n_cmd=(\d+)\s+n_nop=(\d+)\s+n_act=(\d+)\s+n_pre=(\d+)\s+n_ref_event=(\d+)\s+"
    r"n_req=(\d+)\s+n_rd=(\d+)\s+n_rd_L2_A=(\d+)\s+n_write=(\d+)\s+n_wr_bk=(\d+)"
)
RE_ICNT_MEM_TO_SIMT = re.compile(r"^\s*icnt_total_pkts_mem_to_simt\s*=\s*(\d+)")
RE_ICNT_SIMT_TO_MEM = re.compile(r"^\s*icnt_total_pkts_simt_to_mem\s*=\s*(\d+)")
RE_REQ_NET_PKTS = re.compile(r"^\s*Req_Network_injected_packets_num\s*=\s*(\d+)")
RE_REP_NET_PKTS = re.compile(r"^\s*Reply_Network_injected_packets_num\s*=\s*(\d+)")


def cycles_to_us(cycles: float | int) -> float:
    return float(cycles) / CORE_FREQ_MHZ


def _new_stat_block(kernel_name: str, uid: int | None = None) -> dict[str, Any]:
    return {
        "kernel_name": kernel_name,
        "kernel_uid": uid,
        "gpu_sim_cycle": 0,
        "gpu_tot_sim_cycle": 0,
        "l1d": {
            "accesses": 0,
            "misses": 0,
            "pending_hits": 0,
            "reservation_fails": 0,
        },
        "l2": {
            "accesses": 0,
            "misses": 0,
            "pending_hits": 0,
            "reservation_fails": 0,
            "breakdown": {},
        },
        "dram_channels": [],
        "icnt": {
            "pkts_mem_to_simt": 0,
            "pkts_simt_to_mem": 0,
            "req_net_injected": 0,
            "reply_net_injected": 0,
        },
    }


def parse_sim_log(log_path: Path) -> dict[str, Any]:
    """Parse all GPGPU-Sim kernel stat snapshots and final cumulative counters."""
    blocks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    pending_uid: int | None = None
    stream_wait_polls = 0
    stream_event_updates = 0

    with log_path.open("r", errors="replace") as f:
        for line in f:
            if "stream wait event processing" in line:
                stream_wait_polls += 1
                continue
            if line.startswith("event update"):
                stream_event_updates += 1
                continue

            m_uid = RE_KERNEL_UID.match(line)
            if m_uid:
                pending_uid = int(m_uid.group(1))
                if cur is not None and cur["kernel_uid"] is None:
                    cur["kernel_uid"] = pending_uid
                continue

            m_kn = RE_KERNEL_NAME.match(line)
            if m_kn:
                if cur is not None:
                    blocks.append(cur)
                cur = _new_stat_block(m_kn.group(1), pending_uid)
                pending_uid = None
                continue

            if cur is None:
                continue

            m = RE_GPU_SIM_CYCLE.match(line)
            if m:
                cur["gpu_sim_cycle"] = int(m.group(1))
                continue

            m = RE_GPU_TOT_CYCLE.match(line)
            if m:
                cur["gpu_tot_sim_cycle"] = int(m.group(1))
                continue

            m = RE_L1D_STAT.match(line)
            if m:
                cur["l1d"][m.group(1)] = int(m.group(2))
                continue

            m = RE_L2_STAT.match(line)
            if m:
                cur["l2"][m.group(1)] = int(m.group(2))
                continue

            m = RE_L2_BD.match(line)
            if m:
                acc_t, status, val = m.group(1), m.group(2), int(m.group(3))
                cur["l2"]["breakdown"].setdefault(acc_t, {})[status] = val
                continue

            m = RE_DRAM_LINE.match(line)
            if m:
                cur["dram_channels"].append(
                    {
                        "n_cmd": int(m.group(1)),
                        "n_nop": int(m.group(2)),
                        "n_act": int(m.group(3)),
                        "n_pre": int(m.group(4)),
                        "n_ref": int(m.group(5)),
                        "n_req": int(m.group(6)),
                        "n_rd": int(m.group(7)),
                        "n_rd_L2_A": int(m.group(8)),
                        "n_write": int(m.group(9)),
                        "n_wr_bk": int(m.group(10)),
                    }
                )
                continue

            m = RE_ICNT_MEM_TO_SIMT.match(line)
            if m:
                cur["icnt"]["pkts_mem_to_simt"] = int(m.group(1))
                continue

            m = RE_ICNT_SIMT_TO_MEM.match(line)
            if m:
                cur["icnt"]["pkts_simt_to_mem"] = int(m.group(1))
                continue

            m = RE_REQ_NET_PKTS.match(line)
            if m:
                cur["icnt"]["req_net_injected"] = int(m.group(1))
                continue

            m = RE_REP_NET_PKTS.match(line)
            if m:
                cur["icnt"]["reply_net_injected"] = int(m.group(1))
                continue

    if cur is not None:
        blocks.append(cur)

    if not blocks:
        raise ValueError(f"No kernel stats blocks found in simulator log: {log_path}")

    # Summarize per-kernel deltas and final cumulative totals
    kernels_summary: list[dict[str, Any]] = []
    prev_tot = 0
    for idx, b in enumerate(blocks):
        tot = b["gpu_tot_sim_cycle"]
        sim_c = b["gpu_sim_cycle"]
        wall_delta = tot - prev_tot
        kernels_summary.append(
            {
                "index": idx,
                "kernel_name": b["kernel_name"],
                "kernel_uid": b["kernel_uid"],
                "gpu_sim_cycle": sim_c,
                "gpu_tot_sim_cycle": tot,
                "wall_delta_from_prev": wall_delta,
            }
        )
        prev_tot = tot

    final = blocks[-1]
    gpu_tot_sim_cycle = final["gpu_tot_sim_cycle"]
    num_launches = len(blocks)
    sum_gpu_sim_cycle = sum(b["gpu_sim_cycle"] for b in blocks)

    # Check how launch latency is accounted in sequential launches:
    # In GPGPU-Sim, while m_launch_latency counts down from 5500 -> 0 with no active kernel,
    # gpu_tot_sim_cycle advances (if another kernel is running) or launch gap shows in wall_delta - gpu_sim_cycle.
    nominal_launch_tax = num_launches * LAUNCH_LATENCY_CYCLES
    unaccounted_wall_gap = gpu_tot_sim_cycle - sum_gpu_sim_cycle

    dram_chs = final["dram_channels"]
    # Keep last 16 channel entries if multiple dumps occurred inside one block
    if len(dram_chs) > 16:
        dram_chs = dram_chs[-16:]

    dram_rd_sectors = sum(ch["n_rd"] + ch["n_rd_L2_A"] for ch in dram_chs)
    dram_wr_sectors = sum(ch["n_write"] + ch["n_wr_bk"] for ch in dram_chs)
    dram_tot_sectors = dram_rd_sectors + dram_wr_sectors
    dram_rd_bytes = dram_rd_sectors * SECTOR_BYTES
    dram_wr_bytes = dram_wr_sectors * SECTOR_BYTES
    dram_tot_bytes = dram_tot_sectors * SECTOR_BYTES

    # L2 breakdown sector totals
    bd = final["l2"]["breakdown"]
    l2_read_sectors = 0
    l2_write_sectors = 0
    for acc_t, st_map in bd.items():
        # Count accepted accesses (HIT + HIT_RESERVED + MISS + SECTOR_MISS + MSHR_HIT if TOTAL_ACCESS absent)
        if "TOTAL_ACCESS" in st_map:
            acc_cnt = st_map["TOTAL_ACCESS"]
        else:
            acc_cnt = (
                st_map.get("HIT", 0)
                + st_map.get("HIT_RESERVED", 0)
                + st_map.get("MISS", 0)
                + st_map.get("SECTOR_MISS", 0)
            )
        if acc_t in L2_READ_ACC_TYPES:
            l2_read_sectors += acc_cnt
        elif acc_t in L2_WRITE_ACC_TYPES:
            l2_write_sectors += acc_cnt

    l2_lookup_sectors = final["l2"]["accesses"]
    l2_fill_sectors = dram_rd_sectors
    l2_req_sectors = l2_lookup_sectors
    l2_resp_sectors = l2_read_sectors if l2_read_sectors > 0 else final["icnt"]["pkts_mem_to_simt"]
    l2_data_sectors = l2_lookup_sectors + l2_fill_sectors

    return {
        "log_path": str(log_path),
        "gpu_tot_sim_cycle": gpu_tot_sim_cycle,
        "gpu_tot_us": cycles_to_us(gpu_tot_sim_cycle),
        "num_kernel_blocks": num_launches,
        "sum_gpu_sim_cycle": sum_gpu_sim_cycle,
        "nominal_serial_launch_cycles": nominal_launch_tax,
        "wall_minus_sum_kernel_sim_cycles": unaccounted_wall_gap,
        "active_cycles_excl_nominal_launch": max(0, gpu_tot_sim_cycle - nominal_launch_tax),
        "stream_wait_event_poll_lines": stream_wait_polls,
        "stream_event_updates": stream_event_updates,
        "kernels": kernels_summary,
        "l1d": final["l1d"],
        "l2": {
            "accesses": final["l2"]["accesses"],
            "misses": final["l2"]["misses"],
            "pending_hits": final["l2"]["pending_hits"],
            "reservation_fails": final["l2"]["reservation_fails"],
            "read_sectors": l2_read_sectors,
            "write_sectors": l2_write_sectors,
            "lookup_sectors": l2_lookup_sectors,
            "req_sectors": l2_req_sectors,
            "resp_sectors": l2_resp_sectors,
            "fill_sectors": l2_fill_sectors,
            "data_sectors": l2_data_sectors,
        },
        "dram": {
            "channels_parsed": len(dram_chs),
            "read_sectors": dram_rd_sectors,
            "write_sectors": dram_wr_sectors,
            "total_sectors": dram_tot_sectors,
            "read_bytes": dram_rd_bytes,
            "write_bytes": dram_wr_bytes,
            "total_bytes": dram_tot_bytes,
            "total_act": sum(ch["n_act"] for ch in dram_chs),
            "total_pre": sum(ch["n_pre"] for ch in dram_chs),
        },
        "icnt": final["icnt"],
    }


def parse_events_csv(events_path: Path) -> dict[str, Any]:
    """Parse Andante B events.csv into per-row and per-group timing summaries."""
    rows: list[dict[str, int]] = []
    with events_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            rows.append({k: int(v) for k, v in raw.items()})

    by_group: dict[int, list[dict[str, int]]] = {}
    for r in rows:
        by_group.setdefault(r["group_id"], []).append(r)

    groups: list[dict[str, Any]] = []
    for gid in sorted(by_group.keys()):
        evs = by_group[gid]
        # Mode 1 is SCORE_SHARD; Mode 0 (SCORE_SELECT) and Mode 2 (SELECT_MERGE) publish final row IDs.
        final_evs = [e for e in evs if e["mode"] != 1]
        if not final_evs:
            final_evs = evs

        sub_min = min(e["submit_cycle"] for e in evs)
        sub_max = max(e["submit_cycle"] for e in evs)
        desc_max = max(e["desc_done_cycle"] for e in evs)
        admit_min = min(e["admit_cycle"] for e in evs if e["admit_cycle"] > 0) if any(e["admit_cycle"] > 0 for e in evs) else 0
        admit_max = max(e["admit_cycle"] for e in evs)
        dot_first_vals = [e["first_dot_cycle"] for e in evs if e["first_dot_cycle"] > 0]
        dot_first = min(dot_first_vals) if dot_first_vals else 0
        dot_last = max(e["last_dot_cycle"] for e in evs)
        topk_max = max(e["topk_done_cycle"] for e in final_evs)
        pub_min = min(e["id_publish_cycle"] for e in final_evs)
        pub_max = max(e["id_publish_cycle"] for e in final_evs)

        dep_vals = [e["first_dep_gather_cycle"] for e in final_evs if e["first_dep_gather_cycle"] > 0]
        dep_min = min(dep_vals) if dep_vals else 0
        dep_max = max(dep_vals) if dep_vals else 0

        wb_vals = [e["final_writeback_cycle"] for e in final_evs if e["final_writeback_cycle"] > 0]
        wb_max = max(wb_vals) if wb_vals else 0

        rel_vals = [e["slot_release_cycle"] for e in final_evs if e["slot_release_cycle"] > 0]
        rel_min = min(rel_vals) if rel_vals else 0
        rel_max = max(rel_vals) if rel_vals else 0

        # Per-row link bytes estimate on this group:
        #   - Q + weights link when mode != 2 and candidates > 0 and slot % 4 != 0: 64 * 72 = 4608 B
        #   - Rank output link when slot % 2 == 1: 4*valid_count + 8 (mode 0/2) or 8*512 + 8 (mode 1)
        #   - Merge input link when mode == 2 and slot % 2 == 1: candidates * 512 * 8
        groups.append(
            {
                "group_id": gid,
                "num_events": len(evs),
                "num_final_rows": len(final_evs),
                "total_candidates_scanned": sum(e["candidates"] for e in evs if e["mode"] != 2),
                "submit_min": sub_min,
                "submit_max": sub_max,
                "desc_done_max": desc_max,
                "admit_min": admit_min,
                "admit_max": admit_max,
                "first_dot_min": dot_first,
                "last_dot_max": dot_last,
                "topk_done_max": topk_max,
                "id_publish_min": pub_min,
                "id_publish_max": pub_max,
                "first_dep_gather_min": dep_min,
                "first_dep_gather_max": dep_max,
                "final_writeback_max": wb_max,
                "slot_release_min": rel_min,
                "slot_release_max": rel_max,
                "producer_span_cycles": pub_max - sub_min,
                "publish_skew_cycles": pub_max - pub_min,
                "pub_to_dep_gather_min_cycles": (dep_min - pub_min) if (dep_min > 0 and pub_min > 0) else None,
                "pub_max_to_wb_max_cycles": (wb_max - pub_max) if (wb_max > 0 and pub_max > 0) else None,
            }
        )

    # Compute per-domain cross-SM link bytes from event slot assignments
    domain_link_bytes: dict[int, int] = {}
    for e in rows:
        dom = e["domain"]
        slot = e["slot"]
        mode = e["mode"]
        cands = e["candidates"]
        vcnt = e["valid_count"]
        lb = 0
        if mode == 2:
            if (slot % 2) == 1:
                lb += cands * 512 * 8
                lb += 4 * vcnt + 8
        elif mode == 1:
            if cands > 0 and (slot % 4) != 0:
                lb += 64 * 72
            if (slot % 2) == 1:
                lb += 8 * 512 + 8
        else:
            if cands > 0 and (slot % 4) != 0:
                lb += 64 * 72
            if (slot % 2) == 1:
                lb += 4 * vcnt + 8
        domain_link_bytes[dom] = domain_link_bytes.get(dom, 0) + lb

    # Steady-state inter-group completion interval across interior groups g in [2, M - 2] (M >= 5)
    m_groups = len(groups)
    delta_t_ss: float | None = None
    interior_intervals: list[int] = []
    if m_groups >= 5:
        valid_wb = all(groups[g]["final_writeback_max"] > 0 for g in range(1, m_groups - 1))
        if valid_wb:
            for g in range(2, m_groups - 1):
                interior_intervals.append(
                    groups[g]["final_writeback_max"] - groups[g - 1]["final_writeback_max"]
                )
            delta_t_ss = sum(interior_intervals) / float(len(interior_intervals))

    return {
        "num_events": len(rows),
        "num_groups": m_groups,
        "groups": groups,
        "domain_link_bytes": domain_link_bytes,
        "max_domain_link_bytes": max(domain_link_bytes.values(), default=0),
        "delta_t_ss_cycles": delta_t_ss,
        "delta_t_ss_us": cycles_to_us(delta_t_ss) if delta_t_ss is not None else None,
        "interior_group_intervals_cycles": interior_intervals,
    }


def parse_timeline_csv(timeline_path: Path) -> dict[str, Any]:
    """Summarize 250-cycle timeline buckets from timeline.csv."""
    total_windows = 0
    both_dot_and_mma_windows = 0
    both_ep_and_mma_windows = 0
    total_bf16_mma = 0
    total_ep_dots = 0
    total_ep_dma_sectors = 0

    with timeline_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            total_windows += 1
            mma = int(r["sm_bf16_mma_count"])
            dots = int(r["endpoint_dot_count"])
            dma = int(r["endpoint_dma_sectors"])
            has_ep = bool(r["active_index_groups"].strip() or r["active_rank_groups"].strip() or dots > 0 or dma > 0)
            total_bf16_mma += mma
            total_ep_dots += dots
            total_ep_dma_sectors += dma
            if mma > 0 and dots > 0:
                both_dot_and_mma_windows += 1
            if mma > 0 and has_ep:
                both_ep_and_mma_windows += 1

    return {
        "total_active_windows": total_windows,
        "concurrent_dot_and_mma_windows": both_dot_and_mma_windows,
        "concurrent_endpoint_and_mma_windows": both_ep_and_mma_windows,
        "total_sm_bf16_mma_unit_cycles": total_bf16_mma,
        "total_endpoint_dots": total_ep_dots,
        "total_endpoint_dma_sectors": total_ep_dma_sectors,
    }


def compute_physical_lower_bounds(
    sim_stats: dict[str, Any],
    events_info: dict[str, Any] | None = None,
    stalls_info: dict[str, Any] | None = None,
    hw_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute pre-registered shared-resource lower bounds T_LB_DRAM, T_LB_L2, T_LB_ICNT (Section 3.2)."""
    dram_bytes = sim_stats["dram"]["total_bytes"]
    t_lb_dram_nom = int(math.ceil(dram_bytes / DRAM_NOM_BYTES_PER_CORE_CYCLE))
    t_lb_dram_sim = int(math.ceil(dram_bytes / DRAM_SIM_BYTES_PER_CORE_CYCLE))

    l2 = sim_stats["l2"]
    l2_terms = {
        "lookup": l2["lookup_sectors"] / 96.0,
        "data": l2["data_sectors"] / 192.0,
        "req": l2["req_sectors"] / 96.0,
        "resp": l2["resp_sectors"] / 96.0,
        "fill": l2["fill_sectors"] / 48.0,
    }
    bottleneck_l2_port = max(l2_terms, key=l2_terms.get)
    t_lb_l2 = int(math.ceil(max(l2_terms.values()) * CORE_TO_L2_RATIO))

    # Shared ICNT & Domain-Link Lower Bound (PREREGISTRATION.md Section 3.2):
    #   1) SM cluster reply egress: 1 sector/cycle/SM across 170 SMs
    sm_reply_sectors = sim_stats["icnt"]["pkts_mem_to_simt"]
    t_icnt_sm_reply = int(math.ceil(sm_reply_sectors / float(NUM_SMS)))

    #   2) Intra-domain 64 B/cycle link bound
    max_link_bytes = events_info["max_domain_link_bytes"] if events_info is not None else 0
    t_domain_link = int(math.ceil(max_link_bytes / DOMAIN_LINK_BYTES_PER_CYCLE))

    #   3) Per-domain DMA credit / injection bound:
    #      Each 4-SM domain can inject at most span (4) sectors/cycle into ICNT, and with max_credits C
    #      and minimum zero-load L2 round-trip latency (~260 core cycles for ROP/ICNT), we report the
    #      strict architectural SM-port bound ceil(domain_sectors / 4) (never over-estimating RTT).
    max_dom_dma_window = 0
    if stalls_info is not None and "domains" in stalls_info:
        num_sms = hw_cfg.get("num_sms", NUM_SMS) if hw_cfg else NUM_SMS
        for d in stalls_info["domains"]:
            base_sm = int(d["base_sm"])
            span = min(4, max(1, num_sms - base_sm))
            dom_sectors = (int(d["mem_read_sector_bytes"]) + int(d["mem_write_sector_bytes"])) // SECTOR_BYTES
            dom_inj_lb = int(math.ceil(dom_sectors / float(span)))
            max_dom_dma_window = max(max_dom_dma_window, dom_inj_lb)

    t_lb_icnt = max(t_icnt_sm_reply, t_domain_link, max_dom_dma_window)

    return {
        "T_LB_DRAM_nom": t_lb_dram_nom,
        "T_LB_DRAM_sim": t_lb_dram_sim,
        "T_LB_L2": t_lb_l2,
        "L2_bottleneck_port": bottleneck_l2_port,
        "L2_port_l2_cycles": l2_terms,
        "T_LB_ICNT": t_lb_icnt,
        "ICNT_components": {
            "sm_reply_170_cycles": t_icnt_sm_reply,
            "domain_link_64B_cycles": t_domain_link,
            "domain_dma_port_cycles": max_dom_dma_window,
        },
        "T_LB_physical_max": max(t_lb_dram_sim, t_lb_l2, t_lb_icnt),
    }


def _find_sim_log(run_dir: Path) -> Path:
    for cand in ("sim_stdout.log", "simulation.log", "stdout.log"):
        p = run_dir / cand
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find simulator stdout log in {run_dir}")


def _find_trace_dir(run_dir: Path) -> Path | None:
    for cand in (run_dir / "trace", run_dir):
        if (cand / "stalls.json").is_file() or (cand / "events.csv").is_file():
            return cand
    return None


def parse_run_dir(run_dir: Path) -> dict[str, Any]:
    """Parse all artifacts inside a single simulator run directory."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics.json in {run_dir}")
    metrics = json.loads(metrics_path.read_text())

    verify_path = run_dir / "verify.json"
    verify = json.loads(verify_path.read_text()) if verify_path.is_file() else None

    sim_stats = parse_sim_log(_find_sim_log(run_dir))

    trace_dir = _find_trace_dir(run_dir)
    hw_cfg = None
    stalls = None
    events = None
    timeline = None
    if trace_dir is not None:
        if (trace_dir / "hw_config.json").is_file():
            hw_cfg = json.loads((trace_dir / "hw_config.json").read_text())
        if (trace_dir / "stalls.json").is_file():
            stalls = json.loads((trace_dir / "stalls.json").read_text())
        if (trace_dir / "events.csv").is_file():
            events = parse_events_csv(trace_dir / "events.csv")
        if (trace_dir / "timeline.csv").is_file():
            timeline = parse_timeline_csv(trace_dir / "timeline.csv")

    phys_lb = compute_physical_lower_bounds(sim_stats, events, stalls, hw_cfg)

    passed_driver = bool(metrics.get("passed", False))
    passed_verify = bool(verify["passed"]) if verify is not None else passed_driver

    return {
        "run_dir": str(run_dir),
        "fixture": metrics["fixture"],
        "suite": metrics["suite"],
        "split": metrics["split"],
        "mode": metrics["mode"],
        "schedule": metrics["schedule"],
        "Q": int(metrics["Q"]),
        "N_c": int(metrics["N_c"]),
        "requested_group_size": int(metrics["requested_group_size"]),
        "effective_group_size": int(metrics["effective_group_size"]),
        "num_groups": int(metrics["num_groups"]),
        "rows_per_domain": int(metrics["rows_per_domain"]),
        "shards": int(metrics["shards"]),
        "splits": int(metrics["splits"]),
        "per_row_ready": int(metrics["per_row_ready"]),
        "local_first": int(metrics["local_first"]),
        "passed": passed_driver and passed_verify,
        "ids_exact_ok": bool(metrics["ids"]["exact_ok"]),
        "rel_l2": float(metrics["output"]["rel_l2"]),
        "max_row_rel_l2": float(metrics["output"]["max_row_rel_l2"]),
        "max_abs": float(metrics["output"]["max_abs"]),
        "gpu_tot_sim_cycle": sim_stats["gpu_tot_sim_cycle"],
        "gpu_tot_us": sim_stats["gpu_tot_us"],
        "active_cycles_excl_nominal_launch": sim_stats["active_cycles_excl_nominal_launch"],
        "sim": sim_stats,
        "physical_lower_bounds": phys_lb,
        "hw_config": hw_cfg,
        "stalls": stalls["aggregate"] if (stalls and "aggregate" in stalls) else stalls,
        "events": events,
        "timeline": timeline,
        "driver_serial_clocks": metrics.get("serial_group_clocks"),
    }


def _two_stage_recurrence(
    t_pre: int,
    p_durations: list[int],
    c_durations: list[int],
    t_post: int,
) -> dict[str, Any]:
    """Evaluate the exact zero-contention two-stage pipeline recurrence (Section 3.1)."""
    m = len(p_durations)
    if m == 0 or len(c_durations) != m:
        raise ValueError(f"Invalid group duration lengths: P={len(p_durations)}, C={len(c_durations)}")

    p_start = [0] * m
    p_end = [0] * m
    c_start = [0] * m
    c_end = [0] * m

    for g in range(m):
        p_start[g] = t_pre if g == 0 else p_end[g - 1]
        p_end[g] = p_start[g] + p_durations[g]
        c_start[g] = p_end[0] if g == 0 else max(p_end[g], c_end[g - 1])
        c_end[g] = c_start[g] + c_durations[g]

    t_ideal = c_end[m - 1] + t_post
    return {
        "T_ideal": t_ideal,
        "T_ideal_us": cycles_to_us(t_ideal),
        "p_start": p_start,
        "p_end": p_end,
        "c_start": c_start,
        "c_end": c_end,
    }


def compute_serial_decomposition_and_ideal(serial_run: dict[str, Any]) -> dict[str, Any]:
    """Decompose T_serial from events.csv and kernel boundaries, checking exact conservation.

    Breaks out:
      - T_pre = submit_min(0)
      - P_g   = id_publish_max(g) - submit_min(g)
      - C_g_raw = final_writeback_max(g) - id_publish_max(g)
        (Further decomposed in multilaunch-serial into p2c_launch_gap_g + C_g_active!)
      - inter_gap_g = submit_min(g + 1) - final_writeback_max(g) for g < M - 1 (0 for g == M - 1)
      - T_post = T_serial - final_writeback_max(M - 1)

    Verifies:
      T_pre + sum_g (P_g + C_g_raw + inter_gap_g) + T_post == T_serial.

    Evaluates:
      1. `primary` (exact Section 3.1 partition folding inter-group serial overhead into stage spans
         so T_pre + sum_g(P_g + C_g) + T_post == T_serial strictly, while preserving M=1 => T_ideal == T_serial).
      2. `event_span_excl_inter_gap` (using P_g and C_g_raw directly without inter_gap_g).
      3. `pure_active_excl_launches` (subtracting both p2c_launch_gap_g and inter_gap_g, plus initial
         5,500 launch cycle, isolating pure hardware Producer + active SM Consumer compute overlap).
    """
    t_serial = int(serial_run["gpu_tot_sim_cycle"])
    ev = serial_run.get("events")
    if ev is None or ev["num_groups"] == 0:
        raise ValueError(f"Serial run for {serial_run['fixture']} is missing events.csv group records")

    groups = ev["groups"]
    m = len(groups)
    sched = serial_run["schedule"]
    kernels = serial_run["sim"]["kernels"]

    t_pre = int(groups[0]["submit_min"])
    p_hw: list[int] = []
    c_raw: list[int] = []
    p2c_launch_gaps: list[int] = []
    c_active: list[int] = []
    inter_gaps: list[int] = []

    is_multilaunch = sched == "multilaunch-serial" and len(kernels) == 2 * m

    for g in range(m):
        sub_g = int(groups[g]["submit_min"])
        pub_g = int(groups[g]["id_publish_max"])
        wb_g = int(groups[g]["final_writeback_max"])
        if wb_g <= 0:
            # Fallback to consumer kernel end if final_writeback_cycle was zero (e.g. trace MMIO off)
            wb_g = int(kernels[2 * g + 1]["gpu_tot_sim_cycle"]) if is_multilaunch else t_serial

        pg = pub_g - sub_g
        cg_raw = wb_g - pub_g

        if is_multilaunch:
            prod_k_end = int(kernels[2 * g]["gpu_tot_sim_cycle"])
            cons_sm_start = prod_k_end + LAUNCH_LATENCY_CYCLES
            gap_p2c = max(0, min(cg_raw, cons_sm_start - pub_g))
            cg_act = max(0, wb_g - cons_sm_start)
        else:
            gap_p2c = 0
            cg_act = cg_raw

        igap = (int(groups[g + 1]["submit_min"]) - wb_g) if (g + 1 < m) else 0

        p_hw.append(pg)
        c_raw.append(cg_raw)
        p2c_launch_gaps.append(gap_p2c)
        c_active.append(cg_act)
        inter_gaps.append(igap)

    last_wb = int(groups[m - 1]["final_writeback_max"])
    if last_wb <= 0:
        last_wb = int(kernels[2 * m - 1]["gpu_tot_sim_cycle"]) if is_multilaunch else t_serial
    t_post = t_serial - last_wb

    reconstructed_serial = t_pre + sum(p_hw) + sum(c_raw) + sum(inter_gaps) + t_post
    if reconstructed_serial != t_serial:
        raise AssertionError(
            f"Cycle conservation failed for {serial_run['fixture']}: "
            f"reconstructed {reconstructed_serial} != T_serial {t_serial}"
        )

    # 1. Exact Section 3.1 full-partition recurrence:
    #    To satisfy T_pre + sum_g(P_g + C_g) + T_post == T_serial without losing inter_gap_g:
    #    In Serial, inter_gap_{g-1} = submit_min(g) - final_writeback_max(g-1) consists of
    #    Consumer (g-1)'s post-writeback CTA retirement drain + Producer g's launch/descriptor setup.
    #    Let's partition inter_gap_{g-1} cleanly at kernel retirement boundary k_end(2g-1) in multilaunch-serial
    #    (or assign descriptor setup to P_g in persistent-serial):
    p_part: list[int] = []
    c_part: list[int] = []
    for g in range(m):
        if is_multilaunch:
            # Producer g kernel wall span (excluding T_pre for g=0) + hardware service up to pub_g:
            # Wait: in multilaunch-serial, Producer g starts launching at k_end(2g-1) (for g>=1) and
            # publishes at pub_g; Consumer g starts after pub_g and retires at k_end(2g+1) (minus T_post for g=m-1).
            p_start_wall = t_pre if g == 0 else int(kernels[2 * g - 1]["gpu_tot_sim_cycle"])
            pub_g = int(groups[g]["id_publish_max"])
            c_end_wall = (t_serial - t_post) if (g == m - 1) else int(kernels[2 * g + 1]["gpu_tot_sim_cycle"])
            p_part.append(pub_g - p_start_wall)
            c_part.append(c_end_wall - pub_g)
        else:
            prev_igap = inter_gaps[g - 1] if g > 0 else 0
            p_part.append(prev_igap + p_hw[g])
            c_part.append(c_raw[g])

    assert t_pre + sum(p_part) + sum(c_part) + t_post == t_serial, "Partitioned P_g + C_g conservation mismatch"
    rec_partitioned = _two_stage_recurrence(t_pre, p_part, c_part, t_post)

    # 2. Event-timestamp recurrence using (T_pre, P_hw, C_raw, T_post) directly (inter_gap_g excluded):
    rec_event_raw = _two_stage_recurrence(t_pre, p_hw, c_raw, t_post)

    # 3. Pure launch-free work recurrence (P_hw vs C_active, with single-launch prologue/epilogue):
    t_pre_nolat = max(0, t_pre - LAUNCH_LATENCY_CYCLES)
    rec_pure_work = _two_stage_recurrence(t_pre_nolat, p_hw, c_active, t_post)

    ss_p_mean = (sum(p_hw[2 : m - 1]) / float(m - 3)) if m >= 5 else None
    ss_c_act_mean = (sum(c_active[2 : m - 1]) / float(m - 3)) if m >= 5 else None
    ss_c_part_mean = (sum(c_part[2 : m - 1]) / float(m - 3)) if m >= 5 else None

    return {
        "M_groups": m,
        "T_serial": t_serial,
        "conservation_ok": True,
        "T_pre": t_pre,
        "T_post": t_post,
        "sum_P_hw": sum(p_hw),
        "sum_C_raw": sum(c_raw),
        "sum_p2c_launch_gaps": sum(p2c_launch_gaps),
        "sum_C_active": sum(c_active),
        "sum_inter_group_gaps": sum(inter_gaps),
        "total_serial_launch_and_handoff_overhead": (
            (LAUNCH_LATENCY_CYCLES if t_pre >= LAUNCH_LATENCY_CYCLES else 0)
            + sum(p2c_launch_gaps)
            + sum(inter_gaps)
        ),
        "per_group": {
            "P_hw": p_hw,
            "C_raw": c_raw,
            "p2c_launch_gap": p2c_launch_gaps,
            "C_active": c_active,
            "inter_gap_after": inter_gaps,
            "P_partitioned": p_part,
            "C_partitioned": c_part,
        },
        # Primary pre-registered T_ideal satisfies T_pre + sum(P_g + C_g) + T_post == T_serial (Eq. 3.1)
        "T_ideal": rec_partitioned["T_ideal"],
        "T_ideal_us": rec_partitioned["T_ideal_us"],
        "T_ideal_event_excl_inter_gap": rec_event_raw["T_ideal"],
        "T_ideal_pure_work_excl_launches": rec_pure_work["T_ideal"] + LAUNCH_LATENCY_CYCLES,
        "steady_state_reference": {
            "mean_P_hw_ss": ss_p_mean,
            "mean_C_active_ss": ss_c_act_mean,
            "mean_C_partitioned_ss": ss_c_part_mean,
            "max_P_hw_C_active_ss": (
                max(ss_p_mean, ss_c_act_mean)
                if (ss_p_mean is not None and ss_c_act_mean is not None)
                else None
            ),
            "max_P_C_partitioned_ss": (
                max(ss_p_mean, ss_c_part_mean)
                if (ss_p_mean is not None and ss_c_part_mean is not None)
                else None
            ),
        },
    }


def compare_workload(
    native_run: dict[str, Any],
    serial_run: dict[str, Any],
    pipeline_run: dict[str, Any],
    oracle_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute pre-registered comparison metrics (S_main, S_sched, eta, T_LB, work-parity audit)."""
    fixture = pipeline_run["fixture"]
    if native_run["fixture"] != fixture or serial_run["fixture"] != fixture:
        raise ValueError(
            f"Fixture mismatch: native={native_run['fixture']}, "
            f"serial={serial_run['fixture']}, pipeline={pipeline_run['fixture']}"
        )

    for label, r in (("native", native_run), ("serial", serial_run), ("pipeline", pipeline_run)):
        if not r["passed"]:
            raise ValueError(f"Mandatory correctness gate FAILED on {fixture} ({label})")

    t_native = int(native_run["gpu_tot_sim_cycle"])
    t_serial = int(serial_run["gpu_tot_sim_cycle"])
    t_pipe = int(pipeline_run["gpu_tot_sim_cycle"])
    t_oracle = int(oracle_run["gpu_tot_sim_cycle"]) if oracle_run is not None else None

    serial_decomp = compute_serial_decomposition_and_ideal(serial_run)
    m_groups = serial_decomp["M_groups"]
    t_ideal = serial_decomp["T_ideal"]
    t_ideal_ev = serial_decomp["T_ideal_event_excl_inter_gap"]
    t_ideal_pure = serial_decomp["T_ideal_pure_work_excl_launches"]

    s_main = t_native / float(t_pipe)
    s_sched = t_serial / float(t_pipe)

    denom = t_serial - t_ideal
    if m_groups <= 1 or denom == 0:
        eta: float | None = None
        eta_pct_str = "N/A"
    else:
        eta = (t_serial - t_pipe) / float(denom)
        eta_pct_str = f"{eta * 100.0:.2f}%"

    denom_ev = t_serial - t_ideal_ev
    eta_ev = ((t_serial - t_pipe) / float(denom_ev)) if (m_groups > 1 and denom_ev != 0) else None

    pipe_phys_lb = pipeline_run["physical_lower_bounds"]
    t_lb = max(t_ideal, pipe_phys_lb["T_LB_physical_max"])

    # Mandatory work-parity audit between Serial and Pipeline
    ser_stalls = serial_run.get("stalls") or {}
    pipe_stalls = pipeline_run.get("stalls") or {}
    ser_ev = serial_run.get("events") or {}
    pipe_ev = pipeline_run.get("events") or {}
    ser_tl = serial_run.get("timeline") or {}
    pipe_tl = pipeline_run.get("timeline") or {}

    ser_cands = sum(g["total_candidates_scanned"] for g in ser_ev.get("groups", []))
    pipe_cands = sum(g["total_candidates_scanned"] for g in pipe_ev.get("groups", []))

    work_parity = {
        "group_size_matched": serial_run["effective_group_size"] == pipeline_run["effective_group_size"],
        "rows_per_domain_matched": serial_run["rows_per_domain"] == pipeline_run["rows_per_domain"],
        "shards_matched": serial_run["shards"] == pipeline_run["shards"],
        "splits_matched": serial_run["splits"] == pipeline_run["splits"],
        "dots_matched": ser_stalls.get("total_dots") == pipe_stalls.get("total_dots"),
        "candidates_matched": ser_cands == pipe_cands,
        "bf16_mma_unit_cycles_delta": (
            (pipe_tl.get("total_sm_bf16_mma_unit_cycles") - ser_tl.get("total_sm_bf16_mma_unit_cycles"))
            if (pipe_tl.get("total_sm_bf16_mma_unit_cycles") is not None and ser_tl.get("total_sm_bf16_mma_unit_cycles") is not None)
            else None
        ),
        "serial_dots": ser_stalls.get("total_dots"),
        "pipeline_dots": pipe_stalls.get("total_dots"),
        "serial_bf16_mma_unit_cycles": ser_tl.get("total_sm_bf16_mma_unit_cycles"),
        "pipeline_bf16_mma_unit_cycles": pipe_tl.get("total_sm_bf16_mma_unit_cycles"),
        "super_ideal_flag": (eta is not None and eta > 1.0),
    }

    # Consumer completion-wait and Producer inter-group idle diagnosis on Pipeline:
    pipe_groups = pipe_ev.get("groups", [])
    pipe_delta_t_ss = pipe_ev.get("delta_t_ss_cycles")
    prod_inter_idle_gaps: list[int] = []
    cons_inter_gaps: list[int] = []
    cons_wait_id_est: list[int] = []
    # Empirically measured single-launch + prologue time before Consumer reaches first completion poll (~10,400 cycles)
    cons_launch_plus_prologue_est = 10400
    for g_idx, pg in enumerate(pipe_groups):
        if g_idx == 0:
            w_est = max(0, int(pg["first_dep_gather_min"]) - cons_launch_plus_prologue_est) if pg["first_dep_gather_min"] > 0 else 0
            cons_wait_id_est.append(w_est)
        else:
            prev_pg = pipe_groups[g_idx - 1]
            p_idle = max(0, int(pg["admit_min"]) - int(prev_pg["id_publish_max"])) if (pg["admit_min"] > 0 and prev_pg["id_publish_max"] > 0) else 0
            prod_inter_idle_gaps.append(p_idle)
            c_gap = max(0, int(pg["first_dep_gather_min"]) - int(prev_pg["final_writeback_max"])) if (pg["first_dep_gather_min"] > 0 and prev_pg["final_writeback_max"] > 0) else 0
            cons_inter_gaps.append(c_gap)
            # In multilaunch-pipeline, c_gap splits into ~10,400 launch+prologue + remaining spin in cons_poll_completion
            is_multilaunch_pipe = "multilaunch" in pipeline_run["schedule"]
            base_c2c = cons_launch_plus_prologue_est if is_multilaunch_pipe else 0
            cons_wait_id_est.append(max(0, c_gap - base_c2c))

    pipeline_bubbles = {
        "producer_inter_group_idle_cycles": sum(prod_inter_idle_gaps),
        "producer_inter_group_idle_per_transition": prod_inter_idle_gaps,
        "consumer_inter_group_gap_cycles": sum(cons_inter_gaps),
        "consumer_inter_group_gap_per_transition": cons_inter_gaps,
        "consumer_wait_id_est_cycles": sum(cons_wait_id_est),
        "consumer_wait_id_est_per_group": cons_wait_id_est,
    }

    return {
        "fixture": fixture,
        "suite": pipeline_run["suite"],
        "split": pipeline_run["split"],
        "Q": pipeline_run["Q"],
        "N_c": pipeline_run["N_c"],
        "G": pipeline_run["effective_group_size"],
        "M_groups": m_groups,
        "R": pipeline_run["rows_per_domain"],
        "shards": pipeline_run["shards"],
        "splits": pipeline_run["splits"],
        "per_row_ready": pipeline_run["per_row_ready"],
        "local_first": pipeline_run["local_first"],
        "cycles": {
            "T_native": t_native,
            "T_oracle_consumer": t_oracle,
            "T_serial": t_serial,
            "T_pipeline": t_pipe,
            "T_ideal": t_ideal,
            "T_ideal_event_excl_inter_gap": t_ideal_ev,
            "T_ideal_pure_work": t_ideal_pure,
            "T_LB": t_lb,
            "T_LB_DRAM_sim": pipe_phys_lb["T_LB_DRAM_sim"],
            "T_LB_DRAM_nom": pipe_phys_lb["T_LB_DRAM_nom"],
            "T_LB_L2": pipe_phys_lb["T_LB_L2"],
            "T_LB_ICNT": pipe_phys_lb["T_LB_ICNT"],
            "T_native_active_excl_launch": native_run["active_cycles_excl_nominal_launch"],
            "T_serial_active_excl_launch": serial_run["active_cycles_excl_nominal_launch"],
            "T_pipeline_active_excl_launch": pipeline_run["active_cycles_excl_nominal_launch"],
        },
        "latency_us": {
            "T_native_us": cycles_to_us(t_native),
            "T_oracle_consumer_us": cycles_to_us(t_oracle) if t_oracle is not None else None,
            "T_serial_us": cycles_to_us(t_serial),
            "T_pipeline_us": cycles_to_us(t_pipe),
            "T_ideal_us": cycles_to_us(t_ideal),
            "T_LB_us": cycles_to_us(t_lb),
        },
        "ratios": {
            "S_main": s_main,
            "S_sched": s_sched,
            "eta": eta,
            "eta_str": eta_pct_str,
            "eta_vs_event_excl_inter_gap": eta_ev,
        },
        "steady_state": {
            "pipeline_delta_T_ss_cycles": pipe_delta_t_ss,
            "pipeline_delta_T_ss_us": cycles_to_us(pipe_delta_t_ss) if pipe_delta_t_ss is not None else None,
            "serial_ref": serial_decomp["steady_state_reference"],
        },
        "concurrency": {
            "serial_concurrent_dot_and_bf16_mma_cycles": ser_stalls.get("concurrent_dot_and_bf16_mma_cycles", 0),
            "pipeline_concurrent_dot_and_bf16_mma_cycles": pipe_stalls.get("concurrent_dot_and_bf16_mma_cycles", 0),
            "serial_concurrent_endpoint_and_bf16_mma_cycles": ser_stalls.get("concurrent_endpoint_and_bf16_mma_cycles", 0),
            "pipeline_concurrent_endpoint_and_bf16_mma_cycles": pipe_stalls.get("concurrent_endpoint_and_bf16_mma_cycles", 0),
            "pipeline_concurrent_windows_250c": pipe_tl.get("concurrent_dot_and_mma_windows", 0),
        },
        "stalls_pipeline": pipe_stalls,
        "stalls_serial": ser_stalls,
        "pipeline_bubbles": pipeline_bubbles,
        "serial_decomposition": serial_decomp,
        "pipeline_groups": pipe_groups,
        "work_parity_audit": work_parity,
        "verification": {
            "native_rel_l2": native_run["rel_l2"],
            "serial_rel_l2": serial_run["rel_l2"],
            "pipeline_rel_l2": pipeline_run["rel_l2"],
            "all_exact_ids": (
                native_run["ids_exact_ok"]
                and serial_run["ids_exact_ok"]
                and pipeline_run["ids_exact_ok"]
            ),
        },
    }


def _fmt_eta(eta: float | None) -> str:
    return "N/A" if eta is None else f"{eta * 100.0:.1f}%"


def _fmt_opt_int(val: float | int | None) -> str:
    return "N/A" if val is None else f"{int(round(val)):,}"


def render_markdown_summary(
    round_title: str,
    comparisons: list[dict[str, Any]],
    native_sweep: list[dict[str, Any]] | None = None,
) -> str:
    """Render pre-registered suite-separated Markdown tables and stall diagnostics."""
    lines: list[str] = [f"# {round_title}", ""]

    rc_rows = [c for c in comparisons if c["suite"] == "real_checkpoint"]
    lh_rows = [c for c in comparisons if c["suite"] == "seeded_long_history"]
    other_rows = [c for c in comparisons if c["suite"] not in ("real_checkpoint", "seeded_long_history")]

    def _emit_suite_table(title: str, suite_rows: list[dict[str, Any]]) -> None:
        if not suite_rows:
            return
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Workload | $Q$ | $N_c$ | $G$ ($M$) | $T_{\\text{native}}$ (cyc / $\\mu$s) | "
            "$T_{\\text{serial}}$ (cyc / $\\mu$s) | $T_{\\text{pipeline}}$ (cyc / $\\mu$s) | "
            "$T_{\\text{ideal}}$ | $T_{\\text{LB}}$ | $S_{\\text{main}}$ | $S_{\\text{sched}}$ | $\\eta$ | $\\Delta T_{\\text{ss}}$ |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for c in suite_rows:
            cy = c["cycles"]
            us = c["latency_us"]
            rt = c["ratios"]
            ss = c["steady_state"]["pipeline_delta_T_ss_cycles"]
            lines.append(
                f"| `{c['fixture']}` | {c['Q']} | {c['N_c']:,} | {c['G']} ({c['M_groups']}) | "
                f"{cy['T_native']:,} ({us['T_native_us']:.1f}) | "
                f"{cy['T_serial']:,} ({us['T_serial_us']:.1f}) | "
                f"{cy['T_pipeline']:,} ({us['T_pipeline_us']:.1f}) | "
                f"{cy['T_ideal']:,} | {cy['T_LB']:,} | "
                f"**{rt['S_main']:.3f}x** | **{rt['S_sched']:.3f}x** | **{_fmt_eta(rt['eta'])}** | {_fmt_opt_int(ss)} |"
            )
        lines.append("")

    _emit_suite_table("Suite A — Real Checkpoint + Real Text (`real_checkpoint`)", rc_rows)
    _emit_suite_table("Suite B — Seeded Long-History CSA Prefill (`seeded_long_history`)", lh_rows)
    _emit_suite_table("Additional Gate Workloads", other_rows)

    lines.append("## Concurrency & Hardware Stall Breakdown (`Pipeline` vs. `Serial`)")
    lines.append("")
    lines.append(
        "| Workload | `concurrent_dot_and_bf16_mma_cycles` (Ser -> Pipe) | "
        "`scanner_dot_busy` | `scanner_wait_key` | `credit_wait` | `slot_release_wait` | "
        "Serial Launch/Handoff Overhead | $T_{\\text{ideal,pure}}$ (1-launch) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in comparisons:
        cc = c["concurrency"]
        st = c["stalls_pipeline"] or {}
        sd = c["serial_decomposition"]
        lines.append(
            f"| `{c['fixture']}` | "
            f"{cc['serial_concurrent_dot_and_bf16_mma_cycles']:,} -> **{cc['pipeline_concurrent_dot_and_bf16_mma_cycles']:,}** | "
            f"{st.get('scanner_dot_busy', 0):,} | {st.get('scanner_wait_key', 0):,} | "
            f"{st.get('credit_wait', 0):,} | {st.get('slot_release_wait', 0):,} | "
            f"{sd['total_serial_launch_and_handoff_overhead']:,} | "
            f"{c['cycles']['T_ideal_pure_work']:,} |"
        )
    lines.append("")

    lines.append("## Shared-Resource Lower Bounds (`Pipeline` Traffic)")
    lines.append("")
    lines.append(
        "| Workload | $T_{\\text{pipeline}}$ | $T_{\\text{ideal}}$ | "
        "$T_{\\text{LB,DRAM,sim}}$ | $T_{\\text{LB,L2}}$ (port) | $T_{\\text{LB,ICNT}}$ | "
        "Composite $T_{\\text{LB}}$ | Exact IDs / `rel_l2` |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in comparisons:
        cy = c["cycles"]
        vf = c["verification"]
        lines.append(
            f"| `{c['fixture']}` | {cy['T_pipeline']:,} | {cy['T_ideal']:,} | "
            f"{cy['T_LB_DRAM_sim']:,} | {cy['T_LB_L2']:,} | {cy['T_LB_ICNT']:,} | "
            f"{cy['T_LB']:,} | {'100%' if vf['all_exact_ids'] else 'FAIL'} / {vf['pipeline_rel_l2']:.5f} |"
        )
    lines.append("")

    if native_sweep:
        lines.append("## Locked Native SM120 Software Baseline Sweep")
        lines.append("")
        lines.append("| Workload | Best Schedule | Splits | `local_first` | $T_{\\text{native}}$ (cycles) | $T_{\\text{oracle\\_cons}}$ (cycles) |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for ns in native_sweep:
            lines.append(
                f"| `{ns['fixture']}` | `{ns['best_mode']}` | {ns['best_splits']} | {ns['best_local_first']} | "
                f"**{ns['best_cycles']:,}** | {_fmt_opt_int(ns.get('oracle_consumer_cycles'))} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("run", help="Parse a single simulator run directory.")
    p_single.add_argument("run_dir", type=Path)
    p_single.add_argument("--json", type=Path, default=None)

    p_round = sub.add_parser(
        "round",
        help="Analyze a round directory containing per-workload native/serial/pipeline subdirectories.",
    )
    p_round.add_argument("round_dir", type=Path, help="Directory holding run subdirectories or manifest.")
    p_round.add_argument("--native-dir", type=Path, default=None, help="Optional separate directory of locked native runs.")
    p_round.add_argument("--title", type=str, default="CSA Closed-Loop Round Summary")
    p_round.add_argument("--json-out", type=Path, default=None)
    p_round.add_argument("--md-out", type=Path, default=None)

    args = parser.parse_args()

    if args.cmd == "run":
        res = parse_run_dir(args.run_dir)
        txt = json.dumps(res, indent=2) + "\n"
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(txt)
        print(txt, end="")
        return

    # Round analysis mode: auto-discover all subdirectories containing metrics.json
    search_roots = [args.round_dir]
    if args.native_dir is not None and args.native_dir != args.round_dir:
        search_roots.append(args.native_dir)

    parsed_runs: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    for root in search_roots:
        for mpath in sorted(root.rglob("metrics.json")):
            rdir = mpath.parent.resolve()
            if rdir in seen_dirs:
                continue
            seen_dirs.add(rdir)
            parsed_runs.append(parse_run_dir(rdir))

    # Group runs by fixture
    by_fixture: dict[str, list[dict[str, Any]]] = {}
    for r in parsed_runs:
        by_fixture.setdefault(r["fixture"], []).append(r)

    fixture_order = [
        "rc-q1-pos4095",
        "rc-q4-pos4092",
        "rc-q4-priv",
        "rc-q64-dev",
        "lh-32k-q64-dev",
        "lh-128k-q64-dev",
        "edge-ties-wraparound",
    ]
    ordered_fixtures = [f for f in fixture_order if f in by_fixture] + [
        f for f in sorted(by_fixture.keys()) if f not in fixture_order
    ]

    comparisons: list[dict[str, Any]] = []
    native_sweep_summary: list[dict[str, Any]] = []

    for fx in ordered_fixtures:
        runs = by_fixture[fx]
        native_cands = [r for r in runs if r["mode"] in ("native", "native-dualstream") and r["passed"]]
        oracle_cands = [r for r in runs if r["mode"] == "oracle-consumer" and r["passed"]]
        serial_cands = [r for r in runs if r["mode"] == "andante" and "serial" in r["schedule"] and r["passed"]]
        pipe_cands = [r for r in runs if r["mode"] == "andante" and "pipeline" in r["schedule"] and r["passed"]]

        best_oracle = min(oracle_cands, key=lambda x: x["gpu_tot_sim_cycle"]) if oracle_cands else None
        if native_cands:
            best_native = min(
                native_cands,
                key=lambda x: (x["gpu_tot_sim_cycle"], 0 if x["mode"] == "native" else 1),
            )
            native_sweep_summary.append(
                {
                    "fixture": fx,
                    "best_mode": best_native["mode"],
                    "best_group_size": best_native["effective_group_size"],
                    "best_splits": best_native["splits"],
                    "best_local_first": best_native["local_first"],
                    "best_cycles": best_native["gpu_tot_sim_cycle"],
                    "best_us": best_native["gpu_tot_us"],
                    "oracle_consumer_cycles": best_oracle["gpu_tot_sim_cycle"] if best_oracle else None,
                    "candidates_tested": [
                        {
                            "run_dir": nc["run_dir"],
                            "mode": nc["mode"],
                            "G": nc["effective_group_size"],
                            "splits": nc["splits"],
                            "local_first": nc["local_first"],
                            "cycles": nc["gpu_tot_sim_cycle"],
                        }
                        for nc in sorted(native_cands, key=lambda x: x["gpu_tot_sim_cycle"])
                    ],
                }
            )
        else:
            best_native = None

        # Prefer runs inside round_dir for serial/pipeline when native_dir is separate
        round_root_res = args.round_dir.resolve()
        ser_in_round = [r for r in serial_cands if Path(r["run_dir"]).is_relative_to(round_root_res)]
        pipe_in_round = [r for r in pipe_cands if Path(r["run_dir"]).is_relative_to(round_root_res)]
        chosen_serial = ser_in_round[0] if ser_in_round else (serial_cands[0] if serial_cands else None)
        chosen_pipe = pipe_in_round[0] if pipe_in_round else (pipe_cands[0] if pipe_cands else None)

        if best_native and chosen_serial and chosen_pipe:
            comparisons.append(compare_workload(best_native, chosen_serial, chosen_pipe, best_oracle))

    out_payload = {
        "title": args.title,
        "round_dir": str(args.round_dir),
        "comparisons": comparisons,
        "native_sweep": native_sweep_summary,
        "all_runs_count": len(parsed_runs),
    }

    md_text = render_markdown_summary(args.title, comparisons, native_sweep_summary) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out_payload, indent=2) + "\n")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text)

    print(md_text, end="")


if __name__ == "__main__":
    main()
