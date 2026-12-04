"""Export measured Nsight Compute metrics for each E2 stress role allocation."""
import csv
import json
import sys
from pathlib import Path

METRICS = {
    "issue_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "eligible_warps": "smsp__warps_eligible.avg.per_cycle_active",
    "active_warps": "smsp__warps_active.avg.per_cycle_active",
    "not_selected_pct": "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
    "long_scoreboard_pct": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "inst_executed": "smsp__inst_executed.sum",
    "tensor_active_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "shared_ld_wavefronts": "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "shared_ld_bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1_global_ld_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1_global_ld_miss_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum",
    "l2_tex_rd_sectors": "lts__t_sectors_srcunit_tex_op_read.sum",
    "l2_tex_rd_miss_sectors": "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
    "dram_rd_bytes": "dram__bytes_op_read.sum",
}


def extract(folder):
    manifest = json.loads((folder / "launches.json").read_text())
    with (folder / "ncu-raw.csv").open() as data:
        reader = csv.DictReader(line for line in data if line.startswith('"'))
        rows = [row for row in reader if row["ID"].isdigit()]
    with (folder / "metrics.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["id", "workload", "mma_warps", "mask", *METRICS],
                                lineterminator="\n")
        writer.writeheader()
        for launch, row in zip(manifest["launches"], rows, strict=True):
            assert int(row["ID"]) == launch["id"] and "paired(" in row["Kernel Name"]
            fields = {label: row[key].replace(",", "") for label, key in METRICS.items()}
            for value in fields.values():
                float(value)
            writer.writerow({k: launch[k] for k in ("id", "workload", "mma_warps", "mask")} | fields)
    assert len(rows) == 12


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(",".join(METRICS.values()))
    else:
        extract(Path(sys.argv[1]))
