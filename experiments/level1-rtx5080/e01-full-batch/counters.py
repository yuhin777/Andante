"""Extract the requested raw metrics from an Nsight Compute CSV export."""

import argparse
import csv
from pathlib import Path


COLUMNS = {
    "cycles": "sm__cycles_elapsed.avg",
    "sm_peak_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_read_bytes": "dram__bytes_op_read.sum",
    "dram_write_bytes": "dram__bytes_op_write.sum",
    "dram_peak_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_read_sectors": "lts__t_sectors_op_read.sum",
    "l2_write_sectors": "lts__t_sectors_op_write.sum",
    "l2_peak_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_sector_hit_pct": "lts__t_sector_hit_rate.pct",
    "tensor_active_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "instructions": "smsp__inst_executed.sum",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--long-index-only", action="store_true", help="Expect long-context index dispatch only")
    args = parser.parse_args()
    extracted_rows = []
    with args.raw.open() as source:
        rows = csv.DictReader(line for line in source if line.startswith('"'))
        for row in rows:
            if not row["ID"].isdigit():
                continue
            extracted = {name: row[key].replace(",", "") for name, key in COLUMNS.items()}
            for value in extracted.values():
                float(value)
            extracted_rows.append(dict(id=row["ID"], kernel=row["Kernel Name"], **extracted))
    names = [row["kernel"] for row in extracted_rows]
    if args.long_index_only:
        required = ("rows_kernel", "score_kernel", "tau_kernel", "finalize_kernel")
        if not all(any(part in name for name in names) for part in required):
            raise ValueError("Missing a long-context scoring or selection stage")
        if any("sparse_mla" in name for name in names):
            raise ValueError("Attention was captured inside the index-only interval")
    elif (len(names) != 33 or sum("score_kernel" in k for k in names) != 2
            or sum("sparse_mla_prefill_mg_dual" in k for k in names) != 1):
        raise ValueError(f"Incomplete B1/128K capture: {len(names)} kernels")
    with args.output.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, lineterminator="\n", fieldnames=["id", "kernel", *COLUMNS])
        writer.writeheader()
        writer.writerows(extracted_rows)


if __name__ == "__main__":
    main()
