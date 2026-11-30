"""Run inside a fresh copy of the verified v1.0 artifact's scripts directory."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

notebook = json.loads(Path("virgo-ae.ipynb").read_text())
for name, rows in [("cycles.csv", 12), ("cycles.flash.csv", 2)]:
    # Keep the cycle values traceable to the archived display of read_csv.
    cell, = (cell for cell in notebook["cells"]
             if f'pd.read_csv("{name}"' in "".join(cell["source"]))
    lines = "".join(cell["outputs"][0]["data"]["text/plain"]).splitlines()
    cycles = [line.split() for line in lines[1:]]
    if len(cycles) != rows or any(int(value) <= 0 for _, value in cycles):
        raise ValueError(f"Unexpected archived cycle table for {name}")
    if name == "cycles.csv":
        for label, value in cycles:
            if label.startswith("virgo"):
                size = int(label.removeprefix("virgo"))
                utilization = 100 * size**3 / (256 * int(value))
                print(f"Table 3: Virgo {size}³, {value} archived cycles, {utilization:.4f}%")
    with Path(name).open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["", "cycles"])
        writer.writerows(cycles)

subprocess.run([sys.executable, "run_plots.py"], check=True,
               env={**os.environ, "MPLBACKEND": "Agg"})
