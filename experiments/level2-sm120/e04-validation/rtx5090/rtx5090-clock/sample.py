"""Select the modal clock pair during the central four seconds of the probe."""
import csv
import subprocess
import time
from collections import Counter

command = [
    "nvidia-smi", "-i", "0",
    "--query-gpu=uuid,pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw",
    "--format=csv,noheader,nounits",
]
with open("probe.log", "w") as log, open("samples.csv", "w") as observations:
    probe = subprocess.Popen(["./clock-probe"], stdout=log)
    writer = csv.writer(observations)
    writer.writerow(["monotonic_s", "uuid", "pstate", "sm_mhz", "memory_mhz", "util_pct", "power_w"])
    while probe.poll() is None:
        begin = time.monotonic()
        row = subprocess.check_output(command, text=True).strip().split(", ")
        end = time.monotonic()
        writer.writerow([f"{(begin + end) / 2:.9f}", *row])
        time.sleep(0.05)
    if probe.returncode:
        raise SystemExit(probe.returncode)
with open("probe.log") as log:
    start = float(log.read().split()[1])
with open("samples.csv") as observations:
    counts = Counter(
        (int(row["sm_mhz"]), int(row["memory_mhz"]))
        for row in csv.DictReader(observations)
        if 2 <= float(row["monotonic_s"]) - start < 6
    )
selected = min(counts, key=lambda pair: (-counts[pair], pair))
print("central-window clock counts", sorted(counts.items()))
print("selected SM and memory MHz", *selected)
