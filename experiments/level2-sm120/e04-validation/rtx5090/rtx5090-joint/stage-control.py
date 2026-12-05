"""Stage a single model intervention at the clocks specified by the measurement."""
import argparse
from pathlib import Path
import re
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("preset", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--clocks", required=True, help="core:interconnect:L2:DRAM in MHz")
parser.add_argument("--control", required=True, choices=["starting-model", "launch-admission", "dram-delay", "tma-credits", "transaction-segments"])
args = parser.parse_args()
if not re.fullmatch(r"[1-9]\d*(?::[1-9]\d*){3}", args.clocks):
    parser.error("Expected four positive integer MHz values")
config = (args.preset / "gpgpusim.config").read_text()
settings = {"-gpgpu_clock_domains": args.clocks}
if args.control == "launch-admission":
    settings["-gpgpu_kernel_launch_latency"] = "5500"
if args.control == "dram-delay":
    settings["-dram_latency"] = "254"
if args.control == "tma-credits":
    settings["-gpgpu_tma_max_inflight"] = "384"
for key, value in settings.items():
    config, count = re.subn(rf"^({re.escape(key)}\s+)\S+", rf"\g<1>{value}", config, flags=re.M)
    if count != 1:
        parser.error(f"Expected exactly one setting for {key}")
if args.control == "transaction-segments":
    for key, value in (("-gpgpu_tma_tx_quota", 48), ("-gpgpu_tma_quota_segment_bytes", 8192)):
        if re.search(rf"^{key}\s", config, re.M):
            parser.error(f"Unexpected explicit {key} in the starting preset")
        config += f"\n{key} {value}\n"
args.output.mkdir()
(args.output / "gpgpusim.config").write_text(config)
for filename in ("config_ampere_islip.icnt", "sass_primary_hints.rules"):
    shutil.copyfile(args.preset / filename, args.output / filename)
