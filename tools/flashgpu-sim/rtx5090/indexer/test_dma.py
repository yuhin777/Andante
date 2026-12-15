"""Compare the C++ test port with every v4 no-stop frame boundary."""

from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from sm120.model.frontend.dma import cim_frame_ends
from sm120.model.frontend.prefill import CIM_PROFILES


def main(binary):
    for name in ("csa", "kimi"):
        profile = CIM_PROFILES[name]
        frame = profile.frame_cycles
        for latency in (1, 3 * frame - 34, 3 * frame - 33, 4 * frame):
            trace = subprocess.check_output([binary, str(frame), str(latency)])
            actual = tuple(map(int, trace.split()))
            expected = cim_frame_ends(profile, 17, latency, 136)
            if actual != expected:
                raise ValueError(f"{name} L={latency} {actual=} {expected=}")
            print(f"PASS H{profile.heads} L={latency} groups=17")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
