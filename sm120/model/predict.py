"""Build the C++17 prefill scheduler on demand."""

from pathlib import Path
import subprocess


def ensure_engine_binary() -> Path:
    runtime = Path(__file__).resolve().parent / "runtime"
    target = "build/sm120-engine"
    subprocess.run(["make", "-C", str(runtime), target], stdout=subprocess.DEVNULL, check=True)
    return runtime / target
