"""Keep the standalone E5 checker independent of the workload package imports."""

from pathlib import Path
import runpy

engine = Path(__file__).resolve().parents[5] / "model/hybrid/workloads/csa/replay/check.py"
checks = runpy.run_path(str(engine))
verify = checks["verify"]
verify_pair = checks["verify_pair"]

if __name__ == "__main__":
    checks["main"]()
