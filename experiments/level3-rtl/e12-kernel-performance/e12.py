"""Compatibility entry for the former E12 command. Use e6-verilator/run.py for E6."""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "e6-verilator/run.py"), run_name="__main__")
