"""Compatibility entry for the former E14 command. Use e8-fpga/run.py for E8."""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "e8-fpga/run.py"), run_name="__main__")
