"""Compatibility entry for the former E13 command. Use e7-asic/run.py for E7."""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "e7-asic/run.py"), run_name="__main__")
