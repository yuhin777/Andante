"""Build replay inputs from the production bank model, pinned libraries and a trace manifest."""

import argparse
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[4] / "openbpu4/asic")]
import evaluate
import memory
import technology


def make(metadata, model, out):
    memory.validate(model, allow_legacy=True)
    widths = {}
    seen = {"clk"}
    rows = []
    for kind in ("inputs", "outputs"):
        widths[kind] = 0
        for name, width in metadata[kind]:
            if name in seen or not re.fullmatch(r"[A-Za-z_]\w*", name, flags=re.ASCII):
                raise ValueError(f"Invalid or repeated port {name}")
            if type(width) is not int or width <= 0:
                raise ValueError(f"Invalid port width for {name}")
            widths[kind] += width
            seen.add(name)
            rows.append(f"{kind[0]} {name} {width}\n")
    if tuple(widths.values()) not in {(975, 4214), (1626, 691)}:
        raise ValueError(f"Unsupported port geometry {widths}")
    with TemporaryDirectory() as tmp:
        technology.libraries(technology.NLDM, Path(tmp))
        lib, _ = evaluate.cells(Path(tmp))
    out.mkdir()
    (out / "pins.txt").write_text("".join(rows))
    with (out / "cells.txt").open("w") as f:
        for typ, (inputs, y, lut) in sorted(lib.items()):
            print(typ, y, "DFF" if lut is None else lut, len(inputs), *inputs, file=f)
    with (out / "caps.txt").open("w") as f:
        for typ, (inputs, _, _) in sorted(lib.items()):
            print(typ, *(f"{pin} {cap}" for pin, cap in inputs.items()), file=f)
    with (out / "banks.txt").open("w") as f:
        for name, spec in model["specs"].items():
            print(name, spec["words"], spec["width"], file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("banks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make(
        json.loads(args.trace.read_bytes()),
        json.loads(args.banks.read_bytes()),
        args.output,
    )
