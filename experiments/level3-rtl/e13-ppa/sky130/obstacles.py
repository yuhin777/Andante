#!/usr/bin/env python3
"""Conservative routing obstructions for OpenRAM, retaining all pins.

Group small shapes away from pins into bounding boxes. Every input
obstruction is retained or enclosed by an emitted rectangle on the same layer. The
original physical views are still required for final DRC and LVS.
"""
import argparse
from pathlib import Path
import re


def compress(source, dest):
    header, body = source.read_text().split("   OBS\n")
    shapes, trailer = body.split("   END\n", 1)
    pitch = 20.0
    protected = set()
    layer = ""
    for line in header.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "LAYER":
            layer = fields[1]
        elif fields[0] == "RECT":
            x1, y1, x2, y2 = map(float, fields[1:5])
            # Keep all pin geometries and nearby obstacles exact.
            for x in range(int((min(x1, x2)-3)//pitch), int((max(x1, x2)+3)//pitch)+1):
                for y in range(int((min(y1, y2)-3)//pitch), int((max(y1, y2)+3)//pitch)+1):
                    protected.add((layer, x, y))
    before, after = 0, 0
    with dest.open("w") as f:
        f.write(header + "   OBS\n")
        for chunk in re.split(r"\s*LAYER\s+", shapes):
            if not chunk.strip():
                continue
            name, content = chunk.split(";", 1)
            layer = name.strip()
            print(f"   LAYER {layer} ;", file=f)
            boxes = {}
            for line in content.splitlines():
                fields = line.split()
                if not fields:
                    continue
                if (fields[0] not in {"POLYGON", "RECT"} or len(fields) < 6
                        or len(fields) % 2 or fields[-1] != ";"):
                    raise ValueError(line)
                before += 1
                if layer in ("met1", "met2"):
                    if fields[0] == "POLYGON":
                        coords = list(map(float, fields[1:-1]))
                        xs, ys = coords[::2], coords[1::2]
                        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                    elif len(fields) == 6:
                        x1, y1, x2, y2 = map(float, fields[1:5])
                    else:
                        raise ValueError(line)
                    x, y = int(x1//pitch), int(y1//pitch)
                    xx, yy = int(x2//pitch), int(y2//pitch)
                    # Only combine rectangles with the same tile extent.
                    if abs(xx-x) <= 2 and abs(yy-y) <= 2 and not any(
                            (layer, i, j) in protected
                            for i in range(min(x, xx), max(x, xx)+1)
                            for j in range(min(y, yy), max(y, yy)+1)):
                        key = (min(x, xx), min(y, yy), max(x, xx), max(y, yy))
                        old = boxes.get(key, (x1, y1, x1, y1))
                        boxes[key] = (min(x1, x2, old[0]), min(y1, y2, old[1]),
                                       max(x1, x2, old[2]), max(y1, y2, old[3]))
                        continue
                f.write(line + "\n")
                after += 1
            for rect in boxes.values():
                print("      RECT", *rect, ";", file=f)
                after += 1
        f.write("   END\n" + trailer)
    print(source.name, "original", before, "conservative", after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("lefs", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for lef in args.lefs:
        compress(lef, args.out / lef.name)
