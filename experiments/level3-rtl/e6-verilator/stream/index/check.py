"""Check a prepared fixture's descriptors and ranked lists separately from RTL."""
from math import isfinite
from pathlib import Path
import re
import struct
import sys


def verify(root):
    h = dict(re.findall(r"^#define (\w+) (\S+)$", (root/"layout.h").read_text(), re.M))
    profile = h["PROFILE"].strip('"')
    length, requests, stride = (int(h[key], 0) for key in ("HISTORY", "REQUEST_COUNT", "REQUEST_BYTES"))
    if not 131 <= length <= 1048576 or not 1 <= requests <= 26:
        raise ValueError("invalid four-row history or request count")
    pooled = profile in ("csa", "glm")
    budget = 512 if pooled else 2048
    heads = 32 if profile in ("glm", "kimi", "mistral") else 64
    image = (root/"input.bin").read_bytes()
    ids = int(h["INDEX_IDS"], 0)
    if len(image) != requests*stride or not (2**24 <= len(image) <= 2**32) or len(image) % 64:
        raise ValueError("input length")
    for request in range(requests):
        start = request * stride
        origin = 2**32 + start
        for row in range(4):
            visible = length - 3 + row
            live = visible//4 if pooled else visible - (128 if profile == "ernie" else 0)
            maximum = length//4 if pooled else length - (128 if profile == "ernie" else 0)
            count = 64*((maximum + 63)//64)
            score = struct.unpack(f"<{count}f", (root/f"scores{request}-{row}.bin").read_bytes())
            if not all(map(isfinite, score)) or (int(h["TIES"]) and any(score)):
                raise ValueError("invalid score")
            keep = sorted(range(live), key=lambda i: (score[i], i), reverse=True)[:budget]
            expected = sorted(keep) + [-1] * (budget-len(keep))
            actual = struct.unpack(f"<{budget}i", (root/f"ids{request}-{row}.bin").read_bytes())
            if tuple(expected) != actual:
                raise ValueError(f"wrong winners at request {request} row {row}")
            descriptor = start + 128*(row//2)
            actual = struct.unpack_from("<3Q4I", image, descriptor)
            flags = 8 + 2*(heads == 64) + (budget == 2048)
            if (actual[:5] != (origin+4096+144*heads*(row//2), origin+65536,
                               origin+ids+8*budget*(row//2), count//16, flags)
                    or actual[5+row%2] != live or any(image[descriptor+40:descriptor+128])):
                raise ValueError("descriptor or reserved bytes")
        if image[start+ids:start+ids+16*budget] != b"\xa5"*(16*budget):
            raise ValueError("unpoisoned list")
    print(f"PASS {profile} L={length} requests={requests} k={budget} ties={h['TIES']}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        raise SystemExit("Usage: check.py INPUT_DIRECTORY ...")
    for directory in sys.argv[1:]:
        verify(Path(directory))
