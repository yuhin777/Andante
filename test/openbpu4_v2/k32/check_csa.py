"""Rebuild sampled ordinary-PV rows from the immutable 88 Ki E12 fixture."""
import argparse
from bisect import bisect_left
from pathlib import Path
import struct

from vectors import dot


# Nonnegative finite encodings in monotone order allow a direct nearest-
# neighbor search. This avoids using the host fixture's packing algorithm.
FP8 = [((8 if x >> 3 else 0) + x % 8) * 2.0**(max(1, x >> 3)-10) for x in range(127)]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def pack(x):
    if not 0 <= x < float("inf"):
        raise ValueError("invalid weight")
    hi = bisect_left(FP8, x)
    if hi in (0, 127):
        return min(hi, 126)
    mid = (FP8[hi-1]+FP8[hi])/2
    return hi if x > mid or (x == mid and hi % 2 == 0) else hi-1


def tokens(arena, selected, row, tile):
    for i in range(tile*64, (tile+1)*64):
        local = i < 128
        token = 90112-4-127+row+i if local else selected[row*512+i-128]
        table, pool = (0x290000, 0x300000) if local else (0x292000, 0x380000)
        slot, = struct.unpack_from("<I", arena, table+4*(token//64))
        page = pool+37376*slot
        yield page+576*(token%64), page+36864+8*(token%64)


def samples(req, row, batch, tile, arena, selected, masses, main):
    ordinal = ((req*2+row//2)*4 + batch//2)*10+tile
    m = 1024*ordinal + (batch%2)*512
    # A tile visits two complete QK streams before the two ordinary/rotary pairs.
    start = 51200*ordinal + 32768 + (batch%2)*9216
    addresses = list(tokens(arena, selected, row, tile))
    for group in range(7):
        encoded = []
        for lane in range(8):
            weighted = [f32(masses[m + (i//16)*128 + 16*lane + i%16] *
                            2.0**(arena[footer+group]-127))
                        for i, (_, footer) in enumerate(addresses)]
            sigma = f32(max(max(weighted), f32(1e-10))/448)
            inverse = f32(1/sigma)
            encoded.append(bytes(pack(f32(w*inverse)) for w in weighted))
        for lane in range(0, 8, 2):
            j = (ordinal*13 + batch*7 + group*5 + lane//2) % 64
            c = [0, 0]
            for half in range(2):
                keys = addresses[32*half:32*(half+1)]
                b = int.from_bytes(bytes(arena[p+group*64+j] for p,_ in keys), "little")
                a = [int.from_bytes(x[32*half:32*(half+1)], "little") for x in encoded[lane:lane+2]]
                result = [dot(x, b, acc) for x, acc in zip(a, c)]
                offset = start + ((2*group+half)*64+j)*8 + lane
                if result != list(main[offset:offset+2]):
                    raise ValueError(f"feedback mismatch at {(req,row,batch,tile,group,lane,j,half)}")
                yield (f"{a[1]:064x}{a[0]:064x} {b:064x} {c[1]:08x}{c[0]:08x} "
                       f"{result[1]:08x}{result[0]:08x}")
                c = result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = 0
    with args.output.open("x") as out:
        for req in range(2):
            arena = (args.inputs/f"input{req}.bin").read_bytes()
            selected = memoryview((args.inputs/f"expected_ids{req}.bin").read_bytes()).cast("I")
            for core in (0, 1):
                masses = memoryview((args.inputs/f"masses_expected{core}.bin").read_bytes()).cast("f")
                main_words = memoryview((args.inputs/f"main_expected{core}.bin").read_bytes()).cast("I")
                for row in (core, core+2):
                    for batch in range(8):
                        for tile in range(10):
                            for pair in samples(req, row, batch, tile, arena, selected,
                                                masses, main_words):
                                print(pair, file=out)
                                count += 1
    if count != 35840:
        raise ValueError("incomplete feedback sample")
    print(f"PASS sampled E12 ordinary PV, {count} pairs, both requests and all 64 heads")


if __name__ == "__main__":
    main()
