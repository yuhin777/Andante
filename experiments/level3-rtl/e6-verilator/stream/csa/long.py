"""Extend the CSA request image while keeping its public offsets and ABI explicit."""
from pathlib import Path
import sys


def regions(history, requests=1):
    if history % 256 or not 131072 <= history <= 1048576:
        raise ValueError("long CSA needs 128..1024 Ki tokens, in multiples of 256")

    def align(value, step=65536):
        return (value + step - 1) // step * step

    # Each 16-key group uses 1,088 bytes. Native computes a dense score for
    # each (possibly masked) key. Its selector sees the causal prefix only.
    keys = history // 4
    shift = (4 * keys - 1).bit_length()
    scores = align(0x10000 + (keys // 16) * 1088)
    ids = scores + (4 << shift)
    local_map = ids + 4 * 512 * 4
    global_map = align(local_map + 4 * (history // 64))
    # The request-specific XOR permutation requires a power-of-two pool.
    pages = 1 << (keys // 64 - 1).bit_length()
    sink = global_map + 4 * pages
    local_kv = align(sink + 64 * 4)
    global_kv = align(local_kv + 8 * 37376)
    query = align(global_kv + pages * 37376)
    output = query + 4 * 65536
    lse = output + 4 * 65536
    arena = align(lse + 4 * 256, 1 << 20)
    if not 1 <= requests <= 26 or requests * arena > 1 << 32:
        raise ValueError("need 1..26 independent CSA requests within the 4 GiB DDR aperture")
    return dict(REQUEST_BYTES=arena, SCORES=scores, SCORE_LOG2=shift, INDEX_IDS=ids,
                LOCAL_MAP=local_map, GLOBAL_MAP=global_map, SINK=sink, LOCAL_KV=local_kv,
                GLOBAL_KV=global_kv, GLOBAL_PAGES=pages, QUERY=query, OUTPUT=output, LSE=lse)


if __name__ == "__main__":
    header, length, count = sys.argv[1:]
    layout = regions(int(length), int(count))
    source = Path(header).read_text()
    prefix, profiles = source.split("#if HISTORY == 24576\n")
    _, suffix = profiles.split("#error Unsupported CSA history\n#endif\n")
    print(prefix, end="")
    for name, value in layout.items():
        print("#define", name, value if name in ("GLOBAL_PAGES", "SCORE_LOG2") else hex(value))
    print(suffix, end="")
