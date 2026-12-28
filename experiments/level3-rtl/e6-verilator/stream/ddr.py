"""Retain every changed DDR page and reconstruct both complete final images."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

PAGE = 4096
MODES = ("native", "mixed")
HEADER = struct.Struct("<IB")
END = 0xffffffff


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        while chunk := stream.read(1 << 20):
            h.update(chunk)
        return h.hexdigest()


def require(value):
    if not value:
        raise ValueError("DDR archive validation failed")


def capture(case, out):
    base = case / "input/input.bin"
    paths = [case / mode / "output.bin" for mode in MODES]
    metadata = dict(size=base.stat().st_size, input=digest(base), pages=0,
                    request_sha256=[], outputs=[digest(path) for path in paths])
    n = int((case / "evidence/commands.log").read_text().splitlines()[0].split()[4])
    size = metadata["size"]
    require(size % (n*PAGE) == 0 and all(p.stat().st_size == size for p in paths))
    with base.open("rb") as src, paths[0].open("rb") as a, paths[1].open("rb") as b:
        for q in range(n):
            h = sha256()
            for i in range(q*(size//n), (q+1)*(size//n), PAGE):
                x, y, z = src.read(PAGE), a.read(PAGE), b.read(PAGE)
                h.update(x)
                if x == y == z:
                    continue
                # 1 and 2 designate Native and Quad. Use 4 for a shared changed page.
                flags = 4 if y == z else int(x != y)+2*int(x != z)
                out.write(HEADER.pack(i, flags))
                if flags & 5:
                    out.write(y)
                if flags & 2:
                    out.write(z)
                metadata["pages"] += 1
            metadata["request_sha256"].append(h.hexdigest())
    out.write(HEADER.pack(END,0))
    out.write(json.dumps(metadata,sort_keys=True).encode())


def inspect(source, base=None, dest=None):
    pages = {}
    while True:
        i, flags = HEADER.unpack(source.read(HEADER.size))
        if i == END:
            break
        require(i not in pages and i % PAGE == 0 and flags in (1,2,3,4))
        a = source.read(PAGE) if flags & 5 else None
        b = a if flags == 4 else source.read(PAGE) if flags & 2 else None
        require(all(x is None or len(x) == PAGE for x in [a,b]))
        pages[i] = (a,b)
    meta = json.load(source)
    require(meta["pages"] == len(pages) and max(pages) < meta["size"])
    if base:
        require(digest(base) == meta["input"] and base.stat().st_size == meta["size"])
        for arm,mode in enumerate(MODES):
            h = sha256()
            path = dest/(mode+".bin") if dest else None
            f = path.open("xb") if dest else None
            try:
                with base.open("rb") as src:
                    for i in range(0,meta["size"],PAGE):
                        initial = src.read(PAGE)
                        final = pages.get(i, (None,None))[arm] or initial
                        h.update(final)
                        if f:
                            f.write(final)
            finally:
                if f:
                    f.close()
            require(h.hexdigest() == meta["outputs"][arm])
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["capture","inspect"])
    p.add_argument("file")
    p.add_argument("--case",type=Path)
    p.add_argument("--input",type=Path)
    p.add_argument("--dest",type=Path)
    args = p.parse_args()
    if args.action == "capture":
        with gzip.GzipFile(filename="",mode="wb",compresslevel=4,mtime=0,
                           fileobj=sys.stdout.buffer if args.file == "-" else open(args.file,"xb")) as out:
            capture(args.case,out)
    else:
        with gzip.open(args.file,"rb") as src:
            print(json.dumps(inspect(src,args.input,args.dest),indent=2))
