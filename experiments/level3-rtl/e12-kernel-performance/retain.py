"""Archive checked CSA evidence without transferring duplicate DDR or dot dumps."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_gz(path, data):
    with gzip.GzipFile(str(path)+".gz", "wb", compresslevel=1, mtime=0) as stream:
        stream.write(data)


def archive(raw, inputs, history, evidence):
    # The fixture has already compared every raw byte or word. Retain exact
    # masks and visits, checked outputs, scores, IDs, per-block digests and
    # both ends of the largest streams. Raw files stay in the build tree.
    stride, score, ids, output, lse, score_stride = {
        24576: (1 << 24, 0x100000, 0x140000, 0xd00000, 0xe00000, 65536),
        90112: (1 << 25, 0x200000, 0x280000, 0x1900000, 0x1a00000, 131072),
    }[history]
    evidence.mkdir()
    for name in ("samples.sha256", "activity.tsv.gz"):
        shutil.copyfile(raw/name, evidence/name)
    block = 1 << 20
    records = {}
    for file in sorted(raw.glob("*.bin")):
        data = file.read_bytes()
        name = file.name
        if name.startswith(("main", "dots")):
            require(len(data) >= 8192, "short tensor stream")
            records[name] = {
                "bytes": len(data),
                "sha256_per_mib": [hashlib.sha256(data[i:i+block]).hexdigest()
                                   for i in range(0, len(data), block)],
            }
            write_gz(evidence/(name+".ends"), data[:4096]+data[-4096:])
        elif name == "output.bin":
            require(len(data) == 2*stride, "DDR extent")
            for request in range(2):
                image = memoryview(data)[request*stride:(request+1)*stride]
                for role, start, size in [("output", output, 4*65536), ("lse", lse, 4*256)]:
                    section = image[start:start+size]
                    key = f"{role}{request}.bin"
                    require(section == (inputs/("expected_"+key)).read_bytes(), key)
                    write_gz(evidence/key, section)
                write_gz(evidence/f"ddr_ids{request}.bin", image[ids:ids+4*512*4])
                write_gz(evidence/f"ddr_scores{request}.bin", image[score:score+4*score_stride])
        else:
            write_gz(evidence/name, data)
    require(len(records) == 4, "incomplete streams")
    (evidence/"blocks.json").write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    archive(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
