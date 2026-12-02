"""Validate the matched windows and emit median cycles for the four probe modes."""
import csv
import gzip
import hashlib
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MODES = ("copy", "load", "mixed", "serial")


def read(bundle, name):
    return bundle.extractfile(name).read().decode()


def verify_binary(bundle, target):
    digest = hashlib.sha256(gzip.decompress((HERE / "mix.gz").read_bytes())).hexdigest()
    assert digest == read(bundle, f"{target}/binary.sha256").split()[0]
    assert digest == read(bundle, "build.sha256").split()[0]
    assert hashlib.sha256((HERE / "mix.cu").read_bytes()).hexdigest() == read(
        bundle, "build.sha256").splitlines()[1].split()[0]


def verify_streams(bundle):
    ptx = read(bundle, "ptx.txt")
    assert ptx.count("ld.volatile.shared.u32") == 8
    assert ptx.count("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes") == 12
    sass = read(bundle, "sass.txt")
    assert sass.count("UBLKCP.S.G") == 12
    hot = re.search(r"^.*?\bLDS R13,.*?@P1 BRA", sass[sass.index("/*11a0*/"):], re.S).group()
    assert len(re.findall(r"\bLDS R", hot)) == 8
    assert hot.rindex("LDS R") < hot.index("IADD3")
    assert hot.count("IADD3") == 4
    for target in ("baseline-guide", "candidate-guide"):
        path, = [name for name in bundle.getnames() if name.startswith(f"{target}/sass_ptxline/ptx_sched")]
        scheduled = [line.split(" | ")[1] for line in read(bundle, path).splitlines() if " | " in line]
        loads = [i for i, op in enumerate(scheduled) if op.startswith("ld.volatile.shared.u32")]
        assert len(loads) == 8
        for i, j in zip(loads, loads[1:]):
            register = scheduled[i].split()[1].rstrip(",")
            assert j == i + 2 and register in scheduled[i + 1].split(", ")[1:]
    for baseline, candidate in (("sim", "candidate"), ("baseline-guide", "candidate-guide")):
        base = read(bundle, f"{baseline}/gpgpusim.config").splitlines()
        revised = read(bundle, f"{candidate}/gpgpusim.config").splitlines()
        revised.remove("-gpgpu_smem_scalar_word_latency 23")
        assert base == revised


def summary(bundle, target, groups):
    text = read(bundle, f"{target}/{groups}.log")
    count = 16 if target == "native" else 1
    assert len(re.findall(r"^PASS sample=", text, re.M)) == count * 4
    rows = defaultdict(dict)
    for line in text.splitlines():
        if line.startswith("W,"):
            _, sample, g, loads, mode, warp, *stamps = line.split(",")
            assert (int(g), int(loads)) == (groups, 8)
            key = (int(sample), mode)
            assert int(warp) not in rows[key]
            rows[key][int(warp)] = list(map(int, stamps))

    if target != "native":
        counts = list(map(int, re.findall(r"^gpgpu_n_tma_read_tx_completed = (\d+)", text, re.M)))
        by_launch = [c - p for c, p in zip(counts, [0] + counts)]
        assert by_launch == [32 + (0 if m == "load" else 16 * groups) for m in MODES]
        cfg = read(bundle, f"{target}/gpgpusim.config").splitlines()
        reorder = int(target.endswith("guide"))
        for option in ("-gpgpu_n_clusters 1", "-gpgpu_n_cores_per_cluster 1",
                       f"-gpgpu_ptx_reorder {reorder}", f"-gpgpu_ptx_reorder_sass_guided {reorder}"):
            assert option in cfg
        if target.startswith("candidate"):
            assert "-gpgpu_smem_scalar_word_latency 23" in cfg

    aggregate = defaultdict(lambda: defaultdict(list))
    for sample in range(count):
        for mode in MODES:
            warps = rows[sample, mode]
            assert sorted(warps) == list(range(12))
            producers, readers = [], []
            for warp, stamp in warps.items():
                active = mode != ("load" if warp < 4 else "copy")
                if active:
                    assert all(a < b for a, b in zip(stamp, stamp[1:]))
                    (producers if warp < 4 else readers).append(stamp)
                else:
                    assert stamp == [0, 0, 0, 0]

            if mode == "serial":
                assert max(w[-1] for w in producers) < min(w[0] for w in readers)
            if mode == "mixed":
                # Each of four producers finishes an entire middle batch between
                # the latest reader start and earliest reader end. Every reader
                # completes a load group while all the producer streams are active.
                assert max(w[0] for w in readers) < min(w[1] for w in producers)
                assert max(w[2] for w in producers) < min(w[-1] for w in readers)
                assert max(w[0] for w in producers) < min(w[0] for w in readers)
                assert max(w[1] for w in readers) < min(w[-1] for w in producers)

            if count > 1 and sample < 4:
                continue
            for name, streams in (("all", producers + readers), ("producer", producers),
                                  ("reader", readers)):
                if streams:
                    span = max(w[-1] for w in streams) - min(w[0] for w in streams)
                    aggregate[mode][name].append(span)
    for mode in MODES:
        spans = aggregate[mode]
        yield [target, groups, mode, len(spans["all"]), min(spans["all"]), median(spans["all"]),
               max(spans["all"]), *(median(spans[s]) if spans[s] else "" for s in ("producer", "reader"))]


if __name__ == "__main__":
    with tarfile.open(HERE / "evidence.tar.gz") as bundle:
        verify_streams(bundle)
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("target", "groups", "mode", "samples", "min_cycles", "median_cycles",
                         "max_cycles", "producer_median_cycles", "reader_median_cycles"))
        for target in ("native", "sim", "candidate", "baseline-guide", "candidate-guide"):
            verify_binary(bundle, target)
            for groups in ((15,) if target not in ("native", "sim") else (7, 15)):
                writer.writerows(summary(bundle, target, groups))
