"""Reconstruct the matched timing comparisons from the archived ProArt runs."""
import argparse
import csv
import hashlib
import json
import re
import runpy
import sys
import tarfile
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "query-calibration"
BASE_RUNTIME = "9a40a392d905db516433269c84012cf74ac1c345e01932f3d5629a844e8be5c8"
GUARDED_RUNTIME = "b241f9577497aeab2ac584ccbc683aa17b86db4354c467a0bdd292c5892d1cc5"
OPCODES = ("ld.volatile.shared.b32", "ld.volatile.shared.v4.b32",
           "ldmatrix.sync.aligned.m8n8.x4.shared.b16")


def value(log, name):
    match, = re.findall(r"^" + re.escape(name) + r" = (\d+)$", log, re.M)
    return int(match)


def load_cases(kind):
    cases = {}
    for path in sorted(HERE.glob(f"{kind}-*.tar.gz")):
        with tarfile.open(path) as bundle:
            for member in bundle:
                label, name = member.name.rsplit("/", 1)
                files = cases.setdefault(label, {})
                assert name not in files
                files[name] = bundle.extractfile(member).read().decode()
    for label, files in cases.items():
        hashes = [line.split()[0] for line in files["identity.sha256"].splitlines()]
        assert len(hashes) == 5
        runtime = GUARDED_RUNTIME if label.startswith(("full", "shared")) else BASE_RUNTIME
        assert hashes[1] == runtime
        for name, digest in zip(("gpgpusim.config", "sass_primary_hints.rules",
                                 "config_ampere_islip.icnt"), hashes[2:]):
            assert hashlib.sha256(files[name].encode()).hexdigest() == digest
    return cases


def schedule(files):
    pattern = r"^(\d+) orig=(\d+) src=(\S+):(\d+) uid=\d+ .*? \| (.+)$"
    records = re.findall(pattern, files["schedule.txt"], re.M)
    sites = Counter((file, line) for _, _, file, line, _ in records)
    counts = {(file, line): int(count) for file, line, count in re.findall(
        r"^(\S+) (\d+) : (\d+) ", files["gpgpu_inst_stats.txt"], re.M)}
    result = {}
    for index, original, file, line, source in records:
        assert original not in result
        # Omit ambiguous source lines when attributing a site's dynamic reach.
        count = counts.get((file, line), 0) if sites[file, line] == 1 else 0
        result[original] = (index, source, count)
    assert result
    return result


def different_positions(original, candidate):
    assert original.keys() == candidate.keys()
    changed = [item for key, item in candidate.items() if item[0] != original[key][0]]
    return len(changed), sum(int(item[2] > 0) for item in changed)


def row(writer):
    cases = load_cases("row")
    baseline = cases["baseline"]
    original = schedule(baseline)
    native_activity = PREVIOUS / "attention/results/native/activity.csv"
    with native_activity.open() as stream:
        native_us = median(int(r["attention_duration_ns"]) for r in csv.DictReader(stream)) / 1000
    writer.writerow(("setting", "seed", "kernel_cycles", "kernel_us", "error_vs_native_pct",
                     "positions_changed", "changed_unique_executed", "shared_stalls", "bank_conflicts",
                     "unequal_bf16", "max_abs", "relative_rms"))
    for label in ("baseline", "off", "matrix", "mma", "combined", "shared", "full", "full-off", "full-714"):
        files = cases[label]
        log = files["simulation.log"]
        seed = 714 if label.endswith("-714") else 713
        capture = json.loads(files["capture-check.json"])
        assert capture["seed"] == seed and capture["verified_files"] == 25
        if seed == 713:
            assert files["capture-check.json"] == baseline["capture-check.json"]
        assert files["simulation.exit"].strip() == "0" and "PASS all 64 heads of the first query" in log
        assert value(log, "gpu_tot_issued_cta") == 2
        assert value(log, "gpgpu_n_tma_read_tx_completed") == 1280
        if seed == 713:
            assert [value(log, name) for name in ("gpu_sim_insn", "L2_total_cache_accesses",
                                                  "L2_total_cache_misses")] == [10733550, 28738, 16345]
        cfg = baseline["gpgpusim.config"]
        if label in ("off", "full-off"):
            cfg = cfg.replace("-gpgpu_ptx_reorder_sass_guided 1", "-gpgpu_ptx_reorder_sass_guided 0")
        assert cfg == files["gpgpusim.config"] and files["config_ampere_islip.icnt"] == baseline["config_ampere_islip.icnt"]
        assert files["identity.sha256"].split()[0] == baseline["identity.sha256"].split()[0]
        if label in ("off", "matrix", "mma", "combined"):
            assert files["identity.sha256"].splitlines()[1].split()[0] == baseline["identity.sha256"].splitlines()[1].split()[0]
        if label == "full-off":
            assert value(log, "gpu_kernel_sim_cycle[1]") == value(cases["off"]["simulation.log"], "gpu_kernel_sim_cycle[1]")
            assert [s[:2] for s in schedule(files).values()] == [s[:2] for s in schedule(cases["off"]).values()]
        result, = re.findall(r"First query BF16 elements=32768 unequal_bits=(\d+) max_abs=(\S+) "
                             r"relative_rms=(\S+) outside_tolerance=0", log)
        if seed == 713:
            assert result == ("6", "6.10351562e-05", "3.55676698e-05")
        cycles = value(log, "gpu_kernel_sim_cycle[1]")
        assert cycles + 2 == value(log, "gpu_sim_cycle") and "-gpgpu_clock_domains 2857:" in cfg
        usec = cycles / 2857
        moved = different_positions(original, schedule(files))
        writer.writerow((label, seed, cycles, f"{usec:.3f}",
                         f"{(usec / native_us - 1) * 100:.2f}" if seed == 713 else "",
                         *moved, value(log, "gpgpu_n_stall_shd_mem"), value(log, "gpgpu_n_shmem_bkconflict"),
                         *result))


def mixed(writer):
    cases = load_cases("probe")
    summary = runpy.run_path(str(PREVIOUS / "tma/summarize.py"))["summary"]
    native = {}
    with tarfile.open(PREVIOUS / "tma/evidence.tar.gz") as archive:
        native.update((r[2], r[5]) for r in summary(archive, "native", 15))
    writer.writerow(("setting", "mode", "window_cycles", "error_vs_native_pct", "changed_positions",
                     "changed_unique_executed_in_probe", "producer_cycles", "reader_cycles"))
    assert native == {"copy": 15187, "load": 16770, "mixed": 16520, "serial": 32098}
    labels = ("baseline-mix-guide", "combined-mix-guide", "full-mix-guide")
    baseline = cases[labels[0]]
    for label in labels:
        files = cases[label]
        assert files["identity.sha256"].split()[0] == baseline["identity.sha256"].split()[0]
        assert files["gpgpusim.config"] == baseline["gpgpusim.config"]
        moved = different_positions(schedule(baseline), schedule(files))
        path = HERE / ("probe-candidate.tar.gz" if label == "full-mix-guide" else "probe-controls.tar.gz")
        with tarfile.open(path) as archive:
            for r in summary(archive, label, 15):
                writer.writerow((label, r[2], r[5], f"{(r[5]/native[r[2]] - 1)*100:.2f}", *moved, *r[7:]))


def tiny(writer):
    cases = load_cases("probe")
    writer.writerow(("access", "loops", "baseline_cycles", "candidate_cycles", "changed_positions",
                     "changed_unique_executed", "checked_load_site_threads"))
    for access, opcode in enumerate(OPCODES):
        for loops in (4, 16):
            base, revised = [cases[f"{prefix}-tiny/bw{access}-{loops}"] for prefix in ("baseline", "full")]
            assert base["identity.sha256"].split()[0] == revised["identity.sha256"].split()[0]
            assert base["gpgpusim.config"] == revised["gpgpusim.config"]
            schedules, cycles = [], []
            for files in (base, revised):
                log = files["simulation.log"]
                cfg = files["gpgpusim.config"].splitlines()
                assert "-gpgpu_ptx_reorder 1" in cfg and "-gpgpu_ptx_reorder_sass_guided 1" in cfg
                assert value(log, "gpu_tot_issued_cta") == 12
                components = 1 if access == 0 else 4
                check = f"PASS 3072 output lanes and all {components} packed components"
                assert check in log and f"payload_bytes={3072 * 8 * loops * 4 * components}" in log
                current = schedule(files)
                counts = [r[2] for r in current.values() if r[1].startswith(opcode + " ")]
                assert counts == [3072 * loops] * 8
                schedules.append(current)
                cycles.append(value(log, "gpu_sim_cycle"))
            writer.writerow((opcode, loops, *cycles, *different_positions(*schedules), sum(counts)))


def throughput(writer):
    read_case = runpy.run_path(str(HERE.parents[1] / "matrix-fix/summarize-bandwidth.py"))["read_case"]
    writer.writerow(("access", "cycles_128", "cycles_256", "payload_B_per_SM_cycle"))
    with tarfile.open(PREVIOUS / "throughput/results/v4-32.tar.gz") as old, \
            tarfile.open(HERE / "throughput.tar.gz") as candidate:
        for access, name in enumerate(OPCODES):
            samples = []
            for loops in (128, 256):
                baseline = read_case(old, access, 128, loops)
                sample = read_case(candidate, access, 128, loops)
                assert sample[4][1] == GUARDED_RUNTIME
                assert baseline[:4] == sample[:4] and baseline[4][0] == sample[4][0]
                cfg = candidate.extractfile(f"micro/bw{access}-128-{loops}/gpgpusim.config").read()
                assert b"-gpgpu_ptx_reorder 0\n" in cfg and b"-gpgpu_ptx_reorder_sass_guided 0\n" in cfg
                samples.append(sample)
            lo, hi = samples
            writer.writerow((name, lo[0], hi[0], f"{(hi[2] - lo[2])/(hi[0] - lo[0]):.4f}"))


if __name__ == "__main__":
    actions = {"row": row, "mixed": mixed, "tiny": tiny, "throughput": throughput}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", choices=actions)
    args = parser.parse_args()
    actions[args.comparison](csv.writer(sys.stdout, lineterminator="\n"))
