"""Verify the probe binary and logs, then print the native and simulated intervals."""
import csv
import hashlib
from pathlib import Path
import re
import statistics
import sys
import tarfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main(archive):
    with tarfile.open(archive, "r:gz") as source:
        def read(name):
            return source.extractfile(name).read()

        def lines(name):
            return read(name).decode().splitlines()

        binary = hashlib.sha256(read("chase")).hexdigest()
        require(lines("native-sha256.txt")[0].split()[0] == binary, "Native binary mismatch")
        require("NVIDIA GeForce RTX 5080" in "\n".join(lines("gpu.csv")), "Native device")
        sass = read("sass.txt").decode()
        ptx = read("ptx.txt").decode()
        require(hashlib.sha256(Path(__file__).with_name("chase.cu").read_bytes()).hexdigest()
                == lines("source.sha256")[0].split()[0], "Probe source mismatch")
        models = ["native", "baseline", "global23", "candidate", "vector32"]
        config_sets = {model: set(lines(f"{model}/gpgpusim.config")) for model in models[1:]}
        options_a = {line for line in config_sets["candidate"] if line.startswith("-")}
        options_b = {line for line in config_sets["vector32"] if line.startswith("-")}
        require(options_b == options_a | {"-gpgpu_smem_v4_word_latency 32"},
                "Vector experiment must add only the 32-cycle v4 option")
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["model", "words_per_lane", "loads", "samples", "median_ticks",
                         "iqr_ticks", "kernel_cycles", "slope_since_previous_cycles_per_load"])
        for words, opcode in [(1, "LDS"), (4, "LDS.128")]:
            function = re.search(rf"Function : _Z5chaseILi{words}EEvP6Resulti(.*?)(?:Function :|\Z)",
                                 sass, re.DOTALL).group(1)
            dependency = re.findall(rf"\b{re.escape(opcode)} (R\d+), \[(R\d+)\]", function)
            require(len(dependency) == 32, f"Expected 32 {opcode}")
            for i, (_, address) in enumerate(dependency):
                require(address == dependency[i - 1][0], f"Broken {opcode} pointer chain at {i}")
            require(function.count("SR_CLOCKLO") == 2, f"Missing {opcode} clocks")
            ptx_opcode = "ld.volatile.shared." + ("v4." if words == 4 else "") + "b32 "
            sites = [line.split(ptx_opcode)[1] for line in ptx.splitlines() if ptx_opcode in line]
            require(len(sites) == 32, f"Unexpected PTX count for {ptx_opcode}")
            for site in sites:
                data, pointer = site.rstrip(";").split(", [")
                outputs = data.strip("{}").split(",")
                require(len(set(outputs)) == words and outputs[0] == pointer.rstrip("]"),
                        f"Unexpected PTX pointer or payload for {site}")
            for model in models:
                previous = None
                if model != "native":
                    hashes = lines(f"{model}/sha256.txt")
                    require(hashes[0].split()[0] == binary, f"{model} binary mismatch")
                    config = read(f"{model}/gpgpusim.config")
                    require(hashes[2].split()[0] == hashlib.sha256(config).hexdigest(),
                            f"{model} config mismatch")
                    options = config.decode().splitlines()
                    require("-gpgpu_n_clusters 1" in options, f"{model} SM count")
                    latency = 23 if model == "global23" else 29
                    require(f"-gpgpu_smem_latency {latency}" in options, f"{model} shared latency")
                    if model in ("candidate", "vector32"):
                        require("-gpgpu_smem_scalar_word_latency 23" in options, "Candidate scalar latency")
                for groups in (2, 6, 10):
                    loads = groups * 32
                    prefix = "native-" if model == "native" else model + "/"
                    name = f"{prefix}w{words}-g{groups}.log"
                    log = lines(name)
                    passes = [line for line in log if line.startswith("PASS ")]
                    expected_samples = 33 if model == "native" else 1
                    require(len(passes) == expected_samples, f"Sample count at {name}")
                    ticks = []
                    for sample, passed in enumerate(passes):
                        head = f"PASS words={words} groups={groups} loads={loads} sample={sample} lanes=32 ticks="
                        require(passed.startswith(head), f"Bad result at {name}")
                        ticks.append(int(passed[len(head):]))
                    if model == "native":
                        ticks = ticks[1:]
                        q1, _, q3 = statistics.quantiles(ticks, n=4, method="inclusive")
                        iqr = q3 - q1
                        cycles = ""
                    else:
                        require("gpu_tot_issued_cta = 1" in log, f"CTA count at {name}")
                        require(f"gpgpu_n_shmem_insn = {32 * (loads + 7)}" in log, f"Shared accesses at {name}")
                        counts = [int(line.split()[-1]) for line in log if line.startswith("gpu_sim_cycle = ")]
                        require(len(counts) == 1, f"Kernel cycle count at {name}")
                        cycles = counts[0]
                        iqr = ""
                    median = statistics.median(ticks)
                    slope = ""
                    if previous:
                        slope = (median - previous[0]) / (loads - previous[1])
                        if model != "native":
                            require(cycles - previous[2] == median - previous[0],
                                    f"Clock and total-cycle slopes disagree at {name}")
                    writer.writerow([model, words, loads, len(ticks), median, iqr, cycles, slope])
                    previous = median, loads, cycles


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) == 2 else Path(__file__).with_name("evidence.tar.gz"))
