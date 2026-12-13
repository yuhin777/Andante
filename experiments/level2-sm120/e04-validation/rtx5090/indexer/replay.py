"""Run one seed-713 attention prefix in a fresh FlashGPU-Sim process on Linux."""

import argparse
import json
import os
from pathlib import Path
import re
import resource
import runpy
import shutil
import subprocess
import time

from layouts import CASES, VARIANTS, launch

ROOT = Path(__file__).resolve().parents[1]
JOINT = ROOT / "rtx5090-joint"
CAPTURE = "c4b96c16049ada76a318a64b6db9db04960d77cb3839c5b55dcccd6751ca73fc"
BLOCKS = "9a65c1ab1ed223277ed5d1917640a392b655a01bec7153146d93ac67321aa954"


CAPTURES = runpy.run_path(str(ROOT / "sparse/verify_capture.py"))
sha = CAPTURES["digest"]
REFERENCE = runpy.run_path(str(JOINT / "score-release-q1.py"))


def runtime(sim, app, out):
    # The setup script sets both the library search path and CUDA tool paths.
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("ANDANTE_", "FLASHGPU_", "GPGPUSIM_", "LD_PRELOAD", "PHASE_TRACE", "E4_GCC_LAUNCH"))}
    env.setdefault("CUDA_INSTALL_PATH", "/usr/local/cuda-13.2")
    raw = subprocess.check_output(["bash", "-c", "source setup_environment >&2 && env -0"],
                                  env=env, cwd=sim, stderr=(out / "environment.log").open("w"))
    env = dict(entry.split("=", 1) for entry in os.fsdecode(raw).split("\0") if entry)
    subprocess.run(["sha256sum", "-c", "../runtime.sha256", "../runtime-tools.sha256"],
                   cwd=sim, check=True)
    loader = subprocess.check_output(["ldd", app], cwd=out, env=env, text=True)
    (out / "runtime.txt").write_text(loader)
    lib, = re.findall(r"libcudart\.so\.13 => (\S+)", loader)
    if not Path(lib).samefile(sim / "lib" / env["GPGPUSIM_CONFIG"] / "libcudart.so"):
        raise ValueError("Launcher did not resolve the selected simulator")
    observer = out / "observer.so"
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-DFLASH_GPGPU_SIM",
                    "-DFLASH_GPGPU_SIM_OMP", "-I", sim / "src", "-I", env["CUDA_INSTALL_PATH"] + "/include",
                    JOINT / "kernel-boundaries.cc", "-ldl", "-o", observer], check=True, env=env)
    env.update(OMP_NUM_THREADS="8", OMP_PLACES="threads", OMP_PROC_BIND="true", OMP_DYNAMIC="false")
    return env, Path(lib), observer


def simulate(out, command, env):
    start = time.monotonic()
    with (out / "simulation.log").open("wb") as log, (out / "progress.log").open("w") as progress:
        with subprocess.Popen(command, cwd=out, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                log.write(line)
                match = re.match(rb"(?:Progress:|andante_progress) cycle=(\d+)", line)
                if match and int(match[1]) % 50000 == 0:
                    log.flush()
                    record = f"{time.monotonic()-start:.2f}s {line.decode().strip()}"
                    print(record, file=progress, flush=True)
                    print(record, flush=True)
    wall = time.monotonic() - start
    (out / "simulation.exit").write_text(f"{process.returncode}\n")
    (out / "wall.txt").write_text(f"{wall:.3f}\n")
    if process.returncode:
        raise SystemExit(f"Simulator exited {process.returncode}, inspect {out}")
    return wall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    for name in ("build", "launchers", "inputs", "native", "out"):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    parser.add_argument("--study", choices=VARIANTS, help="Record one contention diagnostic")
    args = parser.parse_args()
    case = args.case
    try:
        switches, plan = launch(case, args.study)
    except ValueError as exc:
        parser.error(str(exc))
    sim = args.build / "simulator"
    patched = (sim / "src/gpgpu-sim/dma.h").is_file()
    if patched == args.case.startswith("stock"):
        parser.error("Select the stock build for stock cases and the indexer build otherwise")
    cpus = sorted(os.sched_getaffinity(0))[:8]
    if len(cpus) < 8:
        parser.error("Reserve eight CPUs for this replay")
    os.sched_setaffinity(0, cpus)
    out, capture = args.out, args.inputs / "seed-713"
    rows = CASES[case].rows
    app = args.launchers / "attention_sim"
    out.mkdir()
    REFERENCE["verified_bytes"](capture / "manifest.json", CAPTURE)
    REFERENCE["verified_bytes"](args.native / "blocks.jsonl", BLOCKS)
    CAPTURES["verify"](capture)
    registered = (ROOT / "sparse/registered.sha256").read_text()
    expected, = re.findall(r"^(\w+)  attention\.o$", registered, re.M)
    REFERENCE["verified_bytes"](args.launchers / "attention.o", expected)
    sealed = (args.launchers / "launchers.sha256").read_text()
    executable, = re.findall(r"^(\w+)  attention_sim$", sealed, re.M)
    REFERENCE["verified_bytes"](app, executable)
    for name in ("gpgpusim.config", "config_ampere_islip.icnt", "sass_primary_hints.rules"):
        shutil.copyfile(args.build / "sparse-5090" / name, out / name)
    REFERENCE["verified_bytes"](out / "gpgpusim.config", REFERENCE["SHARED_WORD_BOARD_SHA256"])
    env, lib, observer = runtime(sim, app, out)
    if plan:
        (out / "scan.txt").write_text(plan)
    env.update(switches)
    command = ["timeout", "-k", "3", "2097", "prlimit", "--core=0", f"--as={12 << 30}",
               "--", "env", f"LD_PRELOAD={observer}", str(app), str(capture), str(rows)]
    record = dict(case=case, cpus=cpus, command=command, switches=switches,
                  app_sha256=executable, runtime_sha256=sha(lib),
                  observer_sha256=sha(observer), manifest_sha256=CAPTURE, blocks_sha256=BLOCKS)
    if args.study:
        record["study"] = args.study
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    record["wall_seconds"] = simulate(out, command, env)
    if plan and args.study:
        record["sectors_sha256"] = sha(out / "sectors.bin")
    record["max_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    native = args.native / f"block-01-q{rows}"
    score = REFERENCE["score"](out, native / "bf16.bin", native / "lse.bin", rows, shared_word_service=True)
    score.update(record, bf16_sha256=sha(out / "bf16.bin"), lse_sha256=sha(out / "lse.bin"))
    (out / "score.json").write_text(json.dumps(score, indent=2, allow_nan=False) + "\n")
    if not (score["numerics_pass"] and score["launcher_pass"]):
        raise SystemExit(f"Numerical validation failed in {out}")


if __name__ == "__main__":
    main()
