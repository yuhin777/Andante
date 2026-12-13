"""Run one seed-713 attention prefix in a fresh FlashGPU-Sim process on Linux."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import runpy
import shutil
import subprocess
import time

from layouts import NETWORKS, VARIANTS, description

ROOT = Path(__file__).resolve().parents[1]
JOINT = ROOT / "rtx5090-joint"
ROWS = {"stock1": 1, "off1": 1, "smoke": 1, "D": 1, "DP": 1, "DH32": 1,
        "stock85": 85, "off85": 85, "D85": 85, "J": 85, "P": 85, "H32": 85, "stock86": 86}
CAPTURE = "c4b96c16049ada76a318a64b6db9db04960d77cb3839c5b55dcccd6751ca73fc"
BLOCKS = "9a65c1ab1ed223277ed5d1917640a392b655a01bec7153146d93ac67321aa954"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    parser.add_argument("case", choices=ROWS)
    for name in ("build", "launchers", "inputs", "native", "out"):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    parser.add_argument("--phase", action="store_true", help="Delay a concurrent scan by half a frame")
    parser.add_argument("--study", choices=VARIANTS, help="Record one contention diagnostic")
    args = parser.parse_args()
    if args.study and (args.phase or args.case not in ("off85", "D", "D85", "J", "DH32", "H32")):
        parser.error("Use --study with off85, D, D85, J, DH32 or H32 without --phase")
    if args.case == "D85" and not args.study:
        parser.error("The held full-grid control requires --study")
    if args.phase and args.case not in ("J", "P", "H32"):
        parser.error("--phase requires J, P or H32")
    sim = args.build / "simulator"
    patched = (sim / "src/gpgpu-sim/dma.h").is_file()
    if patched == args.case.startswith("stock"):
        parser.error("Select the stock build for stock cases and the indexer build otherwise")
    cpus = sorted(os.sched_getaffinity(0))[:8]
    if len(cpus) < 8:
        parser.error("Reserve eight CPUs for this replay")
    os.sched_setaffinity(0, cpus)
    out, capture = args.out, args.inputs / "seed-713"
    rows = ROWS[args.case]
    app = args.launchers / "attention_sim"
    case = args.case + ("-phase" if args.phase else "")
    out.mkdir()
    scorer = runpy.run_path(str(JOINT / "score-release-q1.py"))
    scorer["verified_bytes"](capture / "manifest.json", CAPTURE)
    scorer["verified_bytes"](args.native / "blocks.jsonl", BLOCKS)
    runpy.run_path(str(ROOT / "sparse/verify_capture.py"))["verify"](capture)
    subprocess.run(["sha256sum", "-c", "launchers.sha256"], cwd=args.launchers, check=True)
    for name in ("gpgpusim.config", "config_ampere_islip.icnt", "sass_primary_hints.rules"):
        shutil.copyfile(args.build / "sparse-5090" / name, out / name)
    scorer["verified_bytes"](out / "gpgpusim.config", scorer["SHARED_WORD_BOARD_SHA256"])
    env, lib, observer = runtime(sim, app, out)
    if not case.startswith(("stock", "off")):
        env["ANDANTE_SCAN"] = case
    if args.study:
        env["ANDANTE_METRICS"] = "1"
        if args.study in NETWORKS:
            env["ANDANTE_NETWORK"] = args.study
        if case != "off85":
            (out / "layout.txt").write_text(description(args.study, 320 if "H32" in case else 576))
            env["ANDANTE_LAYOUT"] = "layout.txt"
    command = ["timeout", "-k", "3", "2097", "prlimit", "--core=0", f"--as={12 << 30}",
               "--", "env", f"LD_PRELOAD={observer}", str(app), str(capture), str(rows)]
    record = dict(case=case, cpus=cpus, command=command, app_sha256=sha(app), runtime_sha256=sha(lib),
                  observer_sha256=sha(observer), manifest_sha256=CAPTURE, blocks_sha256=BLOCKS)
    if args.study:
        record.update(study=args.study, switches={k: v for k, v in env.items() if k.startswith("ANDANTE_")})
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    record["wall_seconds"] = simulate(out, command, env)
    record["max_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    native = args.native / f"block-01-q{rows}"
    score = scorer["score"](out, native / "bf16.bin", native / "lse.bin", rows, shared_word_service=True)
    score.update(record, bf16_sha256=sha(out / "bf16.bin"), lse_sha256=sha(out / "lse.bin"))
    (out / "score.json").write_text(json.dumps(score, indent=2, allow_nan=False) + "\n")
    if not (score["numerics_pass"] and score["launcher_pass"]):
        raise SystemExit(f"Numerical validation failed in {out}")


if __name__ == "__main__":
    main()
