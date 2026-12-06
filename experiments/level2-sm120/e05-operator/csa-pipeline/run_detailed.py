#!/usr/bin/env python3
"""Run paired CSA kernels in isolated FlashGPU-Sim working directories."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent


def run(case, args):
    out = args.output / case["name"]
    out.mkdir()
    work = out / "work"
    work.mkdir()
    for name in ("gpgpusim.config", "config_ampere_islip.icnt", "sass_primary_hints.rules"):
        shutil.copy2(args.build / "sparse-5090" / name, work)
    fixture = args.fixtures / case["fixture"]
    command = [str(HERE / "driver"), "--fixture-dir", str(fixture), "--out-dir", str(out)]
    for key, value in case["flags"].items():
        command.extend(["--" + key.replace("_", "-"), str(value)])
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANDANTE_")}
    options = {"ANDANTE_HW_" + k.upper(): str(v) for k, v in case.get("hardware", {}).items()}
    if case["flags"]["mode"] in ("andante", "serial", "pipeline"):
        (out / "trace").mkdir()
        options["ANDANTE_TRACE_DIR"] = str(out / "trace")
    env.update(options)
    record = dict(case=case, command=command, options=options, build=str(args.build),
                  threads=env.get("OMP_NUM_THREADS"), start=time.time())
    (out / "command.json").write_text(json.dumps(record, indent=2))
    with (out / "sim_stdout.log").open("w") as log:
        p = subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    record["simulation_rc"] = p.returncode
    if (out / "ids.bin").exists() and (out / "out.bin").exists():
        check = ["python3", str(HERE / "verify.py"), str(fixture), str(out),
                 "--check-fixture-sha256", "--json", str(out / "verify.json")]
        with (out / "verify.log").open("w") as log:
            record["verification_rc"] = subprocess.run(check, stdout=log, stderr=subprocess.STDOUT).returncode
    record["end"] = time.time()
    ok = p.returncode == 0 and record.get("verification_rc") == 0
    (out / "status.json").write_text(json.dumps(record, indent=2))
    print(case["name"], "PASS" if ok else "FAIL", record["end"] - record["start"], flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "fixtures", "matrix", "output"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cases = json.loads(args.matrix.read_text())
    names = {case["name"] for case in cases}
    if not cases or len(names) != len(cases) or any(Path(n).name != n or n in ("", "..") for n in names):
        parser.error("Specify unique case names within the output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = (args.build / "simulator/lib" / os.environ["GPGPUSIM_CONFIG"] / "libcudart.so").resolve()
    paths = [runtime, HERE / "driver", args.matrix, args.build / "sparse-5090/gpgpusim.config"]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (args.output / "hashes.json").write_text(json.dumps(hashes, indent=2))
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda case: run(case, args), cases))
    return int(not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
