"""Check release-forward replay identities and emit candidate totals for score-paper.py."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import re
import sys

from kernel_interval import observed_interval


GEMMS = {
    "m1760_n16_k1760": (28, 28160),
    "m3072_n16_k1024": (48, 49152),
    "m2048_n128_k2048": (64, 262144),
}
PREFILL = {
    "gqa": ("_llama3_gqa_attn_fwd_qkv_tiled", 128, 1),
    "rmsnorm": ("_llama3_layer_rmsnorm_tile", 256, 2),
}


# Each calibrated profile appends the scalar shared-word option to the published bytes.
SHARED_WORD_PROFILES = {
    "aa73dcc453c5d246bbcbc6c579219f6938e077bda3b8fa4931950265566432b1":
        "cddcbddfbea98587658c4d27782ff013444b1766af032e2a4ed1f3e841623beb",
    "4af81b39fbec6b80023a1be57b4be0c7b451285e93fc4d749d63ab90c73b83a0":
        "dc6375a132f889af9fc395e4245f1569b97ada8cfc6451b47a899dec6f4e7504",
}


def identities(path):
    result = {}
    for line in path.read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        name = Path(filename).name
        if name in result or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid identity in {path} for {name}")
        result[name] = digest
    return result


def total(run, released, runtime, symbol, ctas, elements, arg, *, activity=None, shared_word_service=False):
    captured = identities(run / "identity.sha256")
    original = identities(released / "identity.sha256")
    lib = "libcudart.so.12"
    if original.pop(lib) != "68514fbe13f1136b8a8a24da91900a0bcc6bcfe310eca6cdc895048167f07d86":
        raise ValueError(f"{released}: unexpected release runtime")
    if shared_word_service:
        original["gpgpusim.config"] = SHARED_WORD_PROFILES[original["gpgpusim.config"]]
    if captured.pop(lib) != runtime or captured != original:
        raise ValueError(f"{run}: capture, preset or runtime differs")
    for name in ("gpgpusim.config", "config_ampere_islip.icnt", "sass_primary_hints.rules"):
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != original[name]:
            raise ValueError(f"{run}: mismatched {name}")
    path = run / "simulation.log"
    if path.is_file():
        log = path.read_text()
    else:
        with gzip.open(run / "simulation.log.gz", "rt") as stream:
            log = stream.read()
    expected = f"Validation PASSED for arg[{arg}]: all {elements} elements match"
    if log.count(expected) != 1 or "Validation FAILED" in log:
        raise ValueError(f"{run}: full FP16 check failed")
    if re.findall(r"^kernel_name = (\S+) *$", log, re.M) != [symbol]:
        raise ValueError(f"{run}: unexpected kernel")
    if re.findall(r"^gpu_tot_issued_cta = (\d+)$", log, re.M) != [str(ctas)]:
        raise ValueError(f"{run}: unexpected CTA count")
    cycles, = re.findall(r"^gpu_tot_sim_cycle = (\d+)$", log, re.M)
    if int(cycles) <= 0 or not 0 < float((run / "wall.txt").read_text()) <= 600:
        raise ValueError(f"{run}: invalid cycles or simulator wall time")
    if activity is not None:
        activity.update(observed_interval(log, int(cycles)))
    return int(cycles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Five fresh run directories named by case")
    parser.add_argument("gemm_release", type=Path, help="Extracted simulation-evidence.tar.gz")
    parser.add_argument("prefill_release", type=Path, help="Extracted table8-evidence directory")
    parser.add_argument("runtime_sha256", help="Runtime that passed the production q1 numerical checks")
    parser.add_argument("--require-observer", action="store_true",
                        help="Verify and report first issue, retirement and activity from each process")
    parser.add_argument("--shared-word-service", action="store_true",
                        help="Require the calibrated preset at both published operating points")
    args = parser.parse_args()
    inputs = [(case, args.gemm_release / f"artifact-{case}", "kernel_tma_gemm", ctas, elems, 2)
              for case, (ctas, elems) in GEMMS.items()]
    inputs.extend((case, args.prefill_release / f"e5-historical-{case}", name, ctas, 1048576, arg)
                  for case, (name, ctas, arg) in PREFILL.items())
    fields = ["case", "total_cycles"]
    if args.require_observer:
        fields.extend(["first_issue", "retired", "active_cycles"])
    rows = []
    for case, released, symbol, ctas, elems, arg in inputs:
        activity = {}
        count = total(args.runs / case, released, args.runtime_sha256, symbol, ctas, elems, arg,
                      activity=activity if args.require_observer else None,
                      shared_word_service=args.shared_word_service)
        rows.append({"case": case, "total_cycles": count, **activity})
    writer = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
