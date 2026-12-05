"""Check a release replay against the registered native prefix tensors and report its interval."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct


# SHA-256 of BF16 and LSE from the first native block at each frozen prefix.
REFERENCE_HASHES = {
    1: ("636d9d25c2521db522dd094beca225f4a78c1edbcd1bea4bf5b21480a4a711a4",
        "06d3da1595607f343ffaaab1204c83963eb39177c4c0066d7e4a5a5553fe4941"),
    85: ("422f5c1c559003c0c041e92c489a01f430ded357ce2556dec8bea27bf597a215",
         "178e23735ca9651494949073ccb92f9ed934362cf98bda405ed2523d8c3d357b"),
    86: ("dfed9b02992282cebd3bf53f017856bfd2eafa1e79db1c394baceae61413acb0",
         "d26d6820f0d8596b7a055d0c0f12c493afefc58cec9cca495a0d6c423b9e9667"),
}
BOARD_SHA256 = "ec3f67c99f4956d350ea97ae5a2c84b947b7d4b710bc1150598246cbba06f18a"


SHARED_WORD_BOARD_SHA256 = "6d2b031155b12c126417f3cc0fe097a320da2661a7f3e55b778e10ee9914e5e8"


def verified_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return data


def bf16_stats(data, reference, count):
    if len(data) != 2 * count or len(reference) != 2 * count:
        raise ValueError(f"Expected {count} BF16 elements in both arrays")
    # A decode table keeps the all-element check small even on the 172-CTA prefix.
    table = struct.unpack("<65536f", struct.pack("<65536I", *(i << 16 for i in range(65536))))
    unequal = outside = 0
    max_error = error2 = ref2 = 0.0
    for (actual,), (expected,) in zip(struct.iter_unpack("<H", data),
                                      struct.iter_unpack("<H", reference)):
        x, y = table[actual], table[expected]
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Nonfinite BF16 value")
        e = abs(x - y)
        unequal += actual != expected
        outside += e > 0.005 + 0.03 * abs(y)
        max_error = max(max_error, e)
        error2 += e * e
        ref2 += y * y
    return unequal, outside, max_error, math.sqrt(error2 / (ref2 or 1))


def decode_lse(data, heads):
    values = struct.unpack(f"<{heads}f", data)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Nonfinite LSE value")
    return values


# Manifests produced by the untimed fixture generator before scoring.
HOLDOUT_MANIFESTS = {
    92741: "1525ea46e4ad7d1b5c319a2e9a68ad80ff228c6c704580cd3cd0e521e4e0eef6",
    384619: "ee8eefa60d4824ff1b868df9a37f5788da12b16fbb08eef14313f3b42d29153f",
    642807: "4b39e7d8cf1c331ca2833d66dc346a35784eeb48e3c1783079791615bbd71c5e",
}


def reference_hashes(queries, manifest):
    if manifest is None:
        return REFERENCE_HASHES[queries]
    data = manifest.read_bytes()
    fixture = json.loads(data)
    if hashlib.sha256(data).hexdigest() != HOLDOUT_MANIFESTS.get(fixture["seed"]):
        raise ValueError("Unregistered sparse input manifest")
    refs = fixture["native_references"][f"q{queries}"]
    return refs["bf16"], refs["lse"]


def score(run, native_bf16, native_lse, queries=1, manifest=None, *, shared_word_service=False):
    log = (run / "simulation.log").read_text()
    records = [line for line in log.splitlines() if line.startswith("observed_kernel_uid=")]
    if len(records) != 1:
        raise ValueError(f"Expected one retirement record, observed {len(records)}")
    edge = re.fullmatch(r"observed_kernel_uid=1 first_issue=(\d+) retired=(\d+)", records[0])
    if not edge:
        raise ValueError(f"Unexpected retirement record: {records[0]}")
    first, retired = map(int, edge.groups())
    total, = map(int, re.findall(r"^gpu_tot_sim_cycle = (\d+)$", log, re.M))
    ctas, = map(int, re.findall(r"^gpu_tot_issued_cta = (\d+)$", log, re.M))
    if ctas != 2 * queries or not (0 <= first < retired <= total):
        raise ValueError("Unexpected grid or completion timestamps")
    board_sha256 = SHARED_WORD_BOARD_SHA256 if shared_word_service else BOARD_SHA256
    board = verified_bytes(run / "gpgpusim.config", board_sha256)
    verified_bytes(run / "config_ampere_islip.icnt",
                   "3796695c663983ca84dd3f1bc8cc0326a5330206afa09cb2d399777c6310d99c")
    verified_bytes(run / "sass_primary_hints.rules",
                   "cdb5a764dd0c5b2ef407dfbfd49bf5d6d391f760f23070a9c9efb766895f5549")
    clocks, = re.findall(r"^-gpgpu_clock_domains (\S+)$",
                         board.decode(), re.M)
    core_mhz = float(clocks.split(":")[0])
    heads = queries * 64
    elements = heads * 512
    bf16_hash, lse_hash = reference_hashes(queries, manifest)
    unequal, outside, max_error, rms = bf16_stats(
        (run / "bf16.bin").read_bytes(), verified_bytes(native_bf16, bf16_hash), elements)
    lse = decode_lse((run / "lse.bin").read_bytes(), heads)
    lse_ref = decode_lse(verified_bytes(native_lse, lse_hash), heads)
    prefix = "the first query" if queries == 1 else f"each of the first {queries} queries"
    max_lse = max(abs(x - y) for x, y in zip(lse, lse_ref))
    return {
        "ctas": ctas, "first_issue": first, "retired": retired, "total_cycles": total,
        "active_cycles": retired - first, "drain_cycles": total - retired,
        "clock_domains_mhz": clocks, "active_us": (retired - first) / core_mhz,
        "bf16_elements": elements, "bf16_unequal": unequal,
        "bf16_max_abs": max_error, "bf16_outside_tolerance": outside,
        "bf16_relative_rms": rms, "lse_elements": len(lse), "lse_max_abs": max_lse,
        "board_sha256": board_sha256,
        "native_bf16_sha256": bf16_hash,
        "native_lse_sha256": lse_hash,
        "numerics_pass": outside == 0 and rms < 0.05 and max_lse <= 1e-5,
        "launcher_pass": f"PASS all 64 heads of {prefix}" in log.splitlines(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("native_bf16", type=Path)
    parser.add_argument("native_lse", type=Path)
    parser.add_argument("--queries", type=int, choices=(1, 83, 84, 85, 86), default=1)
    parser.add_argument("--manifest", type=Path, help="Frozen holdout manifest (omit for seed 713)")
    parser.add_argument("--shared-word-service", action="store_true",
                        help="Require the calibrated RTX 5090 shared-load preset")
    args = parser.parse_args()
    if args.manifest is None and args.queries not in REFERENCE_HASHES:
        parser.error("This query count requires a holdout manifest")
    result = score(args.run, args.native_bf16, args.native_lse, args.queries, args.manifest,
                   shared_word_service=args.shared_word_service)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["numerics_pass"] and result["launcher_pass"] else 1)
