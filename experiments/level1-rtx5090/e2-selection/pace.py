"""Pace identical volatile FP32 score reads in selector and read-only SCAN arms."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import tvm_ffi
from flashinfer.experimental.sm120_dsa_indexer import _api
from measure import Arguments, EXACT, FINALIZE, ROWS, SAMPLE, SCAN, TAU, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--e1", type=Path, default=Path(__file__).resolve().parents[1] / "shared-baseline")
    opt = parser.parse_args()
    sys.path.insert(0, str(opt.e1.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sm120/kernels/csa"))
    from batch import Batch, digest
    from sweep import SEED

    point = json.loads(opt.point.read_text())
    assert (point["batch"], point["length"]) == (1, 512 * 1024)
    case = Batch(1, 512 * 1024, SEED, 1024, compact=True)
    _, weights = case.prepare()
    case.select(weights)
    expected = case.ids.clone()
    assert digest(expected) == point["correctness"][0]["ids_sha256"]
    capture = Arguments()
    with patch.object(_api, "_module", return_value=capture):
        case.select(weights)
    a = capture.args
    mods = {role: tvm_ffi.load_module(str((opt.build / role / "sm120_dsa_indexer.so").resolve()))
            for role in ("stock", "dump", "paced_read", "paced_selector")}
    dense = torch.empty((case.nr, case.nkeys), device="cuda")
    checksum = torch.zeros((4, 170, 64), device="cuda", dtype=torch.int64)

    def run(role, stages, ns=0):
        mod = mods[role]
        mod.configure(stages, 0, case.nkeys, checksum.data_ptr(), dense.data_ptr(), 0, 0, False, ns)
        mod.run(*a)

    run("stock", ROWS | SAMPLE | TAU)
    run("dump", SCAN)
    sweep = {}
    for ns in (0, 128, 256, 384, 512, 640, 768, 1024, 1536, 2048, 3072):
        graphs = {}
        for role in ("paced_selector", "paced_read"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run(role, SCAN, ns)
            graphs[role] = graph
        sweep[ns] = measure(graphs, lambda role: a[14].zero_(), 13)
        # Replay with the same release deadline, then permit the original
        # finalizer to consume the resulting candidates and verify every ID.
        a[14].zero_()
        a[20].fill_(-2)
        run("paced_selector", SCAN, ns)
        run("stock", FINALIZE | EXACT)
        assert int(a[19][0]) == 0 and torch.equal(a[20], expected)
    result = dict(point=opt.point.stem, sweep=sweep, ids_sha256=digest(expected),
                  scan_score_sum=int(checksum[1].sum()), rows=case.nr,
                  scores=int((a[12]-a[11]).sum()))
    opt.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
