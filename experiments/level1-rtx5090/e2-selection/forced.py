"""Force one missed threshold to exercise the stock exact-rescan path on B1/512K."""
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
            for role in ("stock", "stock_sink", "bypass", "dump", "read")}
    dense = torch.empty((case.nr, case.nkeys), device="cuda")
    checksum = torch.zeros((4, 170, 64), device="cuda", dtype=torch.int64)

    def run(role, stages):
        mod = mods[role]
        mod.configure(stages, 0, case.nkeys, checksum.data_ptr(), dense.data_ptr(), 0, 0, False, 0)
        mod.run(*a)

    row = case.nr - 1
    run("stock", ROWS | SAMPLE | TAU)
    original_tau = float(a[13][row])
    run("dump", SCAN)
    run("stock", SCAN | FINALIZE | EXACT)
    assert int(a[19][0]) == 0
    run("stock", SAMPLE | TAU)
    a[13][row] = float("inf")
    run("stock", SCAN | FINALIZE)
    assert int(a[19][0]) == 1 and int(a[18][0, 0]) == row
    before = a[23][row].clone()
    run("stock", EXACT)
    assert torch.equal(a[20], expected)
    after = a[23][row].clone()
    passes = 4 + 3 * int(after[5] != 0)
    visible = int(a[12][row] - a[11][row])
    words = int((dense[row, :visible].view(torch.int32).long() & 0xffffffff).sum())
    expected_sum = words * passes

    def prepare(role):
        a[19][0] = 1
        a[19][1] = 0
        a[18][0, 0] = row
        a[14][row] = 0
        a[16][row, :2048] = 0
        a[23][row] = before if role in ("stock", "stock_sink") else after

    graphs = {}
    for role in ("stock", "stock_sink", "bypass", "read"):
        prepare(role)
        a[20][row].fill_(-2)
        checksum.zero_()
        run(role, EXACT)
        if role in ("stock", "stock_sink"):
            assert torch.equal(a[20], expected)
        if role != "stock":
            assert int(checksum[2].sum()) == expected_sum
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(role, EXACT)
        graphs[role] = graph
    samples = measure(graphs, prepare, 13)
    result = dict(shape=opt.point.stem, row=row, stock_tau=original_tau, override_tau="+infinity",
                  natural_fallback_count=0, forced_fallback_count=1, need_id_passes=bool(after[5]),
                  score_passes=passes, visible=visible, additional_visible_scores=visible*passes,
                  additional_tile_lanes=((visible+127)//128)*128*passes,
                  rescan_score_word_sum=expected_sum, expected_ids_sha256=digest(expected), exact_us=samples)
    opt.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
