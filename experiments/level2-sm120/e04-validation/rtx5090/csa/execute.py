"""Execute a complete unmarked CSA graph and save only functional observations."""

import argparse
import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch


def inspect_chunks(case, weights):
    """Re-run aligned groups of requests to read scratch before its next reuse."""
    from flashinfer.experimental.sm120_dsa_indexer import _api

    module = _api._module()
    observations = []
    # The stock binding reuses the same fallback buffer across 4096-row chunks.
    # The request stride is a multiple of the Key tile, so rebasing by a chunk
    # preserves all tile origins. Compare every resulting ID with the full graph.
    stride = 4096 // case.rows if case.nkeys > 3 * 16384 else case.batch
    for b in range(0, case.batch, stride):
        rows = slice(b * case.rows, (b + stride) * case.rows)
        keys = slice(b * case.nkeys, (b + stride) * case.nkeys)
        part = copy.copy(case)
        part.batch, part.nr = stride, stride * case.rows
        part.q_index, part.qs = case.q_index[rows], case.qs[rows]
        part.k, part.ks = case.k[keys], case.ks[keys]
        part.qb, part.kb = case.qb[:stride + 1], case.kb[:stride + 1]
        part.offset = case.offset[b:b + stride]
        part.ids = torch.full_like(case.ids[rows], -2)
        with patch.object(_api, "_module") as loader:
            loader.return_value.run.side_effect = module.run
            part.select(weights[rows])
            call = loader.return_value.run
            call.assert_called_once()
            args = call.call_args.args
        if not torch.equal(part.ids, case.ids[rows]):
            raise ValueError(f"Rebased chunk changed selection at request {b}")
        starts, ends = args[11:13]
        long, pdl = args[31:33]
        count = sample = 0
        if long:
            count, overflow = args[19][:2].tolist()
            if not 0 <= count <= part.nr or overflow:
                raise ValueError("Invalid EXACT queue")
            sample = int(args[24].sum())
        observations.append(dict(first_row=rows.start, rows=part.nr, pdl=pdl,
                                 useful_scores=int((ends - starts).sum()),
                                 sample_tile_lanes=sample, fallback_rows=count))
    return observations


def check_outputs(case):
    for b in range(case.batch):
        rows = slice(b * case.rows, (b + 1) * case.rows)
        ids = case.ids[rows]
        end = case.first + torch.arange(1, case.rows + 1, device=ids.device)[:, None]
        if not (torch.all(case.counts[rows] == 512) and torch.all(case.lens[rows] == 128)
                and torch.all(ids[:, 0] >= 0) and torch.all(ids[:, -1:] < end // 4)
                and torch.all(ids[:, 1:] > ids[:, :-1]) and torch.isfinite(case.out[rows]).all()):
            raise ValueError(f"Incomplete or invalid output at request {b}")
        local = end - 128 + torch.arange(128, device=ids.device)
        for table, logical, actual in ((case.tables[0][b], local, case.local[rows]),
                                       (case.tables[1][b], ids, case.extra[rows])):
            page = table[(logical // 64).long()]
            if torch.any(page < 0) or not torch.equal(page * 64 + logical % 64, actual):
                raise ValueError(f"Page translation failed at request {b}")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True, help="E1 shared-baseline directory")
    p.add_argument("--length-k", type=int, choices=(128, 256, 512), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.baseline.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "sm120/kernels/csa"))
    from batch import Batch, digest
    import reference
    from sweep import capture

    torch.backends.cuda.matmul.allow_tf32 = False
    env = reference.metadata()
    if env["gpu"] != "NVIDIA GeForce RTX 5090" or env["sms"] != 170:
        raise ValueError("Expected a full RTX 5090")
    case = Batch(32, args.length_k * 1024, 713, rows=1024, compact=True)
    fixture = case.fixture_fingerprints()
    case.full()
    torch.cuda.synchronize()
    graph, _ = capture(case, marked=False)
    for tensor in (case.ids, case.extra, case.local, case.counts, case.lens):
        tensor.fill_(-2)
    case.out.fill_(float("nan"))
    graph.replay()
    check_outputs(case)
    hashes = {key: [digest(x) for x in tensor.chunk(case.batch)]
              for key, tensor in (("ids_sha256", case.ids), ("slots_sha256", case.extra),
                                  ("output_sha256", case.out))}
    identity = dict(batch=case.batch, length=case.length, rows_per_request=case.rows, seed=713,
                    gpu=env["gpu"], sms=env["sms"], flashinfer_revision=env["flashinfer_revision"],
                    fixture_sha256=fixture, replay_hashes=hashes)
    del graph
    _, weights = case.prepare()
    record = dict(identity=identity, chunks=inspect_chunks(case, weights))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
