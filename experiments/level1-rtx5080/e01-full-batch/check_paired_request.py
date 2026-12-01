"""Compare request zero across batch sizes with the same seeded inputs."""

import argparse
import gc
import json
from pathlib import Path

import torch

from batch import Batch, digest
from sweep import CONTEXT_K, SEED


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    records = {}
    for k in CONTEXT_K:
        samples = []
        for batch in (1, 32):
            case = Batch(batch, k * 1024, SEED, compact=True)
            fixture = case.fixture_fingerprints()
            query, weights = case.prepare()
            case.select(weights)
            case.count_and_map()
            case.attend(query)
            samples.append((fixture, case.ids[:128].cpu(), case.out[:128].cpu(),
                            digest(case.q_index[:128], case.qs[:128])))
            del query, weights, case
            gc.collect()
            torch.cuda.empty_cache()
        (f1, ids1, out1, iq1), (f32, ids32, out32, iq32) = samples
        assert f1 == f32
        # Compare the actual logical winner sets; an insertion can shift many
        # columns of the ascending output without replacing that many winners.
        overlap = [len(set(a).intersection(b)) for a, b in zip(ids1.tolist(), ids32.tolist(), strict=True)]
        assert all(n >= 0 for n in overlap)
        delta = out32.float() - out1.float()
        records[f"h{k}k"] = dict(
            fixture_sha256=f1, rows=len(overlap), ids_per_row=ids1.shape[1],
            common_ids=sum(overlap), min_common_ids_per_row=min(overlap),
            output_relative_rms=(delta.norm() / out1.float().norm()).item(),
            output_max_abs=delta.abs().max().item(),
            b1=dict(ids_sha256=digest(ids1), output_sha256=digest(out1), index_query_sha256=iq1),
            b32=dict(ids_sha256=digest(ids32), output_sha256=digest(out32), index_query_sha256=iq32),
        )
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
