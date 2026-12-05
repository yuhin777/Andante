"""Generate seeded, causal attention inputs and untimed native prefix references on RTX 5080."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import torch
import triton


FIRST = 131072 - 1024


def load_e1(directory):
    # E1 imports FlashInfer for full-path methods. Trap those methods so this
    # generator runs with just PyTorch/Triton and cannot launch a full graph.
    def unavailable(*args, **kwargs):
        raise RuntimeError("The fixture generator only runs the isolated prefix")

    for name in ("flashinfer", "flashinfer.dsa_indexer", "flashinfer.mla"):
        module = ModuleType(name)
        sys.modules[name] = module
    sys.modules["flashinfer.dsa_indexer"].dsa_indexer_det_topk = unavailable
    sys.modules["flashinfer.mla"].trtllm_batch_decode_sparse_mla_dsv4 = unavailable
    sys.path.insert(0, str(directory.resolve()))
    import batch
    return batch


def winners(ref, q, keys, weights):
    rows = q.shape[0]
    # E1 dequantizes FP4 operands into FP64, performs exact dot products, then
    # mirrors the FP32 SM120 head reduction. Higher ID wins equal-score ties.
    result = []
    for start in range(0, rows, 4):
        end = min(start + 4, rows)
        dots = (q[start:end] @ keys.T).clamp_min_(0)
        assert torch.equal(dots, dots.float().double())
        score = ref.ordered_head_scores(dots, weights[start:end])
        for i, row in enumerate(range(start, end)):
            visible = (FIRST + row + 1) // 4
            order = score[i, :visible].flip((0,)).argsort(descending=True, stable=True)
            result.append((visible - 1 - order[:512]).sort().values.int())
    ids = torch.stack(result)
    assert len(torch.unique(ids, dim=0)) == rows
    return ids


def write_tensor(directory, name, value):
    data = value.detach().contiguous().view(torch.uint8).cpu().numpy()
    data.tofile(directory / (name + ".bin"))
    return dict(shape=list(value.shape), dtype=str(value.dtype), bytes=data.nbytes,
                sha256=hashlib.sha256(data).hexdigest())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e1", type=Path, help="Path to E1 fixture directory")
    parser.add_argument("untimed_app", type=Path, help="Path to untimed attention_reference executable")
    parser.add_argument("output", type=Path, help="New directory for generated prefix capture")
    parser.add_argument("--seed", type=int, default=482917)
    parser.add_argument("--rows", type=int, nargs=2, default=(42, 43), metavar=("LOW", "HIGH"))
    args = parser.parse_args()
    low, rows = args.rows
    if not 1 <= low < rows <= 1024:
        parser.error("Expected 1 <= LOW < HIGH <= 1024")
    prep_rows = ((rows + 3) // 4) * 4
    batch = load_e1(args.e1)
    ref = batch.ref
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5080"
    out = args.output.resolve()
    out.mkdir()
    case = batch.Batch(1, 131072, args.seed, 1024, compact=True)
    fingerprints = case.fixture_fingerprints()
    prep = case.prep
    # Draw the full original weights/hidden stream and preserve previous-group
    # context, then project only complete compression groups covering the prefix.
    prep.hidden = prep.hidden[:prep_rows]
    prep.rows = prep.tokens = prep_rows
    prep.rope = tuple(t[:prep_rows] for t in prep.rope)
    prep.group_rope = tuple(t[:prep_rows // 4] for t in prep.group_rope)
    query, local, extra, index_q, index_k, weights = prep.run()
    batch.pack_index[(rows * 64,)](index_q, case.q_index, case.qs, rows * 64, rows * 64, 0)
    batch.pack_index[(prep_rows // 4,)](index_k, case.k, case.ks, prep_rows // 4,
                                         case.nkeys, FIRST // 4)
    for data, table, pool, first, n in zip(
        (local, extra), case.tables, case.pools, (FIRST, FIRST // 4), (prep_rows, prep_rows // 4)
    ):
        batch.append_cache[(n,)](data, table, pool, n, table.shape[1], first)
    key = ref.dequant_index(case.k, case.ks)
    q_index = ref.dequant_index(case.q_index[:rows], case.qs[:rows])
    ids = winners(ref, q_index, key, weights)
    ref.count_ids[(rows,)](ids, case.counts, 512)
    mp, ep = case.tables
    batch.map_batch[(rows,)](ids, case.counts, mp, ep, case.local, case.extra, case.lens,
                             1024, FIRST, mp.shape[1], ep.shape[1])
    trace = ref.verify_map(ids, case.counts[:rows], mp[0], ep[0], case.local[:rows],
                           case.extra[:rows], case.lens[:rows], FIRST)
    assert torch.all(case.counts[:rows] == 512) and torch.all(case.lens[:rows] == 128)
    tensors = dict(query=query[:rows], pool_main=case.pools[0], pool_extra=case.pools[1],
                   local=case.local[:rows], extra=case.extra[:rows], lens=case.lens[:rows],
                   counts=case.counts[:rows], sink=prep.sink, ids=ids, table_main=mp,
                   table_extra=ep)
    manifest = dict(seed=args.seed, shape=dict(batch=1, length=131072, rows=1024, prefix=rows),
                    first=FIRST, main_start=case.main_start, e1_fixture_sha256=fingerprints,
                    torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                    tensors={k: write_tensor(out, k, v) for k, v in tensors.items()})
    cuda_lib = os.path.join(os.environ.get("CUDA_INSTALL_PATH", "/usr/local/cuda-13.2"), "lib64")
    ld_path = f"{cuda_lib}:{os.environ['LD_LIBRARY_PATH']}" if os.environ.get("LD_LIBRARY_PATH") else cuda_lib
    env = {**os.environ, "LD_LIBRARY_PATH": ld_path}
    for prefix in args.rows:
        directory = out / f"ref-q{prefix}"
        directory.mkdir()
        subprocess.run([args.untimed_app.resolve(), out, str(prefix)], cwd=directory, env=env,
                       check=True, timeout=600)
    for name, stride in (("bf16", 64 * 512 * 2), ("lse", 64 * 4)):
        reference = (out / f"ref-q{rows}" / f"{name}.bin").read_bytes()
        assert len(reference) == rows * stride
        assert (out / f"ref-q{low}" / f"{name}.bin").read_bytes() == reference[:low * stride]
    assert np.isfinite(np.fromfile(out / f"ref-q{rows}/lse.bin", dtype="<f4")).all()
    data = np.fromfile(out / f"ref-q{rows}/bf16.bin", dtype="<u2").reshape(rows, 1, 64, 512)
    actual = torch.from_numpy(data).to("cuda").view(torch.bfloat16)
    for data, history, first, start in zip((local, extra), case.history,
                                           (FIRST, FIRST // 4), (case.main_start, 0)):
        history[0][first - start:first - start + data.shape[1]].copy_(batch.rounded_cache(data[0]))
    dense = ref.attention_oracle(query[:rows], case.history[0][0].cuda(),
                                 case.history[1][0].cuda(), trace, actual, prep.sink,
                                 fp8_weight_check=True, main_start=case.main_start)
    manifest["dense_oracle"] = dense
    manifest["tensors"]["out"] = write_tensor(out, "out", actual)
    manifest["native_references"] = {
        f"q{prefix}": {name: hashlib.sha256((out / f"ref-q{prefix}" / f"{name}.bin").read_bytes()).hexdigest()
                       for name in ("bf16", "lse")}
        for prefix in args.rows
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dense), flush=True)


if __name__ == "__main__":
    main()
