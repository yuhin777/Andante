"""Export an untimed, validated SM120 MSA capture bundle from control-minimax-msa/measure.py."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent
if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))

import _export  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history-k",
        type=int,
        required=True,
        help="Total KV history in 1024-token units (>= 3 so visible[0] >= 16)",
    )
    parser.add_argument(
        "--endpoint",
        choices=("index_to_output", "consumer_only", "complete"),
        default="index_to_output",
        help="Captured endpoint boundary from model/sm120/endpoints.json",
    )
    parser.add_argument("--output", type=Path, required=True, help="New output bundle directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Output directory must not already exist: {args.output}")
    if args.history_k < 3:
        raise ValueError(
            f"--history-k must be >= 3 so visible[0] >= 16 for measure.validate(), got {args.history_k}"
        )

    repo_root = _export.ensure_repo_on_path()
    wspec, _, executed_stages = _export.resolve_endpoint("msa", args.endpoint)

    msa_dir = repo_root / "experiments" / "level1-rtx5090" / "control-minimax-msa"
    if str(msa_dir) not in sys.path:
        sys.path.insert(0, str(msa_dir))

    import torch
    from flashinfer.msa_ops import msa_proxy_score_fp4, msa_sparse_attention, msa_topk_select
    from measure import packed_index, validate

    n, h, nq, hq, hkv = args.history_k * 1024, 128, 1024, 64, 4
    block_tokens = 128
    top_k = 16
    force_begin = 0
    force_end = 1
    elem_bytes = 2
    seed = 801

    with torch.inference_mode():
        torch.backends.cuda.matmul.allow_tf32 = False
        g = torch.Generator(device="cuda").manual_seed(seed)
        q, k, v = [
            torch.randn(shape, generator=g, device="cuda", dtype=torch.bfloat16) / 3
            for shape in ((nq, hq, h), (n, hkv, h), (n, hkv, h))
        ]
        iq, qs, qr = packed_index(nq, hkv, g)
        ik, ks, kr = packed_index(n, hkv, g)
        cq, ck = [torch.tensor([0, z], device="cuda", dtype=torch.int32) for z in (nq, n)]
        visible = (torch.arange(n - nq, n, device="cuda", dtype=torch.int32) // block_tokens) + 1

        def run_score():
            return msa_proxy_score_fp4(
                iq, ik, qs, ks, 1.0, 1.0, cq, ck,
                causal=True, max_seqlen_q=nq, max_k_tiles=n // block_tokens,
            )

        def run_select(scores_t):
            return msa_topk_select(
                scores_t, top_k, num_valid_pages=visible, force_end_blocks=force_end
            )

        def run_layout(ids_t):
            return ids_t.permute(1, 0, 2).contiguous()

        def run_attend(q2k_t):
            return msa_sparse_attention(
                q, k, v, q2k_t, cq, ck, causal=True, softmax_scale=1 / math.sqrt(h)
            )

        eager_scores = run_score()
        eager_ids = run_select(eager_scores)
        eager_q2k = run_layout(eager_ids)
        eager_out = run_attend(eager_q2k)
        torch.cuda.synchronize()
        validate(eager_scores, eager_ids, eager_out, qr, kr, q, k, v, n)

        ref_scores = eager_scores.clone()
        ref_ids = eager_ids.clone()
        ref_q2k = eager_q2k.clone()
        ref_out = eager_out.clone()

        graph = torch.cuda.CUDAGraph()
        if args.endpoint == "index_to_output":
            for _ in range(4):
                _ws = run_score()
                _wi = run_select(_ws)
                _wq = run_layout(_wi)
                _wo = run_attend(_wq)
            del _ws, _wi, _wq, _wo
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                g_scores = run_score()
                g_ids = run_select(g_scores)
                g_q2k = run_layout(g_ids)
                g_out = run_attend(g_q2k)
            g_scores.fill_(float("nan"))
            g_ids.fill_(-2)
            g_q2k.fill_(-2)
            g_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            _export.assert_bitwise_equal(g_scores, ref_scores, "scores")
            _export.assert_bitwise_equal(g_ids, ref_ids, "ids")
            _export.assert_bitwise_equal(g_q2k, ref_q2k, "q2k")
            _export.assert_bitwise_equal(g_out, ref_out, "out")
            scores, ids, q2k, out = g_scores, g_ids, g_q2k, g_out
        else:
            for _ in range(4):
                _wo = run_attend(ref_q2k)
            del _wo
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                g_out = run_attend(ref_q2k)
            g_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            _export.assert_bitwise_equal(g_out, ref_out, "out")
            scores, ids, q2k, out = ref_scores, ref_ids, ref_q2k, g_out

        assert visible.dtype == torch.int32 and visible.shape == (nq,)
        assert scores.dtype == torch.float32 and scores.shape == (hkv, math.ceil(n / block_tokens), nq)
        assert ids.dtype == torch.int32 and ids.shape == (nq, hkv, top_k)
        assert q2k.dtype == torch.int32 and q2k.shape == (hkv, nq, top_k)
        assert out.dtype == torch.bfloat16 and out.shape == (nq, hq, h)

        captured = {
            "visible": (visible, "count"),
            "ids": (ids, "kv_block"),
            "q2k": (q2k, "kv_block"),
            "scores": (scores, "score"),
            "out": (out, "value"),
        }
        stages, arrays, kernels = _export.build_stages_and_arrays(executed_stages, captured)
        backend = {
            "name": "flashinfer",
            "revision": _export.flashinfer_revision(),
            "kernels": kernels,
            "union_export": "not exported: native builder output order not yet inspected on the pinned backend",
        }
        source = _export.git_source_info(wspec["driver"])
        device = _export.collect_device_info()
        case_meta = {
            "queries": nq,
            "history": n,
        }
        layout_meta = {
            "block_tokens": block_tokens,
            "top_k": top_k,
            "force_begin": force_begin,
            "force_end": force_end,
            "q_heads": hq,
            "kv_heads": hkv,
            "head_dim": h,
            "elem_bytes": elem_bytes,
            "kv_layout": "flat",
        }
        _export.write_capture_bundle(
            args.output,
            workload="msa",
            endpoint=args.endpoint,
            backend=backend,
            source=source,
            device=device,
            case=case_meta,
            layout=layout_meta,
            stages=stages,
            arrays=arrays,
        )


if __name__ == "__main__":
    main()
