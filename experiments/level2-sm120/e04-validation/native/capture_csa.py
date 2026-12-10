"""Export an untimed, validated SM120 CSA capture bundle from shared-baseline/batch.py."""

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
    parser.add_argument("--batch", type=int, required=True, help="Number of requests in the batch")
    parser.add_argument("--rows", type=int, default=128, help="New query tokens per request")
    length_group = parser.add_mutually_exclusive_group(required=True)
    length_group.add_argument(
        "--history",
        "--length",
        dest="length",
        type=int,
        help="Total sequence length in tokens (first + rows), matching Batch(length=...)",
    )
    length_group.add_argument(
        "--length-k",
        type=int,
        help="Total sequence length in 1024-token units, matching sweep.py",
    )
    length_group.add_argument(
        "--first",
        type=int,
        help="Cached raw tokens before the new rows (length = first + rows)",
    )
    parser.add_argument(
        "--endpoint",
        choices=("complete", "index_to_output", "consumer_only"),
        default="index_to_output",
        help="Captured endpoint boundary from model/sm120/endpoints.json",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use compact main KV allocation starting at the sliding-window page",
    )
    parser.add_argument("--seed", type=int, default=713, help="Fixture PRNG seed")
    parser.add_argument(
        "--no-out",
        action="store_true",
        help="Omit optional out tensor from the exported bundle after full validation and replay checks",
    )
    parser.add_argument("--output", type=Path, required=True, help="New output bundle directory")
    return parser.parse_args(argv)


def resolve_length(args: argparse.Namespace) -> int:
    if args.length is not None:
        return args.length
    if args.length_k is not None:
        return args.length_k * 1024
    return args.first + args.rows


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Output directory must not already exist: {args.output}")
    length = resolve_length(args)
    first = length - args.rows
    if args.batch <= 0:
        raise ValueError(f"--batch must be positive, got {args.batch}")
    if args.rows < 4 or args.rows % 4 != 0:
        raise ValueError(f"--rows must be a positive multiple of 4, got {args.rows}")
    if first < 4 or first % 4 != 0:
        raise ValueError(f"first = length - rows must be >= 4 and divisible by 4, got {first}")

    repo_root = _export.ensure_repo_on_path()
    wspec, _, executed_stages = _export.resolve_endpoint("csa", args.endpoint)

    baseline_dir = repo_root / "experiments" / "level1-rtx5090" / "shared-baseline"
    if str(baseline_dir) not in sys.path:
        sys.path.insert(0, str(baseline_dir))

    import torch
    from batch import Batch, digest
    import reference as ref

    ratio = 4
    slot_bytes = 576
    scale_bytes = 8

    with torch.inference_mode():
        torch.backends.cuda.matmul.allow_tf32 = False
        env = ref.metadata()
        case = Batch(args.batch, length, args.seed, rows=args.rows, compact=args.compact)

        assert ref.PAGE == 64, f"Expected ref.PAGE=64, got {ref.PAGE}"
        assert ref.WINDOW == 128, f"Expected ref.WINDOW=128, got {ref.WINDOW}"
        assert ref.TOPK == 512, f"Expected ref.TOPK=512, got {ref.TOPK}"
        assert ref.HEADS == 64, f"Expected ref.HEADS=64, got {ref.HEADS}"
        assert case.nkeys == case.length // ratio
        assert case.tables[0].shape == (args.batch, math.ceil(length / ref.PAGE))
        assert case.tables[1].shape == (args.batch, math.ceil(case.nkeys / ref.PAGE))
        assert case.pools[0].shape[2:] == (ref.PAGE, slot_bytes + scale_bytes)
        assert case.pools[1].shape[2:] == (ref.PAGE, slot_bytes + scale_bytes)

        table_main_before = case.tables[0].clone()
        table_extra_before = case.tables[1].clone()

        # Run the full untimed functional oracle checks before capturing the timed graph.
        correctness = case.validate()
        expected_counts_sha = _export.tensor_sha256(case.counts)
        expected_local_sha = _export.tensor_sha256(case.local)
        expected_lens_sha = _export.tensor_sha256(case.lens)

        graph = torch.cuda.CUDAGraph()
        if args.endpoint == "complete":
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                case.full()
            poison_int = (case.ids, case.counts, case.local, case.extra, case.lens)
        elif args.endpoint == "index_to_output":
            q, weights = case.prepare()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                case.select(weights)
                case.count_and_map()
                case.attend(q)
            poison_int = (case.ids, case.counts, case.local, case.extra, case.lens)
        else:
            q, _ = case.prepare()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                case.attend(q)
            poison_int = ()

        for tensor in poison_int:
            tensor.fill_(-2)
        case.out.fill_(float("nan"))

        graph.replay()
        torch.cuda.synchronize()

        if not torch.equal(case.tables[0], table_main_before):
            raise AssertionError("table_main changed during graph execution")
        if not torch.equal(case.tables[1], table_extra_before):
            raise AssertionError("table_extra changed during graph execution")

        for field, tensor in (("ids_sha256", case.ids), ("slots_sha256", case.extra), ("output_sha256", case.out)):
            actual = [digest(part) for part in tensor.chunk(case.batch)]
            expected = [row[field] for row in correctness]
            if actual != expected:
                raise AssertionError(f"CUDA graph replay disagrees with validated {field}")
        if _export.tensor_sha256(case.counts) != expected_counts_sha:
            raise AssertionError("CUDA graph replay disagrees with validated counts")
        if _export.tensor_sha256(case.local) != expected_local_sha:
            raise AssertionError("CUDA graph replay disagrees with validated local")
        if _export.tensor_sha256(case.lens) != expected_lens_sha:
            raise AssertionError("CUDA graph replay disagrees with validated lens")

        # Batch.full() calls select(weights) without scores (scores=None), and Batch.validate()
        # discards its local verification scores tensor, so scores is omitted to match the timed graph.
        captured = {
            "table_main": (case.tables[0], "physical_page"),
            "table_extra": (case.tables[1], "physical_page"),
            "ids": (case.ids, "compressed_entry"),
            "counts": (case.counts, "count"),
            "local": (case.local, "physical_slot"),
            "extra": (case.extra, "physical_slot"),
            "lens": (case.lens, "count"),
        }
        if not args.no_out:
            captured["out"] = (case.out, "value")
        stages, arrays, kernels = _export.build_stages_and_arrays(executed_stages, captured)

        backend = {
            "name": "flashinfer",
            "revision": env["flashinfer_revision"],
            "kernels": kernels,
        }
        if args.no_out:
            backend["out_export"] = "omitted (--no-out)"
        source = _export.git_source_info(wspec["driver"])
        device = _export.collect_device_info()
        case_meta = {
            "batch": int(case.batch),
            "rows": int(case.rows),
            "first": int(case.first),
        }
        layout_meta = {
            "page_tokens": int(ref.PAGE),
            "window": int(ref.WINDOW),
            "top_k": int(ref.TOPK),
            "ratio": ratio,
            "slot_bytes": slot_bytes,
            "scale_bytes": scale_bytes,
        }
        _export.write_capture_bundle(
            args.output,
            workload="csa",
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
