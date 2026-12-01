"""Run one scheduled E15 replay from the root of a built LLMServingSim checkout."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

REVISION = "4c7f0ad9bf72dbcb216fcb901117447fe8faa44a"
MODEL = "deepseek-ai/DeepSeek-V3.2-Exp-16L64E"
EXAMPLE = "bench/examples/RTXPRO6000/DeepSeek-V3.2-Exp-16L64E"
FACTORS = (100, 105, 111, 118, 125)
TARGET = ("indexer", "indexer_glue", "attention")
HERE = Path(__file__).resolve().parent


def instrument(generate, factor, totals, method, components):
    def trace(batch, *args, **kwargs):
        data = generate(batch, *args, **kwargs)
        if batch.model != MODEL or batch.evict or batch.load:
            raise ValueError("Expected the resident single-GPU DSA workload")
        phase = "mixed" if batch.num_prefill and batch.num_decode else (
            "prefill" if batch.num_prefill else "decode")
        stats = totals[phase]
        stats["steps"] += 1
        stats["prefill_tokens"] += sum(batch.prefill_q_list)
        stats["decode_tokens"] += batch.num_decode
        for history, chunk in zip(batch.prefill_k_list, batch.prefill_q_list):
            if history + chunk > 2048:
                stats["prefill_chunks_past_topk"] += 1
        joint = pre = dec = {}
        if phase == "mixed" and method != "pure":
            from mixed import component_times
            joint, pre, dec = (component_times(batch, side) for side in ("mixed", "prefill", "decode"))
        target_names = []
        for i, row in enumerate(data.rows):
            if len(row) == 1:  # Single-rank expert group marker.
                continue
            name, duration = row[0], int(row[1])
            stats["component_ns"] += duration
            if name in TARGET:
                target_names.append(name)
                stats["dsa_ns"] += duration
                eligible = duration if phase == "prefill" else 0
                if joint:
                    if duration != joint[name]:
                        raise ValueError(f"{name}: reconstructed mixed lookup disagrees with trace")
                    p, d = pre[name], dec[name]
                    audit = components[name]
                    audit["rows"] += 1
                    audit["m_ns"] += duration
                    audit["p_ns"] += p
                    audit["d_ns"] += d
                    if duration < d:
                        audit["m_lt_d_rows"] += 1
                        audit["m_lt_d_ns"] += duration
                    if method == "marginal":
                        eligible = max(0, duration - d)
                    else:
                        eligible = (duration * p + (p + d) // 2) // (p + d)
                    audit["eligible_ns"] += eligible
                scaled = duration - eligible + (100 * eligible + factor // 2) // factor
                if not 0 <= duration - scaled <= eligible <= duration:
                    raise ValueError("Invalid component time")
                if joint:
                    components[name]["removed_ns"] += duration - scaled
                stats["eligible_ns"] += eligible
                stats["removed_ns"] += duration - scaled
                data.rows[i] = (name, str(scaled), *row[2:])
        if target_names != list(TARGET) * 16:
            raise ValueError("Expected the historical three DSA rows in each layer")
        return data
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", type=int, choices=(4096, 16384, 131072))
    parser.add_argument("factor", choices=("stock", *map(str, FACTORS)))
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--method", choices=("pure", "marginal", "proportional"), default="pure")
    parser.add_argument("--paws-arrivals", action="store_true")
    args = parser.parse_args()
    if args.paws_arrivals and args.length != 131072:
        parser.error("The PAWS arrival stream uses 128K prompts")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != REVISION:
        parser.error("Run from the pinned LLMServingSim checkout")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, os.getcwd())
    from serving import __main__ as serving
    totals = {phase: Counter() for phase in ("prefill", "mixed", "decode")}
    components = {name: Counter() for name in TARGET}
    if args.factor != "stock":
        if args.method != "pure":
            from mixed import record_dispatch_config
            record_dispatch_config(serving)
        serving.generate_trace = instrument(serving.generate_trace, int(args.factor), totals,
                                            args.method, components)
    requests = HERE / "inputs" / f"{args.length}.jsonl"
    if args.paws_arrivals:
        requests = HERE / "inputs" / "paws-128k.jsonl"
    raw = out / "sim.csv"
    sys.argv = ["serving", "--cluster-config", f"{EXAMPLE}/config.json",
                "--dataset", os.path.relpath(requests), "--output", str(raw),
                "--block-size", "64", "--max-num-seqs", "128", "--max-num-batched-tokens", "2048",
                "--enable-chunked-prefill", "--no-enable-prefix-caching",
                "--num-reqs", str(args.count), "--log-level", "WARNING"]
    serving.main()
    if args.factor != "stock":
        (out / "components.json").write_text(json.dumps(components, indent=2) + "\n")
        (out / "phases.json").write_text(json.dumps(totals, indent=2) + "\n")
    with raw.open() as source, (out / "requests.csv").open("w") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(["request_id", "arrival_ns", "first_token_ns", "end_ns", "output_tokens"])
        rows = sorted(csv.DictReader(source), key=lambda row: int(row["request id"]))
        expected = [json.loads(line) for line in requests.read_text().splitlines()][:args.count]
        if len(rows) != len(expected):
            raise ValueError("Incomplete request stream")
        for index, (row, request) in enumerate(zip(rows, expected)):
            arrival, end = int(row["arrival"]), int(row["end_time"])
            first = arrival + int(row["TTFT"])
            tokens = int(row["output"])
            if (int(row["request id"]), arrival, int(row["input"]), tokens) != (
                    index, request["arrival_time_ns"], request["input_toks"], request["output_toks"]):
                raise ValueError("Request identity or token count mismatch")
            if not arrival <= first <= end or (end - first) // (tokens - 1) != int(row["TPOT"]):
                raise ValueError("Inconsistent token timestamps")
            writer.writerow([index, arrival, first, end, tokens])


if __name__ == "__main__":
    main()
