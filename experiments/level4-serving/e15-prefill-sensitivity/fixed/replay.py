"""Run one point in a private LLMServingSim process. See sweep.py --help."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

from h200 import MODELS, SUFFIX
from workload import BLOCK, EP, PP, TURNS, Case


def cluster(model, tp):
    # One scheduler fills a synchronous global microbatch. The network axes
    # below split the eight lanes of each stage into attention TP and DP.
    instance = {
        "model_name": model,
        "hardware": "H200_SXM",
        "num_npus": PP * EP,
        "tp_size": EP,
        "pp_size": PP,
        "ep_size": EP,
        "pd_type": None,
        "cudagraph": {"mode": "NONE"},
        "npu_mem": {
            "mem_size": 141,
            "mem_bw": 4800,
            "mem_latency": 0,
            "mem_util": 0.90,
        },
    }
    axes = 2 if tp > 1 else 1
    return {
        "num_nodes": 1,
        "link_bw": [419] * axes + [40],
        "link_latency": [1400] * axes + [5500],
        "nodes": [
            {
                "num_instances": 1,
                "cpu_mem": {"mem_size": 512, "mem_bw": 128, "mem_latency": 0},
                "instances": [instance],
            }
        ],
    }


def trace_data(job, case, trace, dest):
    """Apply LLMServingSim's layer cuts to matched pipeline sends and receives."""
    rows = job["rows"]
    rows[0][3] = str(4 * case.local_b * SUFFIX)
    rows[-1][7] = str(4 * case.local_b)
    cuts = trace._pp_stage_boundaries(job["starts"], PP)
    for cut in cuts:
        rows[cut - 1][7] = rows[cut][3] = str(job["transfers"][str(cut)])
    header = (
        f"COLOCATED\t\tmodel_parallel_NPU_group: {PP}\t\tpp_stage_boundaries: "
        + ",".join(map(str, cuts))
    )
    return trace.TraceData(header, rows, str(dest / "trace.txt"))


def simulate(dest):
    from serving import __main__ as serving
    from serving.core import config_builder, scheduler
    from serving.core import trace_generator as trace
    from serving.core.kv_cache_manager import request_block_hashes
    from serving.core.memory_model import MemoryModel
    from serving.core.request import Request

    job = json.loads((dest / "job.json").read_text())
    case = Case(**job["case"])
    model = MODELS[case.key][0]
    turns = 1 if case.mode == "probe" else TURNS
    clients, m = case.clients, case.microbatch
    prefix = case.length - SUFFIX
    budget = SUFFIX * m
    config_builder._compute_network_dims = lambda instances: (
        [case.tp, case.dp, PP] if case.tp > 1 else [case.dp, PP]
    )
    config = dest / "cluster.json"
    config.write_text(json.dumps(cluster(model, case.tp)))
    dataset = dest / "sessions.jsonl"
    requests = [
        {"input_toks": case.length, "output_toks": 1, "tool_duration_ns": 0}
    ] * turns
    with dataset.open("w") as f:
        for i in range(clients):
            print(
                json.dumps(
                    {
                        "session_id": f"stream{i}",
                        "arrival_time_ns": 0,
                        "sub_requests": requests,
                    }
                ),
                file=f,
            )

    class StageMemory(MemoryModel):
        def get_weight(self):
            return job["reserve"]

        def get_kv(self, seq):
            return seq * job["stride"]

    class WarmScheduler(scheduler.Scheduler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if (
                not self.enable_prefix_caching
                or self.memory.npu_pool.num_blocks * BLOCK < clients * case.length
            ):
                raise ValueError("Insufficient resident prefix capacity")
            # Populate the real prefix cache once. Free the references, keeping
            # the reusable blocks in the pool for the timed turns.
            self.prefixes = []
            for slot in range(clients):
                warm = Request(
                    -slot - 1, model, prefix, prefix + 1, 0, 0, [slot + 11] * prefix, []
                )
                self.prefixes.append(tuple(request_block_hashes(warm, BLOCK)))
                if self.kv.allocate_slots(warm, prefix) is None:
                    raise ValueError("Failed to preload prefix")
                self.kv.free(warm)
            if (
                len({h for hashes in self.prefixes for h in hashes})
                != clients * prefix // BLOCK
            ):
                raise ValueError("Private prefixes overlap")

        def add_request(self, req, is_init=True):
            super().add_request(req, is_init)
            request = next(r for r in self.waiting if r.id == req[0])
            slot, turn = divmod(request.id, turns)
            hashes = list(self.prefixes[slot])
            suffix = (200 + turn,) * BLOCK
            for _ in range(SUFFIX // BLOCK):
                hashes.append(hash((hashes[-1], suffix)))
            if turn == 0:
                test = Request(
                    -1,
                    model,
                    case.length,
                    case.length + 1,
                    0,
                    0,
                    [slot + 11] * prefix + [200] * SUFFIX,
                    [],
                )
                if request_block_hashes(test, BLOCK) != hashes:
                    raise ValueError("LLMServingSim block hash changed")
            request.block_hashes = hashes

    data = trace_data(job, case, trace, dest)
    trace.write_trace(data)
    seen, batches = set(), []

    def generate(batch, hardware, group, pp, *args, inputs_root, **kwargs):
        if (
            (hardware, group, pp, batch.model) != ("H200_SXM", EP, PP, model)
            or batch.num_prefill != m
            or batch.total_len != budget
            or batch.num_decode
            or batch.load
            or batch.evict
            or batch.prefill_q_list != [SUFFIX] * m
            or batch.prefill_k_list != [prefix] * m
        ):
            raise ValueError("Unexpected prefill shape or cache movement")
        ids = [r.id for r in batch.requests]
        clients_in_batch = {rid // turns for rid in ids}
        owners = Counter(i % case.dp for i in clients_in_batch)
        if len(clients_in_batch) != m or set(owners.values()) != {case.local_b}:
            raise ValueError("Unbalanced or duplicate clients")
        for r in batch.requests:
            if (
                (r.npu_cache_hit, r.prefix_cache_hit, r.num_computed_tokens)
                != (prefix, prefix, case.length)
                or r.id in seen
                or r.num_preemptions
            ):
                raise ValueError("Cache miss, repeated request or preemption")
            seen.add(r.id)
        batches.append(ids)
        filename = os.path.join(
            inputs_root,
            "trace",
            hardware,
            model,
            f"instance0_batch{batch.batch_id}.txt",
        )
        return trace.TraceData(data.header_line, data.rows, filename)

    scheduler.MemoryModel = StageMemory
    serving.Scheduler = WarmScheduler
    serving.generate_trace = generate
    sys.argv = [
        "serving",
        "--cluster-config",
        os.path.relpath(config),
        "--dataset",
        os.path.relpath(dataset),
        "--output",
        str(dest / "sim.csv"),
        "--block-size",
        str(BLOCK),
        "--max-num-seqs",
        str(clients),
        "--max-num-batched-tokens",
        str(budget),
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--num-reqs",
        str(clients),
        "--log-level",
        "WARNING",
    ]
    serving.main()
    if seen != set(range(turns * clients)):
        raise ValueError("Incomplete request stream")
    (dest / "batches.json").write_text(json.dumps(batches))


if __name__ == "__main__":
    simulate(Path(sys.argv[1]).resolve())
