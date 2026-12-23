"""Closed-loop cached prefill on four eight-rank H200 SXM pipeline stages."""

from dataclasses import dataclass
from math import ceil

from h200 import SUFFIX, interpolate

PP, EP, TURNS, BLOCK = 4, 8, 8, 256
GIB = 1 << 30
PACKED_KV, INDEX_K = 656, 132
TARGETS = {"index", "mla", "reuse_mla"}


@dataclass(frozen=True)
class Case:
    key: str
    length: int
    tp: int
    microbatch: int
    mode: str

    @property
    def dp(self):
        return EP // self.tp

    @property
    def local_b(self):
        return ceil(self.microbatch / self.dp)

    @property
    def clients(self):
        if self.mode == "probe":
            return max(16, self.microbatch)
        return 16 if self.mode == "low" else PP * self.microbatch

    @property
    def name(self):
        return f"{self.key}-l{self.length}-tp{self.tp}-m{self.microbatch}-{self.mode}"

    def memory(self, config):
        """Reserve the heaviest stage, scratch and a complete history gather."""
        layers = ceil(config["num_hidden_layers"] / PP)
        h = config["hidden_size"]
        width = config["moe_intermediate_size"]
        experts = 3 * h * width * (config["n_routed_experts"] // EP) * (1 + 4 / 128**2)
        shared = 6 * h * width / self.tp
        reserve = ceil(layers * (experts + shared + 0.75 * GIB) + 8 * GIB)
        stride = PACKED_KV + INDEX_K
        shards = self.tp if self.mode == "stripe" else 1
        if shards > 1:
            reserve += self.local_b * self.length * stride
        # The scheduler owns one global pool. Charge each DP group its share.
        per_token = ceil(layers * stride / (self.dp * shards))
        return reserve, per_token

    def plan(self, profile):
        """Build the native ledger in ns. Each tuple ends with its collective."""
        cfg = profile["config"][self.key]
        table = profile["times"][self.key]
        shape = f"{self.tp}-{self.local_b}"
        local = table["local"][shape]
        dsa = table["dsa"][f"{self.length}-{shape}"]
        experts = table["ep"][str(self.microbatch)]
        layers = cfg["num_hidden_layers"]
        kinds = cfg.get("indexer_types", ["full"] * layers)
        sources = cfg.get("kv_source_layers", list(range(layers)))
        reduce = "tp" if self.tp > 1 else ""
        rows = [("embedding", local["embedding"], "")]
        starts, transfers = [], {}
        for layer in range(layers):
            fresh = kinds[layer] == "full"
            starts.append(len(rows))
            # Mistral can reuse Top-K IDs or reference an earlier layer's KV.
            live_kv = {i for i in sources[layer:] if i < layer}
            extra = len(live_kv) * PACKED_KV + (0 if fresh else 4 * cfg["index_topk"])
            transfers[len(rows)] = (
                self.local_b * SUFFIX * (2 * cfg["hidden_size"] + extra)
            )
            rows.append(("residual_norms", local["residual_norms"], ""))
            prep = "prep" if fresh else "reuse_topk"
            if sources[layer] != layer:
                prep = "reuse_kv"
            rows.append((prep, dsa[prep], ""))
            if self.mode == "stripe":
                stride = PACKED_KV + (INDEX_K if fresh else 0)
                rows.extend([("cache_exchange", 0, f"kv{stride}")] * self.local_b)
            if fresh:
                rows.append(("index", dsa["index"], ""))
            rows.append(("mla" if fresh else "reuse_mla", dsa["mla"], ""))
            rows.append(("post", local["post"], reduce))
            if layer < cfg["first_k_dense_replace"]:
                rows.append(("dense", local["dense"], reduce))
            else:
                rows.extend(
                    [
                        ("shared", local["shared"], "gather"),
                        ("gate_dispatch", experts["gate_dispatch"], ""),
                        ("routed", experts["routed"], "scatter"),
                        ("merge", local["merge"], reduce),
                    ]
                )
        rows.append(("head", local["head"], ""))
        return rows, starts, transfers

    def communication(self, hidden, kind):
        """ASTRA-Sim operation with its axis mask and per-rank input bytes."""
        if kind.startswith("kv"):
            return "ALLGATHER:1,0,0", (self.length - SUFFIX) * int(kind[2:]) // self.tp
        dp_axis = "0,1,0" if self.tp > 1 else "1,0"
        return {
            "": ("NONE", 0),
            "tp": ("ALLREDUCE:1,0,0", hidden),
            "gather": ("ALLGATHER:" + dp_axis, hidden),
            "scatter": ("REDUCESCATTER:" + dp_axis, hidden * self.dp),
        }[kind]


def nccl_ns(profile, case, kind, size):
    history = kind.startswith("kv")
    count = case.tp if history or kind == "tp" else case.dp
    op = {"tp": "all_reduce", "scatter": "reduce_scatter"}.get(kind, "all_gather")
    curve = profile["nccl"][op][str(count)]["int8" if history else "half"]
    # NCCL tables use elements in the full buffer. ASTRA uses rank input bytes.
    byte_count = size * count if op == "all_gather" else size
    samples = {int(n) * (1 if history else 2): ms * 1e6 for n, ms in curve.items()}
    return round(interpolate(samples, byte_count))


def render(plan, hidden, operations, corrections, speedup):
    """Scale only DSA. Corrections add measured NCCL costs beyond the ASTRA ring."""
    rows = []
    for name, duration, kind in plan:
        if name in TARGETS:
            duration = max(1, round(duration / speedup))
        op, size = operations[kind]
        duration += corrections.get(kind, 0)
        src = "REMOTE:0" if name == "embedding" else "LOCAL"
        dst = "REMOTE:0" if name == "head" else "LOCAL"
        rows.append(
            [
                name,
                str(duration),
                src,
                str(hidden),
                "LOCAL",
                "0",
                dst,
                str(hidden),
                op,
                str(size),
                "NONE",
            ]
        )
    return rows
