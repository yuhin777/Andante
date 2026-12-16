"""Run the pinned SGLang CUDA BF16 sparse-MLA consumer after the SM120 DSA indexer."""
import hashlib
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import torch
import triton


REVISION = "371db3c1e15260ebc39ac9b74c71bf67fc28300d"
BLOB = "d6c626afe791cfb26b7307637450331d1d8b8202"
SHA256 = "81e96c4a21c609ad55f97e3238c8ef8bb28b877a16a11617fb69c6518a08fce1"


def load_upstream():
    source = Path(__file__).with_name("dsa_sglang_upstream.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise RuntimeError("SGLang consumer source differs from the pinned blob")
    try:
        import_module("sglang.kernels.arch")
    except ModuleNotFoundError:
        # The only SGLang package import in the unmodified upstream file is
        # current_arch. Its call sites are unreachable for union=0 with an
        # explicit tile. Refuse to execute one if that contract ever changes.
        unused = ModuleType("sglang.kernels.arch")

        def current_arch():
            raise RuntimeError("The explicitly configured base path unexpectedly queried SGLang arch.")

        unused.current_arch = current_arch
        key = "sglang.kernels.arch"
        sys.modules[key] = unused
        try:
            return import_module("dsa_sglang_upstream")
        finally:
            del sys.modules[key]
    return import_module("dsa_sglang_upstream")


class SGLangBF16Consumer:
    atol, rtol = 0.0015, 0.015
    requested_heads = 0

    @staticmethod
    def id_width(contract, logical_width):
        return logical_width

    def __init__(self, contract, q, kv, ids, output):
        if contract.rope != 64 or contract.local or contract.ratio != 1:
            raise ValueError("the published BF16 consumer requires token IDs, a 64-wide tail and no sink")
        self.upstream = load_upstream()
        self.q, self.packed, self.ids, self.out = q, kv, ids, output
        self.scale, self.heads = contract.scale, contract.heads
        cap = torch.cuda.get_device_capability(q.device)
        self.config = self.upstream._PINNED[cap]
        T, H = q.shape[0], kv.shape[0]
        self.counts = torch.arange(H-T+1, H+1, device=q.device, dtype=torch.int32).clamp_max(contract.k)
        self.chunk = self.requested_heads or self.heads
        if self.heads % self.chunk or self.chunk < 16:
            raise ValueError("head group must divide the actual head count and be at least 16")
        self.scratch = {}
        self.established = False
        self.failed_shapes = []
        self.layout = "contiguous unquantized BF16 KV, 576 values; V aliases its first 512 values"
        self.dtype = "BF16 query, KV and PV operands; FP32 dot, softmax and accumulation; BF16 output"

    @property
    def backend(self):
        tile = self.upstream._FIT_TILE.get(("base", self.chunk, 0, self.q.device.index))
        return (f"published SGLang sparse_mla_prefill, git {REVISION}, blob {BLOB}; "
                f"base path union=0, {self.heads // self.chunk} call(s) of {self.chunk} heads, "
                f"SM120 tile (N,warps,stages)=({tile[0]},{self.config[1]},{tile[1]}), "
                f"full-pass resource failures={self.failed_shapes}; "
                f"input and output head-layout copies included for partitioned calls")

    def _one_pass(self):
        if self.chunk == self.heads:
            self.upstream.sparse_mla_prefill(self.q, self.packed, self.ids, self.scale,
                512, topk_length=self.counts, out=self.out, config=self.config, union=0)
            return
        if self.chunk not in self.scratch:
            self.scratch[self.chunk] = torch.empty(
                (self.q.shape[0], self.chunk, 512), device=self.q.device, dtype=torch.bfloat16)
        scratch = self.scratch[self.chunk]
        for first in range(0, self.heads, self.chunk):
            # Upstream requires contiguous Q and writes contiguous [T,h,512].
            # Both the per-call Q contiguous() and the output assembly are timed.
            self.upstream.sparse_mla_prefill(self.q[:, first:first+self.chunk], self.packed,
                self.ids, self.scale, 512, topk_length=self.counts, out=scratch,
                config=self.config, union=0)
            self.out[:, first:first+self.chunk].copy_(scratch)

    def launch(self):
        if self.established:
            self._one_pass()
            return
        candidates = [self.chunk] if self.requested_heads else [self.heads, 32, 16]
        for self.chunk in candidates:
            try:
                self._one_pass()
            except triton.runtime.errors.OutOfResources as exc:
                self.failed_shapes.append({"heads": self.chunk, "failure": str(exc)})
                continue
            self.established = True
            return
        raise RuntimeError(f"SGLang exhausted its shared-memory configurations: {self.failed_shapes}")

    def unpack(self, ids):
        return self.packed[ids].float()

    def verify_dispatch(self):
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            self.launch()
            torch.cuda.synchronize()
        names = sorted({e.name for e in trace.events() if e.device_type.name == "CUDA"})
        if not any("_sparse_mla_prefill_kernel" in x for x in names):
            raise RuntimeError(f"CUDA profiler did not verify SGLang base kernel: {names}")
        return names
