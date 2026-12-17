"""Native SM120 FP8-KV comparison for GLM pooled DSA."""
import torch
from flashinfer.mla import SparseMLASm120Wrapper


class NativeFP8Consumer:
    # Output is compared to an independent FP32 softmax, on decoded packed KV.
    # SM120 uses a lower-precision FP8 consumer. Record the actual absolute/RMS
    # errors per row so the tolerance is visible alongside every timing.
    atol = 0.012
    rtol = 0.05

    @staticmethod
    def id_width(contract, logical_width):
        # The upstream GLM53_NOPE swapAB specialization is defined at 2176 slots.
        # Hardware receives each row's actual selected length, including its tail.
        return 2176 if contract.ratio == 4 else logical_width

    def __init__(self, contract, q, kv, ids, output):
        self.q, self.ids, self.output = q, ids, output
        self.contract = contract
        h, width = kv.shape
        num_q = q.shape[0]
        if h % 64 or num_q <= 64:
            raise ValueError("native prefill requires page-aligned H and Q > 64")
        self.glm = contract.ratio == 4
        if width != (512 if self.glm else 576):
            raise ValueError("incompatible sparse MLA KV width")
        row_bytes = 528 if self.glm else 656
        packed = torch.empty(h, row_bytes, device=kv.device, dtype=torch.uint8)
        for start in range(0, h, 8192):
            src = kv[start:start+8192]
            chunk = packed[start:start+8192]
            n = src.shape[0]
            block = src[:, :512].reshape(n, 4, 128).float()
            scale = block.abs().amax(-1).clamp_min(1.e-4) / 448.
            if not self.glm:
                scale = torch.exp2(torch.ceil(torch.log2(scale)))
            fp8 = (block / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            chunk[:, :512] = fp8.view(torch.uint8).reshape(n, 512)
            chunk[:, 512:528] = scale.contiguous().view(torch.uint8)
            if not self.glm:
                chunk[:, 528:] = src[:, 512:].contiguous().view(torch.uint8)
        self.packed = packed.view(h // 64, 64, 1, row_bytes)
        self.out_lse = torch.empty((num_q, contract.heads), dtype=torch.float32, device=kv.device)
        visible = torch.arange(h-num_q+1, h+1, device=kv.device, dtype=torch.int32)
        if self.glm:
            self.lengths = (visible // 4).clamp_max(contract.k) * 4 + (visible % 4)
        else:
            self.lengths = visible.clamp_max(contract.k)
        self.runner = SparseMLASm120Wrapper(max_num_tokens=num_q, max_num_heads=contract.heads,
                                           kv_scale_format="arbitrary_fp32" if self.glm else "auto",
                                           device=kv.device, backend="sparse")
        family = "GLM53_NOPE" if self.glm else "DSV3.2"
        self.backend = f"native FlashInfer SparseMLASm120Wrapper, {family}, auto prefill kernel"
        self.dtype = ("BF16 query, inline E4M3 latent KV, FP32 block scales, "
                      "native SM120 default compute precision; BF16 output")
        self.layout = f"identity physical slots; 64-token pages of {row_bytes}-byte records"
        self.layout += ("; four arbitrary FP32 scales, compact NoPE records" if self.glm else
                        "; four power-of-two FP32 scales and 64 BF16 RoPE elements")

    def launch(self):
        self.runner.run(self.q, self.packed, self.ids, self.output, self.contract.scale,
                        topk_length=self.lengths, out_lse=self.out_lse)

    def unpack(self, ids):
        rows = self.packed.view(-1, self.packed.shape[-1])[ids]
        scale = rows[:, 512:528].contiguous().view(torch.float32)
        fp8 = rows[:, :512].contiguous().view(torch.float8_e4m3fn)
        latent = (fp8.float().reshape(-1, 4, 128) * scale[..., None]).flatten(1)
        if self.glm:
            return latent
        tail = rows[:, 528:].contiguous().view(torch.bfloat16).float()
        return torch.cat((latent, tail), dim=1)

    def verify_dispatch(self):
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            self.launch()
            torch.cuda.synchronize()
        names = sorted({e.name for e in trace.events() if e.device_type.name == "CUDA"})
        if not any("prefill" in name.lower() for name in names):
            raise RuntimeError(f"CUDA trace did not verify native prefill dispatch: {names}")
        return names
