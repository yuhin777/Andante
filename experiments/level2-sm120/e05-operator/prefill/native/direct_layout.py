"""Prepared MXFP4 block writer for the seven single-request operator fixtures."""

import math

from operator_input import LENGTHS, ROWS, SHAPES, TOKEN_HEADS

# Index heads, tokens per key, Main heads, Main Q width, KV bytes per entry.
PROFILES = {
    "csa": (64, 4, 64, 512, 584),
    "glm": (32, 4, 64, 512, 528),
    "ernie": (64, 1, 64, 576, 1152),
    "kimi": (32, 1, 96, 576, 1152),
    "mistral": (32, 1, 64, 576, 656),
    "ax": (64, 1, 64, 576, 656),
    "dots_bf": (64, 1, 128, 576, 1152),
}


def layout(name, length):
    """Count logical operands. Every supported prefix and append ends on a block."""
    if name not in PROFILES or type(length) is not int or length not in LENGTHS:
        raise ValueError("Unsupported direct preparation fixture")
    heads, ratio, main_heads, width, kv = PROFILES[name]
    new = ROWS // ratio
    old = (length - ROWS) // ratio
    q, k = ROWS * heads * 72, new * 68
    kv_rows = [ROWS, new] if name == "csa" else [ROWS]
    return dict(workload=name, context=length, rows=ROWS, heads=heads, ratio=ratio,
                query_blocks=ROWS * heads // 16, key_blocks=length // ratio // 16,
                query_bytes=q, query_scale_bytes=ROWS * heads * 4, weight_bytes=ROWS * heads * 4,
                append_bytes=k, append_scale_bytes=new * 4, appended_keys=new,
                history_bytes=old * 68, main_query_bytes=ROWS * main_heads * width * 2,
                kv_rows=kv_rows, kv_entry_bytes=kv, kv_append_bytes=sum(kv_rows) * kv,
                adapter_read_bytes=q + k, adapter_write_bytes=q + k,
                direct_readback_bytes=0, direct_repack_bytes=0)


def canonical(values, scales, weights=None):
    """Independent host byte oracle for 16-vector blocks including signed weight bits."""
    if (not values or len(values) % 1024 or len(scales) * 16 != len(values)
            or (weights is not None and len(weights) != len(scales))):
        raise ValueError("Incomplete MXFP4 block")
    result = bytearray()
    for pos in range(0, len(scales), 64):
        result.extend(values[16 * pos:16 * pos + 1024])
        result.extend(scales[pos:pos + 64])
        if weights is not None:
            result.extend(weights[pos:pos + 64])
    return result


class DirectPreparation:
    """Write the canonical index blocks and the existing consumer's Main Q and KV."""

    def __init__(self, op):
        import torch

        self.op = op
        self.info = d = layout(op.record["workload"], op.record["context"])
        self.csa = d["workload"] == "csa"
        q, qs, k, ks, w = op.inputs[:5]
        heads, keys = d["heads"], d["context"] // d["ratio"]
        pools = op.case.pools if self.csa else [op.kv]
        if (q.shape != (ROWS, heads, 64) or qs.shape != (ROWS, heads, 4)
                or k.shape != (keys, 64) or ks.shape != (keys, 4)
                or w.shape != (ROWS, heads) or w.dtype != torch.float32
                or any(x.dtype != torch.uint8 for x in (q, qs, k, ks))
                or any(not x.is_contiguous() or x.device != q.device
                       for x in (q, qs, k, ks, w, op.query, *pools))
                or not q.is_cuda or op.query.dtype != torch.bfloat16
                or op.query.nbytes != d["main_query_bytes"]
                or any(x.stride(0) * x.element_size() != d["kv_entry_bytes"] *
                       (64 if self.csa else 1) for x in pools)):
            raise ValueError("Unexpected native index or Main storage")
        self.query = q.new_empty((d["query_blocks"], 1152))
        self.keys = k.new_empty((d["key_blocks"], 1088))
        self.start = (keys - d["appended_keys"]) // 16
        self.tail = self.keys[self.start:]
        if self.query.data_ptr() % 128 or self.keys.data_ptr() % 32 or self.tail.data_ptr() % 32:
            raise ValueError("Misaligned canonical index storage")
        # Import the prepared prefix once for a fixture born in the split layout.
        # A request whose cache already uses this ABI needs no prefix conversion.
        self.keys[:self.start, :1024].copy_(k[:self.start * 16].view(-1, 1024))
        self.keys[:self.start, 1024:].copy_(ks[:self.start * 16].view(-1, 64))

    def prepare(self):
        self._run(True)

    def prepare_split(self):
        """Identical projections, packing geometry and KV stores with native destinations."""
        self._run(False)

    def _pack(self, iq, ik, projected, blocked):
        import torch
        from direct_pack import pack16

        d = self.info
        if (not iq.is_contiguous() or not ik.is_contiguous()
                or iq.numel() != d["query_blocks"] * 2048 or ik.numel() != d["appended_keys"] * 128
                or projected.shape != (ROWS, d["heads"]) or projected.stride(1) != 1):
            raise ValueError("Invalid projection shape or stride")
        if blocked:
            q = qs = self.query
            k = ks = self.tail
            weights = self.query.view(torch.float32)
        else:
            q, qs, k, ks, weights = self.op.inputs[:5]
            k, ks = k[-d["appended_keys"]:], ks[-d["appended_keys"]:]
        pack16[(d["query_blocks"],)](
            iq, q, qs, projected, weights, d["heads"], projected.stride(0),
            (128 * d["heads"]) ** -.5, self.csa, blocked)
        pack16[(len(self.tail),)](ik, k, ks, None, None, 0, 0, 1., False, blocked)

    def _run(self, blocked):
        if self.csa:
            self._csa(blocked)
        else:
            self._dsa(blocked)

    def _csa(self, blocked):
        import torch
        from batch import append_cache
        from prep import _normalize_rotate

        case = self.op.case
        p = case.prep
        h = p.hidden
        latent = torch.nn.functional.rms_norm(h @ p.q_a.T, (1024,), eps=1e-6)
        # Keep Main's stable query pointer without staging its full output.
        _normalize_rotate[(ROWS * 64,)](latent @ p.q_b.T, p.gains[512], *p.rope,
                                         self.op.query, 512, 64, ROWS, True)
        local = p._rotate(h @ p.kv.T, 512, 1, ROWS, p.rope, True)
        iq = p._rotate(latent @ p.q_index.T, 128, 64, ROWS, p.rope, False)
        iq = iq.reshape(-1, 128) @ p.hadamard
        extra = p._compress(512)
        self._pack(iq, p._compress(128) @ p.hadamard, h @ p.head_weights.T, blocked)
        for value, table, pool, first, rows in zip(
                (local, extra), case.tables, case.pools, (case.first, case.first // 4),
                (ROWS, ROWS // 4), strict=True):
            append_cache[(rows,)](value, table, pool, rows, table.shape[1], first)

    def _dsa(self, blocked):
        # Preserve the frozen _DSA projection, pooling, rotation and rounding order.
        import torch

        op = self.op
        c, p, h = op.c, op.p, op.hidden
        fn = torch.nn.functional
        width, rank, nope = SHAPES[op.name]
        eps = 1e-6 if op.name == "ernie" else 1e-5
        raw_latent = (h @ p["qa"].T) if rank else h
        latent = fn.rms_norm(raw_latent, (rank,), eps=eps) if rank else h
        if op.name == "dots_bf":
            latent = latent * math.sqrt(width / rank)
        source = latent if rank else fn.layer_norm(h, (width,), eps=1e-6)
        iq = (source @ p["iq"].T).view(ROWS, c.index_heads, 128)
        projected = h @ p["ik_weight"].T
        ik = fn.layer_norm(projected[:, :128], (128,), eps=1e-6)
        if op.name == "mistral":
            iq = op._ssmax(iq, "index")
        if op.name in ("mistral", "ernie") or op.name in TOKEN_HEADS:
            iq = torch.cat((op._rotate(iq[..., :64]), iq[..., 64:]), -1)
            ik = torch.cat((op._rotate(ik[:, :64]), ik[:, 64:]), -1)
        if op.name == "glm":
            gate = (h @ p["gate"].T).view(-1, 4, 128).float() + p["ape"]
            ik = (gate.softmax(1) * ik.view(-1, 4, 128)).sum(1).bfloat16()
        if "hadamard" in p:
            iq, ik = iq @ p["hadamard"], ik @ p["hadamard"]
        self._pack(iq, ik, projected[:, 128:], blocked)

        if op.name == "ax":
            fused = torch.cat((latent, raw_latent), -1) @ p["q"].T
            rawq = fused.view(ROWS, c.heads, nope + c.rope + 128)[:, :, :nope + c.rope]
        else:
            rawq = (latent @ p["q"].T).view(ROWS, c.heads, nope + c.rope)
        if op.name == "mistral":
            rawq = op._ssmax(rawq, "main")
        torch.bmm(rawq[..., :nope].transpose(0, 1), p["absorb"].transpose(1, 2),
                  out=op.query[..., :512].transpose(0, 1))
        rawkv = h @ p["kv"].T
        kv = fn.rms_norm(rawkv[:, :512], (512,), weight=p["kv_gain"], eps=eps)
        dst = op.kv[-ROWS:]
        if c.rope:
            op.query[..., 512:].copy_(op._rotate(rawq[..., nope:]))
            tail = rawkv[:, 512:]
            if op.name == "dots_bf":
                tail = fn.rms_norm(tail, (64,), eps=eps)
            tail = op._rotate(tail)
            # Store the tail directly beside the latent, without concatenating KV.
            if dst.dtype == torch.uint8:
                dst[:, 528:].copy_(tail.view(torch.uint8))
            else:
                dst[:, 512:].copy_(tail)
        if dst.dtype == torch.uint8:
            block = kv.reshape(ROWS, 4, 128).float()
            scale = block.abs().amax(2).clamp_min(1e-4) / 448
            if c.rope:
                scale = torch.exp2(torch.ceil(torch.log2(scale)))
            dst[:, :512].copy_((block / scale[..., None]).clamp(-448, 448).to(
                torch.float8_e4m3fn).view(torch.uint8).reshape(ROWS, 512))
            dst[:, 512:528].copy_(scale.view(torch.uint8))
        else:
            dst[:, :512].copy_(kv)
