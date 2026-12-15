"""Check the optimized preparation against eager operations on one cached chunk."""

import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sm120/kernels/csa"))
from prep import Prepared


def rotate(x, rope):
    cos, sin = rope
    last = x[..., -64:].float().reshape(*x.shape[:-1], 32, 2)
    a, b = last.unbind(-1)
    shape = (1, len(cos)) + (1,) * (a.ndim - 3) + (32,)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    tail = torch.stack((a * cos - b * sin, a * sin + b * cos), -1)
    return torch.cat((x[..., :-64], tail.flatten(-2).bfloat16()), -1)


def normalized(x):
    fp = x.float()
    return (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()


def hadamard(x):
    y = x.float()
    step = 1
    while step < 128:
        groups = y.unflatten(-1, (-1, 2, step))
        a, b = groups.unbind(-2)
        y = torch.stack((a + b, a - b), -2).flatten(-3)
        step *= 2
    return (y / math.sqrt(128)).bfloat16()


def main():
    case = Prepared(2, 12, 32640, 788)
    out = case.run()
    batch, rows = case.batch, case.rows
    hidden = case.hidden.view(batch, rows, -1)
    latent = torch.nn.functional.rms_norm(hidden @ case.q_a.T, (1024,), eps=1e-6)
    q = rotate(normalized((latent @ case.q_b.T).reshape(batch, rows, 64, 512)), case.rope)
    index = hadamard(rotate((latent @ case.q_index.T).reshape(batch, rows, 64, 128), case.rope))
    local = rotate(normalized(hidden @ case.kv.T), case.rope)
    expected = {}
    for width, (weights, previous, bias) in case.compressors.items():
        new = torch.mm(case.hidden, weights.T, out_dtype=torch.float32).view(batch, rows, -1)
        history = torch.cat((previous.view(batch, 4, -1), new), 1)
        vectors, gates = history.chunk(2, -1)
        gates = gates + bias.repeat(1 + rows // 4, 1)
        groups = []
        for start in range(0, rows, 4):
            def window(t):
                return torch.cat((t[:, start:start + 4, :width], t[:, start + 4:start + 8, width:]), 1)
            groups.append((window(gates).softmax(1) * window(vectors)).sum(1))
        x = rotate(normalized(torch.stack(groups, 1).bfloat16()), case.group_rope)
        expected[width] = hadamard(x) if width == 128 else x
    weights = ((hidden @ case.head_weights.T) * (128 * 64) ** -0.5).float()
    stats = {}
    for key, actual, ref in zip(("attention_q", "local_kv", "compressed_kv", "index_q",
                                 "compressed_index_k", "head_weights"), out,
                                (q, local, expected[512], index, expected[128], weights)):
        actual = actual.reshape(ref.shape).float()
        ref = ref.float()
        diff = actual - ref
        relative_rms = (diff.norm() / ref.norm()).item()
        max_abs = diff.abs().max().item()
        if relative_rms > .01 or max_abs > .08:
            raise ValueError(f"{key}: relative RMS {relative_rms}, max absolute {max_abs}")
        stats[key] = dict(relative_rms=relative_rms, max_absolute=max_abs)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
