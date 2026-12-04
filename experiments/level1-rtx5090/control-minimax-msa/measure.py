"""Measure a single MiniMax M3-shaped cached-prefill layer on FlashInfer SM120."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import median

import torch
from flashinfer.msa_ops import msa_proxy_score_fp4, msa_sparse_attention, msa_topk_select


def packed_index(tokens, heads, rng):
    """Synthetic E2M1 operands and per-16 E4M3 scales in the kernel's tiled layout."""
    rows = tokens * heads
    packed = torch.randint(256, (tokens, heads, 64), device="cuda", dtype=torch.uint8, generator=rng)
    scale = (torch.randint(1, 8, (rows, 8), device="cuda", generator=rng).float() / 8).to(torch.float8_e4m3fn)
    r = torch.arange(rows, device="cuda")[:, None]
    c = torch.arange(8, device="cuda")[None, :]
    offsets = ((r // 128) * 2 + c // 4) * 512 + r.remainder(32) * 16 + r.remainder(128) // 32 * 4 + c % 4
    storage = torch.empty(rows * 8, device="cuda", dtype=torch.uint8)
    storage[offsets] = scale.view(torch.uint8)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
    ref = torch.empty((rows, 128), device="cuda")
    raw = packed.reshape(rows, 64)
    ref[:, ::2] = lut[(raw & 15).long()]
    ref[:, 1::2] = lut[(raw >> 4).long()]
    ref *= scale.float().repeat_interleave(16, dim=1)
    return packed, storage, ref.view(tokens, heads, 128)


def validate(scores, ids, output, q_ref, k_ref, q, k, v, history):
    nq, hq, _ = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    positions = torch.arange(nq, device="cuda") + history - nq
    tokens = torch.arange(history, device="cuda")
    # Compare every block score and winner, with exact cutoff ties accepted.
    ids_long = ids.long()
    assert torch.all(ids_long.diff(dim=-1) > 0)
    assert torch.equal(ids_long[:, :, -1], (positions // 128)[:, None].expand(nq, hkv))
    cutoff_ties = 0
    worst_error = 0.0
    for head in range(hkv):
        for i in range(0, nq, 32):
            qr = q_ref[i:i+32, head]
            dots = qr @ k_ref[:, head].T
            dots.masked_fill_(tokens[None, :] > positions[i:i+32, None], -torch.inf)
            gold = dots.reshape(len(qr), -1, 128).amax(dim=-1)
            got = scores[head, :, i:i+32].T
            torch.testing.assert_close(got, gold, atol=2e-4, rtol=1e-5)
            local = (positions[i:i+32] // 128)[:, None]
            gold.scatter_(1, local, -torch.inf)
            top = gold.topk(15, dim=1).values
            selected = gold.gather(1, ids_long[i:i+32, head, :15]).sort(descending=True).values
            torch.testing.assert_close(selected, top, rtol=0, atol=0)
            cutoff_ties += int(((gold == top[:, -1:]).sum(1) > (top == top[:, -1:]).sum(1)).sum())
        for i in range(0, nq, 16):
            idx = (ids_long[i:i+16, head, :, None]*128 + torch.arange(128, device="cuda")).reshape(-1, 2048)
            qr = q[i:i+16, head*group:(head+1)*group].float()
            logits = (qr @ k[idx, head].float().transpose(1, 2)) / math.sqrt(128)
            logits.masked_fill_(idx[:, None, :] > positions[i:i+16, None, None], -torch.inf)
            gold_out = logits.softmax(dim=-1) @ v[idx, head].float()
            got = output[i:i+16, head*group:(head+1)*group].float()
            worst_error = max(worst_error, float((gold_out-got).abs().max()))
            torch.testing.assert_close(got, gold_out, rtol=.01, atol=.004)
    return dict(score_blocks_checked=scores.numel(), selected_ids=ids.numel(), output_elements=output.numel(),
                tied_cutoffs=cutoff_ties, max_abs_output_error=worst_error)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history-k", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    n, h, nq, hq, hkv = args.history_k * 1024, 128, 1024, 64, 4
    g = torch.Generator(device="cuda").manual_seed(801)
    q, k, v = [torch.randn(shape, generator=g, device="cuda", dtype=torch.bfloat16) / 3
               for shape in ((nq, hq, h), (n, hkv, h), (n, hkv, h))]
    iq, qs, qr = packed_index(nq, hkv, g)
    ik, ks, kr = packed_index(n, hkv, g)
    cq, ck = [torch.tensor([0, z], device="cuda", dtype=torch.int32) for z in (nq, n)]
    visible = (torch.arange(n - nq, n, device="cuda", dtype=torch.int32) // 128) + 1

    def score():
        return msa_proxy_score_fp4(iq, ik, qs, ks, 1., 1., cq, ck, causal=True,
                                   max_seqlen_q=nq, max_k_tiles=n//128)
    scores = score()

    def select():
        return msa_topk_select(scores, 16, num_valid_pages=visible, force_end_blocks=1)
    ids = select()

    def layout():
        return ids.permute(1, 0, 2).contiguous()
    q2k = layout()

    def attend():
        return msa_sparse_attention(q, k, v, q2k, cq, ck, causal=True, softmax_scale=1 / math.sqrt(h))
    output = attend()
    checks = validate(scores, ids, output, qr, kr, q, k, v, n)
    graph = torch.cuda.CUDAGraph()
    for _ in range(4):
        scores = score()
        ids = select()
        q2k = layout()
        output = attend()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        scores = score()
        ids = select()
        q2k = layout()
        output = attend()
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    if args.profile:
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    # Each stage reads the populated static input buffers from the full graph.
    graphs = {"complete": graph}
    for name, fn in (("score", score), ("select", select), ("layout", layout), ("union_and_attention", attend)):
        stage = torch.cuda.CUDAGraph()
        with torch.cuda.graph(stage):
            _buffer = fn()
        graphs[name] = stage
    samples = {name: [] for name in graphs}
    order = list(graphs)
    rng = random.Random(713)
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for rep in range(24):
        rng.shuffle(order)
        for name in order:
            a.record()
            graphs[name].replay()
            b.record()
            b.synchronize()
            if rep >= 3:
                samples[name].append(a.elapsed_time(b) * 1000)
    graph.replay()
    assert checks == validate(scores, ids, output, qr, kr, q, k, v, n)
    result = dict(history=n,batch=1,queries=nq,attention_heads=hq,index_heads=hkv,seed=801,
                  device=torch.cuda.get_device_name(),checks=checks,samples_us=samples,
                  median_us={name:median(values) for name,values in samples.items()})
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(result["median_us"], flush=True)

if __name__ == "__main__":
    main()
