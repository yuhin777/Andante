"""Pair 512K single-panel attention with synthetic Key readers and an idle control."""

import argparse
import ctypes as ct
import json
from pathlib import Path
import random

import torch
import triton

import batch
import reference


@torch.inference_mode()
def measure(fixture, library, mode):
    """Use the common E1 preparation and selector outside the timed section."""
    torch.backends.cuda.matmul.allow_tf32 = False
    gold = json.loads((fixture / "manifest.json").read_text())
    identity = gold["identity"]
    env = reference.metadata()
    assert env["sms"] == 170 and "5090" in env["gpu"]
    assert env["flashinfer_revision"] == identity["flashinfer_revision"]
    case = batch.Batch(32, 524288, 713, rows=1024, compact=True)
    assert case.fixture_fingerprints() == identity["fixture_sha256"]
    q, weights = case.prepare()
    case.select(weights)
    case.count_and_map()
    del weights
    case.attend(q)
    assert batch.digest(case.local) == gold["tensors"]["local"]["sha256"]
    for x, key in ((case.ids, "ids"), (case.extra, "slots"), (case.out, "output")):
        assert [batch.digest(part) for part in x.chunk(32)] == identity["replay_hashes"][key+"_sha256"]
    # Two auxiliary warps stream either adjacent or separately framed scale lines.
    generator = torch.Generator(device="cuda").manual_seed(4021)
    pool = torch.randint(-(2**30), 2**30, (1024, 1024*272), dtype=torch.int32,
                         device="cuda", generator=generator)
    expected = {}
    for fan in (2, 4):
        count = fan*256
        total = pool[:, :count*256].sum(1) + pool[:, 1024*256:1024*256+count*16].sum(1)
        expected[fan] = total.int()[(torch.arange(65536, device="cuda")//fan) % 1024]
    if mode == "stream":
        pool = torch.cat((pool[:, :1024*256].reshape(1024, 1024, 256),
                          pool[:, 1024*256:].reshape(1024, 1024, 16)), dim=-1).contiguous()
    lib = ct.CDLL(str(library.resolve()))
    lib.joint.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p]*14
    sums = torch.empty((65536, 2), device="cuda", dtype=torch.int32)
    ticks = torch.empty((65536, 2), device="cuda", dtype=torch.int64)
    out = torch.empty_like(case.out)
    lse = torch.empty((32768, 64), device="cuda", dtype=torch.float32)
    tensors = (pool, sums, ticks, q, case.pools[0], case.local, case.pools[1], case.extra,
               out, lse, case.prep.sink, case.lens, case.counts)
    pointers = [x.data_ptr() for x in tensors] + [torch.cuda.current_stream().cuda_stream]
    labels = ["idle", "stream" if mode == "stream" else "framed"]
    cases = [(kind, fan) for kind in (0, 1) for fan in (4, 2)]

    def run(kind, fan, verify=False):
        if verify:
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            sums.fill_(-1)
            ticks.zero_()
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        case.count_and_map()
        b.record()
        assert lib.joint(kind, fan, *pointers) == 0
        c.record()
        c.synchronize()
        if verify:
            assert torch.equal(out.view(torch.int16), case.out.view(torch.int16))
            assert batch.digest(lse) == gold["lse_sha256"]
            assert bool((ticks > 0).all())
            assert torch.equal(sums.sum(1).int(), expected[fan] if kind else torch.zeros_like(expected[fan]))
        return dict(map_ms=a.elapsed_time(b), attn_ms=b.elapsed_time(c), post_ms=a.elapsed_time(c))

    for pair in cases:
        run(*pair, verify=True)
    rounds, rng = [], random.Random(31279)
    for rep in range(-4, 15):
        rng.shuffle(cases)
        times = {f"{labels[k]}_m{f}": run(k, f) for k, f in cases}
        if rep >= 0:
            rounds.append(times)
    for pair in cases:
        run(*pair, verify=True)
    return dict(gpu=env["gpu"], sms=170, environment=env, triton=triton.__version__, rounds=rounds,
                output_and_lse_hashes=[[batch.digest(y) for y in x.chunk(32)] for x in (out, lse)],
                matched=[32]*3, verified=True, seed=31279, warmup_rounds=4)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture", type=Path)
    cli.add_argument("library", type=Path)
    cli.add_argument("mode", choices=["stream", "aligned"])
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    with a.output.open("x") as f:
        json.dump(measure(a.fixture, a.library, a.mode), f, indent=2, allow_nan=False)
