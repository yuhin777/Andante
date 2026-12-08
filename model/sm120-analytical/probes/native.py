"""RTX 5090 development-only fixture. Supply the repository's shared-baseline on PYTHONPATH."""
import argparse
import gc
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
from unittest.mock import patch

import pynvml
import torch
import triton
import triton.language as tl
from flashinfer.experimental.sm120_dsa_indexer import _api
from flashinfer.mla import _core

from batch import Batch, digest
from graph import launches
import reference as ref
from sweep import measure


@triton.jit
def fused(ids, counts, main, extra, local_ids, extra_ids, lens, rows: tl.constexpr,
          first: tl.constexpr, mp: tl.constexpr, ep: tl.constexpr):
    row = tl.program_id(0)
    req = row // rows
    end = first + row % rows + 1
    k = tl.minimum(end // 4, 512)
    tl.store(counts + row, k)
    lane = tl.arange(0, 512)
    x = tl.load(ids + row*512 + lane)
    valid = (lane < k) & (x >= 0)
    page = tl.load(extra + req*ep + x//64, valid, 0)
    tl.store(extra_ids + row*512 + lane, tl.where(valid, 64*page + x%64, -1))
    length = tl.minimum(128, end)
    lane2 = tl.arange(0, 128)
    y = end - length + lane2
    page2 = tl.load(main + req*mp + y//64, lane2 < length, 0)
    tl.store(local_ids + row*128 + lane2, tl.where(lane2 < length, 64*page2 + y%64, -1))
    tl.store(lens + row, length)


def fused_map(case):
    mp, ep = case.tables
    fused[(case.nr,)](case.ids, case.counts, mp, ep, case.local, case.extra, case.lens,
                      case.rows, case.first, mp.shape[1], ep.shape[1])


def linear_pages(case):
    """Physically reorder the same logical history, preserving unallocated pages."""
    for table, pool in zip(case.tables, case.pools):
        live = table >= 0
        pool.copy_(pool[table[live].long()])
        table[live] = torch.arange(len(pool), device=pool.device, dtype=table.dtype)


def check_lse(case):
    # The public DSv4 adapter discards the internal LSE. Ask the same lower
    # entry for its existing result in a separate, untimed invocation.
    q, _ = case.prepare()
    inner = _core._trtllm_batch_decode_sparse_mla_sm120
    captured = []

    def observe(**kw):
        out, lse = inner(**dict(kw, return_lse=True))
        captured.append(lse)
        return out

    expected = case.out.clone()
    with patch.object(_core, "_trtllm_batch_decode_sparse_mla_sm120", observe):
        case.attend(q)
    torch.testing.assert_close(case.out, expected, atol=0, rtol=0)
    observed = captured[0].reshape(case.nr, 64)
    assert observed.dtype == torch.float32 and torch.isfinite(observed).all()
    errors = []
    for b in range(case.batch):
        main, keys = [history[b].to(q.device).float() for history in case.history]
        for i in range(case.rows):
            row = b*case.rows+i
            end = case.first+i+1-case.main_start
            kv = torch.cat((main[max(0, end-128):end], keys[case.ids[row, :int(case.counts[row])].long()]))
            logits = q[row, 0].float() @ kv.T / math.sqrt(512)
            all_logits = torch.cat((logits, case.prep.sink[:, None]), dim=1)
            gold = torch.logsumexp(all_logits, 1) / math.log(2)
            errors.append((observed[row]-gold).abs())
    err = float(torch.stack(errors).max())
    if not err < 0.005:
        raise ValueError(f"FP32 log2 LSE exceeds absolute tolerance: {err}")
    return dict(elements=observed.numel(), base=2, max_abs=err, tolerance=0.005,
                sha256=digest(observed))


def untimed(case):
    if case.nr > 4096:
        raise ValueError("Capture a single SCAN chunk at a time")
    _, weights = case.prepare()
    original = _api._module()
    saved = []

    class Observer:
        def run(self, *args):
            original.run(*args)
            saved.append(args)

    with patch.object(_api, "_module", return_value=Observer()):
        case.select(weights)
    a = saved[0]
    fallback, candidates = {}, {}
    if case.nkeys > 49152:
        if case.first // 4 <= 49152:
            raise ValueError("mixed-class sidecar not supported")
        if int(a[19][0]):
            # EXACT destroys the candidate counter. Never report the later
            # collection count as the original count.
            raise ValueError("natural EXACT requires pre-finalize capture")
        candidates = dict(enumerate(a[14].tolist()))
    return dict(candidates=candidates, fallback=fallback,
                addresses=[[i for i in row if i >= 0] for row in case.extra.tolist()])


def save(path, record):
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--only", help="For example b2-q64-h24k-random")
    p.add_argument("--resume", action="store_true", help="Skip complete pairs, keep partial cases closed")
    p.add_argument("--profile", action="store_true", help="Capture one stock graph, requires --only")
    args = p.parse_args()
    if args.profile and not args.only:
        p.error("--profile requires --only")
    torch.backends.cuda.matmul.allow_tf32 = False
    env = ref.metadata()
    assert env["gpu"] == "NVIDIA GeForce RTX 5090" and env["sms"] == 170
    args.out.mkdir(parents=True, exist_ok=True)
    split = json.loads((Path(__file__).resolve().parents[1]/"protocol.json").read_text())
    f = split["development"]["fresh"]
    pynvml.nvmlInit()
    try:
        _, _, device = ref.nvml_device(0)
        for b,q,k,loc in itertools.product(*(f[x] for x in ("batch","rows","context_k","locality"))):
            tag = f"b{b}-q{q}-h{k}k-{loc}"
            if args.only and tag != args.only:
                continue
            if args.resume:
                paths = [args.out/(design+"-"+tag+ext) for design in ("B0","B1")
                         for ext in (".work.json", ".json")] + [args.out/(tag+".graph.json")]
                if all(path.is_file() for path in paths):
                    continue
                if any(path.exists() for path in paths):
                    raise ValueError(f"partial case needs a fresh directory: {tag}")
            print(tag, flush=True)
            case = Batch(b,k*1024,f["seed"],rows=q,compact=True)
            if loc == "linear":
                linear_pages(case)
            if args.profile:
                from sweep import profile
                checked = json.loads((args.out / ("B0-"+tag+".json")).read_text())
                profile(case, checked)
                return
            checked = case.validate()
            lse = check_lse(case)
            work = untimed(case)
            geometry = args.out / (tag+".graph.json")
            save(geometry, launches(case, full=True))
            for design in ("B0", "B1"):
                name = design+"-"+tag
                if design == "B1":
                    before = digest(case.ids, case.local, case.extra, case.counts, case.lens, case.out)
                    case.count_and_map = lambda: fused_map(case)
                    case.full()
                    assert before == digest(case.ids, case.local, case.extra, case.counts, case.lens, case.out)
                save(args.out / (name+".work.json"),
                     dict(batch=b, rows=q, length=k*1024, seed=f["seed"], design=design,
                          locality=loc, **work))
                result = dict(environment=env, batch=b, rows_per_request=q, length=k*1024,
                              seed=f["seed"], design=design, locality=loc, correctness=checked,
                              lse=lse, status="ok",
                              work_sha256=sha256((args.out/(name+".work.json")).read_bytes()).hexdigest(),
                              graph_sha256=sha256(geometry.read_bytes()).hexdigest())
                for key in ("uninstrumented", "marked"):
                    result[key] = measure(case, checked, device, key=="marked")
                save(args.out / (name+".json"), result)
            del case
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
