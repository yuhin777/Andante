"""Regenerate request zero of a confirmed E5 run for untimed selector replay.

Use the archived 1 Mi matrix and pass the six older A.X and dots3 run.json
paths with --runs. Use --case ax:262144:200000 --probe for a single tile.
The score oracle and input preparation come from the frozen bundle. No
FlashInfer kernels, consumer, CUDA graph or native timing loop run here.
"""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[1] / "e05-operator/prefill/native"
sys.path.insert(0, str(NATIVE))
from extension import BATCHES, NEW_SHAPES, ORIGINAL, check_geometry, check_trace

ROWS = 1024
OFFSETS = (200000, 300000, 400000)
MANIFEST = "86b344fd24e91c4ff85c14e3fa25a07880ec03515ae3e7c6ef73e3b87f85c0c2"


def verify_bundle(bundle):
    raw = (bundle / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Expected the archived 9ac480b E5 bundle")
    for name, digest in json.loads(raw).items():
        if sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed E5 source {name}")


def records(matrix, runs, case):
    paths = list(runs)
    for name, length in NEW_SHAPES:
        for offset in OFFSETS:
            if case is None or case == f"{name}:{length}:{offset}":
                paths.append(matrix / f"{name}-{length}/confirm/{offset}/{length}/{name}/run.json")
    seen = set()
    for path in paths:
        raw = path.read_bytes()
        run = json.loads(raw)
        name, length, offset = run["workload"], run["context"], run["seed_offset"]
        key = f"{name}:{length}:{offset}"
        if case and key != case:
            continue
        device, req = run["device"], run["requests"][0]
        b = BATCHES[length]
        fixture = check_geometry(run)
        if (key in seen or offset not in OFFSETS or run["tier"] != "confirm"
                or ((name, length) not in NEW_SHAPES and ORIGINAL.get(name) != length)
                or device["gpu"] != "NVIDIA GeForce RTX 5090" or device["sms"] != 170
                or run["rows"] != ROWS or run["counts"] != [1, b] or run["spare"] != "one"
                or len(run["requests"]) != b + 1 or run.get("capacity_stop")
                or req["seed"] != offset + (713 if name == "csa" else 20261210)
                or req["checked_sha256"] != req["results_sha256"]
                or run["ids"]["sha256"] != req["ids_sha256"]
                or len(req["validation"]["selected_score_bits_sha256"]) != 64):
            raise ValueError(f"Unexpected E5 record {key}")
        seen.add(key)
        check_trace(run, fixture)
        yield key.replace(":", "-"), run, sha256(raw).hexdigest()
    if not seen:
        raise ValueError(f"No matching confirmation for {case}")


def fp8_history(torch, kv, rope):
    """NativeFP8Consumer's input packing, without constructing the attention runner."""
    packed = torch.empty((len(kv), 656 if rope else 528), device="cuda", dtype=torch.uint8)
    for src, dst in zip(kv.split(8192), packed.split(8192), strict=True):
        block = src[:, :512].reshape(len(src), 4, 128).float()
        scale = block.abs().amax(-1).clamp_min(1e-4) / 448.
        if rope:
            scale = torch.exp2(torch.ceil(torch.log2(scale)))
        fp8 = (block / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        dst[:, :512] = fp8.view(torch.uint8).reshape(len(src), 512)
        dst[:, 512:528] = scale.contiguous().view(torch.uint8)
        if rope:
            dst[:, 528:] = src[:, 512:].contiguous().view(torch.uint8)
    return packed


def prepare_dsa(torch, op, name, length, seed, geometry):
    import dsa
    from batch import pack_index

    # Preserve the three independent draws in _DSA.__init__, including the
    # entire KV history, so E5's combined inputs digest is still meaningful.
    x = op._DSA.__new__(op._DSA)
    x.torch, x.name, x.length = torch, name, length
    c = x.c = dsa.Contract(**geometry)
    x.p, model = op._parameters(torch, name, c)
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def buf(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, device="cuda", dtype=dtype)

    x.hidden = buf(ROWS, op.SHAPES[name][0]).normal_(generator=rng)
    position = torch.arange(length - ROWS, length, device="cuda").float()
    phase = position[:, None] / 10000 ** (torch.arange(32, device="cuda") / 32.)
    x.cos, x.sin = phase.cos(), phase.sin()
    x.logpos = (position + 1).log().bfloat16()[:, None]
    x.q = buf(ROWS, c.index_heads, 64, dtype=torch.uint8)
    x.qs = buf(ROWS, c.index_heads, 4, dtype=torch.uint8)
    n, old = length // c.ratio, (length - ROWS) // c.ratio
    x.k, x.ks = buf(n, 64, dtype=torch.uint8), buf(n, 4, dtype=torch.uint8)
    history = buf(old, 128).normal_(std=.6 if name == "glm" else 1., generator=rng)
    pack_index[(old,)](history, x.k, x.ks, old, n, 0)
    del history
    x.query = buf(ROWS, c.heads, 512 + c.rope)
    kv = buf(length, 512 + c.rope).normal_(std=.6, generator=rng)
    x.kv = fp8_history(torch, kv, c.rope) if name in ("glm", "mistral", "ax") else kv
    del kv
    x.weights = buf(ROWS, c.index_heads, dtype=torch.float32)
    x.prepare(check=True)
    inputs = [x.q, x.qs, x.k, x.ks, x.weights, x.query, x.kv]
    if c.local:
        inputs.append(x.p["sink"])
    return model, x.hidden, inputs


def prepare_csa(torch, op, length, seed):
    from batch import Batch

    p, model = op._parameters(torch, "csa", None)
    case = Batch(1, length, seed, rows=ROWS, compact=True)
    prep = case.prep
    for key in op.CSA_FIELDS:
        setattr(prep, key, p[key])
    for width in prep.gains:
        prep.gains[width] = p[f"gain{width}"]
    for width in prep.compressors:
        matrix = p[f"compress{width}"]
        prev = torch.mm(prep.request0_previous_hidden, matrix.T, out_dtype=torch.float32)
        prep.compressors[width] = matrix, prev, p[f"bias{width}"]
    query, weights = case.prepare()
    return model, prep.hidden, [case.q_index, case.qs, case.k, case.ks, weights, query,
                                *case.pools, prep.sink, *case.tables]


@contextmanager
def projection_geometry(torch, name):
    """Recover the archived BF16 GEMM reductions on an 84-SM replay host.

    Tile only independent output axes, or pad them with zeros and crop. No
    inner dimension, weights or inputs change. The recipe is fixed for every
    seed and length. It runs outside native measurement.
    """
    if torch.cuda.get_device_properties(0).multi_processor_count != 84:
        yield
        return
    matmul, mm = torch.Tensor.__matmul__, torch.mm

    def compute(op, a, b, **kw):
        if (a.ndim != 2 or b.ndim != 2 or a.dtype != torch.bfloat16
                or a.shape[0] != ROWS or a.shape[1] < 1024):
            return op(a, b, **kw)
        inner, width = b.shape
        pad = torch.nn.functional.pad
        if op is mm and name == "csa":
            # FP32 outputs for the learned compressors.
            padded = pad(b.T, (0, 0, 0, (-width) % 1536))
            parts = [op(a, w.T, **kw) for w in padded.split(1536)]
            return torch.cat(parts, 1)[:, :width].contiguous()
        if width == 512 and inner == 4096:
            padded = pad(a, (0, 0, 0, ROWS))
            return torch.cat([op(padded, w.T, **kw)[:ROWS] for w in b.T.split(128)], 1)
        if width == 576:
            if inner == 7168:
                return op(a, pad(b.T, (0, 0, 0, width)).T, **kw)[:, :width].contiguous()
            return op(pad(a, (0, 0, 0, 512)), b, **kw)[:ROWS]
        if name in ("glm", "mistral", "csa") and width < 8192:
            return torch.cat([op(part, b, **kw) for part in a.split(512)], 0)
        return op(a, b, **kw)

    with patch.object(torch.Tensor, "__matmul__", lambda a, b: compute(matmul, a, b)), \
            patch.object(torch, "mm", lambda a, b, **kw: compute(mm, a, b, **kw)):
        yield


def prepare(torch, run):
    import operator_input as op
    from batch import digest
    from replay_rng import fixture_rng

    name, length, req = run["workload"], run["context"], run["requests"][0]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    with fixture_rng(torch), projection_geometry(torch, name):
        if name == "csa":
            model, hidden, inputs = prepare_csa(torch, op, length, req["seed"])
        else:
            model, hidden, inputs = prepare_dsa(torch, op, name, length, req["seed"], run["geometry"])
    # Require the full archived digest, including attention Q, KV, sinks and
    # page tables. Checking winners alone would miss changed losing scores.
    identity = dict(weights_sha256=model, hidden_sha256=digest(hidden),
                    inputs_sha256=digest(*inputs))
    verify(identity, req)
    identity["replay_inputs_sha256"] = identity.pop("inputs_sha256")
    identity.update(index_inputs_sha256=digest(*inputs[:5]), replay_sms=sms,
                    archived_inputs_sha256=req["inputs_sha256"], inputs_match=True)
    return identity, inputs[:5]


def verify(actual, expected):
    differences = {k: (v, expected[k]) for k, v in actual.items() if v != expected[k]}
    if differences:
        raise ValueError(f"E5 identity mismatch (replay, archived) {differences}")


def scores(torch, run, operands, rows):
    import dsa
    import reference as ref

    q, qs, k, ks, weights = operands
    f = check_geometry(run)
    if run["workload"] == "csa":
        keys = ref.dequant_index(k, ks)
        queries = ref.dequant_index(q[:rows], qs[:rows])
        step = 4
    else:
        keys = torch.cat([dsa.unpack(k[i:i+8192], ks[i:i+8192].view(torch.int32).flatten(), True)
                          for i in range(0, len(k), 8192)])
        queries = dsa.unpack(q[:rows], qs[:rows].view(torch.int32).squeeze(-1), True)
        step = max(1, min(8, 524288 // len(k)))
    for first in range(0, rows, 8):
        tile = []
        for pos in range(first, first + 8, step):
            sl = slice(pos, pos + step)
            if run["workload"] == "csa":
                dots = (queries[sl] @ keys.T).clamp_min_(0)
            else:
                dots = (queries[sl].flatten(0, 1) @ keys.T).view(step, f.index_heads, -1).relu_()
            w = weights[sl]
            if f.index_heads == 32:
                dots = torch.nn.functional.pad(dots, (0, 0, 0, 32))
                w = torch.nn.functional.pad(w, (0, 32))
            tile.append(ref.ordered_head_scores(dots, w))
        yield torch.cat(tile)


def winners(torch, dense, end, f):
    # Exclude invisible keys before resolving ties in favour of larger IDs.
    keys = torch.arange(dense.shape[1], device=dense.device)
    back = torch.arange(7, -1, -1, device=dense.device)
    bounds = end - (back + f.ratio - 1) // f.ratio
    masked = dense.masked_fill(keys[None] >= bounds[:, None], -torch.inf)
    cutoff = masked.topk(f.k, sorted=False).values.amin(1, keepdim=True)
    ties = masked == cutoff
    discard = (masked >= cutoff).sum(1, keepdim=True) - f.k
    selected = (masked > cutoff) | (ties & (ties.cumsum(1) > discard))
    ids = selected.nonzero()[:, 1].reshape(8, f.k)
    return ids.int().contiguous(), dense.gather(1, ids)


def replay(torch, run, probe):
    from batch import digest
    from selector_trace import reduce_tile

    identity, operands = prepare(torch, run)
    f = check_geometry(run)
    print("Matched weights, hidden states and all prepared inputs.", flush=True)
    trace, stops, winners_all, selected_all = [], [], [], []
    for i, dense in enumerate(scores(torch, run, operands, 8 if probe else ROWS)):
        end = (run["context"] - ROWS + 8 * (i + 1) - f.local) // f.ratio
        ids, selected = winners(torch, dense, end, f)
        winners_all.append(ids)
        selected_all.append(selected)
        values, indices = dense.cpu().numpy(), ids.cpu().numpy()
        old = reduce_tile(values, indices, end, heads=f.index_heads, continuous=False)
        if old != (run["trace"][i], run["stops"][i]):
            raise ValueError(f"Original E5 trace or stops mismatch in tile {i}")
        events, pauses = reduce_tile(values, indices, end, heads=f.index_heads, continuous=True)
        trace.append(events)
        stops.append(pauses)
    if probe:
        print("Matched the first E5 tile and replayed continuous issue", flush=True)
        return
    req = run["requests"][0]
    checks = dict(ids_sha256=digest(torch.cat(winners_all)),
                  selected_score_bits_sha256=digest(torch.cat(selected_all)))
    verify(checks, {**req, **req["validation"]})
    print("Matched all selected IDs, FP32 score bits, old trace and stops.", flush=True)
    prior = json.dumps([run["trace"], run["stops"]], separators=(",", ":")).encode()
    return dict(**identity, **checks, original_trace_verified=True,
                original_stops_verified=True, old_trace_sha256=sha256(prior).hexdigest(),
                pending=3 if f.index_heads == 64 else 4, continuous=True, trace=trace, stops=stops)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matrix", type=Path, required=True)
    cli.add_argument("--runs", nargs="*", type=Path, default=[])
    cli.add_argument("--case", help="Restrict to workload:context:offset")
    cli.add_argument("--probe", action="store_true", help="Check inputs and first tile without exporting")
    cli.add_argument("--check-only", action="store_true", help="Check the archive without CUDA")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if not (args.probe or args.check_only or args.out):
        cli.error("--out is required for full replay")
    bundle = args.matrix.resolve() / "bundle"
    verify_bundle(bundle)
    if not args.check_only:
        import torch
        import selector_trace
        if Path(selector_trace.__file__).resolve().parent != NATIVE:
            raise ValueError("Expected the project selector reducer")
        sys.path[:0] = [str(bundle), str(bundle / "package4")]
        torch.backends.cuda.matmul.allow_tf32 = False
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for tag, run, run_sha in records(args.matrix, args.runs, args.case):
        print(tag, run_sha, flush=True)
        if args.check_only:
            continue
        result = replay(torch, run, args.probe)
        if result is not None:
            result.update(workload=run["workload"], context=run["context"],
                          seed_offset=run["seed_offset"], run_sha256=run_sha)
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / f"{tag}.json").open("x") as out:
                json.dump(result, out, separators=(",", ":"))
                out.write("\n")


if __name__ == "__main__":
    main()
