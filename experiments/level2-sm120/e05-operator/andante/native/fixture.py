"""Untimed B32 functional capture for the seeded E4 CSA fixtures on RTX 5090."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys

import torch


def require(condition, label):
    if not condition:
        raise ValueError(label)


def file_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda: source.read(1 << 20), b""):
            sha.update(data)
    return sha.hexdigest()


def write_slots(directory, name, data):
    require(data.dtype == torch.int32 and sys.byteorder == "little", "Expected little-endian int32")
    raw = data.contiguous().cpu().numpy()
    path = directory / (name + ".bin")
    raw.tofile(path)
    sha = hashlib.sha256(raw).hexdigest()
    require(file_digest(path) == sha, f"Failed write for {name}")
    return dict(file=path.name, dtype="<i4", shape=list(data.shape), bytes=raw.nbytes, sha256=sha)


def winners(case, ref, b, weights, visible):
    r = slice(b * case.rows, (b + 1) * case.rows)
    k = slice(b * case.nkeys, (b + 1) * case.nkeys)
    query = ref.dequant_index(case.q_index[r], case.qs[r])
    keys = ref.dequant_index(case.k[k], case.ks[k])
    # Each FP4 vector is integral in units of its smallest group scale / 2.
    # Bound every possible partial sum in those units before choosing FP32 GEMM.
    # With TF32 disabled, the products and all reductions are then exact.
    def quantum(scale):
        return (scale.amin(-1).double() - 128).exp2()
    q_int_l1 = (query.abs().sum(-1) / quantum(case.qs[r])).amax()
    k_int_max = (keys.abs().amax(-1) / quantum(case.ks[k])).amax()
    bound = int(q_int_l1 * k_int_max)
    require(bound <= 2**53, "Insufficient exact dot-product precision")
    use_float = bound <= 2**24
    if use_float:
        query, keys = query.float(), keys.float()
    key_ids = torch.arange(case.nkeys, device=query.device)
    result = torch.empty_like(case.ids[r])
    step = (1 << 26) // (64 * case.nkeys)
    roundtrip = torch.tensor(True, device=query.device)
    finite = torch.tensor(True, device=query.device)
    for lo in range(0, case.rows, step):
        sl = slice(lo, lo + step)
        dots = (query[sl] @ keys.T).clamp_min_(0)
        if not use_float:
            roundtrip &= (dots == dots.float().double()).all()
        # E1 forms the odd product rounded to FP32 first, uses an even-head
        # multiply-add and then performs the ordered tile and lane reductions.
        scores = ref.ordered_head_scores(dots, weights[r][sl])
        finite &= torch.isfinite(scores).all()
        scores.masked_fill_(key_ids[None, :] >= visible[sl, None], -torch.inf)
        # Higher ID wins a score tie. Emit the selected IDs in ascending order.
        order = scores.flip((1,)).argsort(dim=1, descending=True, stable=True)
        result[sl] = (case.nkeys - 1 - order[:, :512]).sort(dim=1).values.int()
    require(roundtrip.item() and finite.item(), f"Invalid score arithmetic for request {b}")
    return result, dict(dot_dtype=str(keys.dtype), max_integer_partial_bound=bound)


def translate(table, logical):
    page = table[(logical // 64).long()]
    require((page >= 0).all().item(), "Unmapped page")
    return (page * 64 + logical % 64).int()


def dense_check(query, main, compressed, local_ids, ids, sink, output):
    """Vectorize the E1 dense attention oracle over all rows of one request."""
    expected = torch.empty_like(output, dtype=torch.float32)
    magnitude = torch.empty_like(expected)
    for lo in range(0, len(query), 32):
        sl = slice(lo, lo + 32)
        kv = torch.cat((main[local_ids[sl]], compressed[ids[sl].long()]), 1).float()
        logits = torch.bmm(query[sl, 0].float(), kv.transpose(1, 2)) * (512 ** -0.5)
        logits = torch.cat((logits, sink[None, :, None].expand(len(kv), -1, -1)), -1)
        weight = logits.softmax(-1)[..., :-1]
        expected[sl, 0] = torch.bmm(weight, kv)
        magnitude[sl, 0] = torch.bmm(weight, kv.abs())
    delta = output.float() - expected
    rms = float(delta.square().mean().sqrt())
    rel = rms / float(expected.square().mean().sqrt())
    misses = int((delta.abs() > 0.005 + 0.03 * expected.abs()).sum())
    require(torch.isfinite(delta).all().item() and (delta.abs() <= 0.005 + magnitude / 16).all().item()
            and misses <= 0.0001 * delta.numel() and rel < 0.05, "E1 dense oracle failed")
    return dict(elements=delta.numel(), rms=rms, relative_rms=rel, max_abs=float(delta.abs().max()),
                atol=0.005, rtol=0.03, archive_tolerance_misses=misses, archive_miss_fraction_limit=0.0001,
                fp8_weight_bound_violations=0, relative_rms_limit=0.05)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--length-k", type=int, required=True, choices=(128, 256, 512))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--stock", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.baseline.resolve()))
    import batch
    import reference as ref
    from stock_test import pointers
    torch.backends.cuda.matmul.allow_tf32 = False
    env = ref.metadata()
    require(env["gpu"] == "NVIDIA GeForce RTX 5090" and env["sms"] == 170, "Expected RTX 5090")
    target = json.loads(args.reference.read_text())["identity"]
    case = batch.Batch(32, args.length_k * 1024, 713, rows=1024, compact=True)
    identity = dict(batch=case.batch, length=case.length, rows_per_request=case.rows, seed=713,
                    gpu=env["gpu"], sms=env["sms"], flashinfer_revision=env["flashinfer_revision"],
                    fixture_sha256=case.fixture_fingerprints())
    require(identity == {key: target[key] for key in identity}, "E4 fixture differs")
    # Keep the unrounded append vectors for the logical-history oracle.
    run = case.prep.run
    appended = []
    def remember():
        values = run()
        appended.extend(values[1:3])
        return values
    case.prep.run = remember
    q, weights = case.prepare()
    case.prep.run = run
    case.ids.fill_(-2)
    case.select(weights)
    case.count_and_map()
    case.out.fill_(float("nan"))
    case.attend(q)
    def hashes():
        return {key: [batch.digest(x) for x in tensor.chunk(case.batch)]
                for key, tensor in (("ids_sha256", case.ids), ("slots_sha256", case.extra),
                                    ("output_sha256", case.out))}
    identity["replay_hashes"] = hashes()
    require(identity == target, "Native selection, slots or BF16 output differs from E4")
    require((case.counts == 512).all().item() and (case.lens == 128).all().item(), "Short row")
    print("Native E4 identity verified", args.length_k, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    end = case.first + torch.arange(1, case.rows + 1, device=q.device)
    visible = end // 4
    local_ids = end[:, None] - 128 + torch.arange(128, device=q.device)
    ids, counts, local, extra, lens = ref.allocated(case.nr)
    counts.fill_(512)
    lens.fill_(128)
    records = []
    for b in range(case.batch):
        rows = slice(b * case.rows, (b + 1) * case.rows)
        selected, arithmetic = winners(case, ref, b, weights, visible)
        ids[rows] = selected
        require(torch.equal(selected, case.ids[rows]), f"Selector mismatch for request {b}")
        local[rows] = translate(case.tables[0][b], local_ids)
        extra[rows] = translate(case.tables[1][b], selected)
        require(torch.equal(local[rows], case.local[rows]) and torch.equal(extra[rows], case.extra[rows]),
                f"Slot mismatch for request {b}")
        history = []
        for old, new, start in zip(case.history, appended, (case.first - case.main_start, case.first // 4)):
            logical = old[b].to(q.device)
            logical[start:start + len(new[b])] = batch.rounded_cache(new[b])
            history.append(logical)
        dense = dense_check(q[rows], *history, local_ids - case.main_start, selected, case.prep.sink,
                            case.out[rows])
        records.append(dict(request=b, rows=case.rows, selected_incoming=int((selected >= case.first // 4).sum()),
                            index_arithmetic=arithmetic, attention=dense, local_sha256=batch.digest(local[rows])))
        print(f"Request {b + 1}/{case.batch} verified", flush=True)
    case.ids, case.counts, case.local, case.extra, case.lens = ids, counts, local, extra, lens
    case.out.fill_(float("nan"))
    case.attend(q)
    independent = hashes()
    require(independent == identity["replay_hashes"], "Independent selector/map consumer mismatch")
    tensors = {name: write_slots(args.output, name, data)
               for name, data in (("local", local), ("extra", extra), ("ids", ids))}
    # The public API only returns BF16. Repeat the original grid with an
    # explicit LSE pointer and require the same complete BF16 digest.
    lse = torch.full((case.nr, 64), float("nan"), device="cuda", dtype=torch.float32)
    info = (ct.c_int * 3)()
    stock = ct.CDLL(str(args.stock.resolve())).stock
    stock.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.POINTER(ct.c_int)]
    stock.restype = ct.c_int
    ptr = pointers(q, case.pools[0], case.local, case.pools[1], case.extra, case.lens,
                   case.counts, case.prep.sink, case.out, lse)
    case.out.fill_(float("nan"))
    require(stock(ptr, ct.c_void_p(torch.cuda.current_stream().cuda_stream), info) == 0, "Stock launch")
    require(hashes() == independent and bool(torch.isfinite(lse).all()), "Stock output or LSE")
    lse_digest = batch.digest(lse)
    result = dict(status="ok", identity=identity, environment=env, source_sha256={
        p.name: file_digest(p) for p in (Path(__file__), args.reference, args.stock, args.baseline / "reference.py",
                                        args.baseline / "batch.py", args.baseline / "prep.py")},
        command=sys.argv, tensors=tensors, correctness=records,
        reference_lse_sha256=lse_digest, lse_sha256=lse_digest,
        checked_rows=case.nr, causal_scores=int(visible.sum()) * case.batch,
        main_start=case.main_start, first_query=case.first,
        pool_pages=[len(pool) for pool in case.pools], independent_selector_consumer_hashes=independent,
        consumer="Same pinned FlashInfer sparse MLA on independently selected and mapped inputs",
        dense_oracle="Logical BF16 history and rounded appends, FP32 QK/softmax/XV with sinks",
        timing="Untimed functional execution only")
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Verified and exported", args.output, flush=True)


if __name__ == "__main__":
    main()
