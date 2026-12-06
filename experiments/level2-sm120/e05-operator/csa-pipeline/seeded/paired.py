#!/usr/bin/env python3
"""Recreate the E1 compact prefill with dynamic FlashInfer selection and MLA."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

from rng import e1_rng


E1 = {
    "batch.py": "d251b3b74d1a8d6f421b5b50f605828db4084432bf793bc1a7a275c0a0510f76",
    "prep.py": "255e0c5dc13dc93eb13328dc9e0207b683b54467e758ba321b70c8f218acd61e",
    "reference.py": "8af88b83e31841cc91f1156182ca2226ef65f746ab1a0bb5fc6fc8f1a5139e62",
}


def load_e1(directory):
    directory = Path(directory).resolve()
    for name, expected in E1.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected E1 source {directory / name}")
    sys.path.insert(0, str(directory))
    import batch
    import reference
    import prep
    for module in (batch, reference, prep):
        if Path(module.__file__).resolve().parent != directory:
            raise RuntimeError(f"Wrong E1 import {module.__file__}")
    return batch, reference.metadata()


def build_case(directory, batch, length, seed=713, rng_library=None, replay_splits=False):
    """Return a fresh, unprepared E1 Batch, its fingerprints and the environment."""
    if sys.byteorder != "little" or not __debug__:
        raise RuntimeError("Requires a little-endian interpreter with assertions enabled")
    if batch not in (1, 32) or length not in (131072, 262144):
        raise ValueError("Expected B1/B32 and 128K/256K")
    e1, env = load_e1(directory)
    torch.backends.cuda.matmul.allow_tf32 = False
    with e1_rng(rng_library):
        case = e1.Batch(batch, length, seed, rows=1024, compact=True)
    if replay_splits:
        from projection import SplitPreparation
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if batch == 1:
            case.prep = SplitPreparation(case.prep)
    return case, case.fixture_fingerprints(), env


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def dump(directory, tensors):
    directory.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, tensor in tensors.items():
        data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
        data.tofile(directory / (name + ".bin"))
        entries[name + ".bin"] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                                      bytes=data.nbytes, sha256=hashlib.sha256(data).hexdigest())
    return entries


def prep_inputs(directory, case):
    p = case.prep
    inputs = {key: getattr(p, key) for key in (
        "hidden", "q_a", "q_b", "kv", "q_index", "head_weights", "sink", "hadamard")}
    for width, gain in p.gains.items():
        inputs[f"gain_{width}"] = gain
    for width, (weights, previous, bias) in p.compressors.items():
        inputs[f"compress_{width}"] = weights
        inputs[f"previous_{width}"] = previous
        inputs[f"bias_{width}"] = bias
    for key in ("rope", "group_rope"):
        inputs[key + "_cos"], inputs[key + "_sin"] = getattr(p, key)
    save(directory / "meta.json", dump(directory, inputs))


def unpack(pool):
    """Decode E1 physical pages, including the discontiguous scale footer."""
    data = pool.view(-1, 64 * 584)
    payload = data[:, :64 * 576].reshape(-1, 576)
    scales = data[:, 64 * 576:].reshape(-1, 8)
    if scales[:, 7].any():
        raise ValueError("Reserved cache scale byte is nonzero")
    fp8 = payload[:, :448].contiguous().view(torch.float8_e4m3fn).float()
    factors = torch.exp2(scales[:, :7].float() - 127)
    decoded = (fp8.view(-1, 7, 64) * factors[..., None]).flatten(1).bfloat16()
    return torch.cat((decoded, payload[:, 448:].contiguous().view(torch.bfloat16)), 1)


def dense_reference(query, kv, local, extra, sink):
    out = torch.empty_like(query, dtype=torch.float32)
    for r in range(0, len(query), 16):
        s = slice(r, r + 16)
        keys = kv[torch.cat((local[s], extra[s]), 1).long()].float()
        logits = torch.bmm(query[s].float(), keys.transpose(1, 2)) * (512 ** -0.5)
        augmented = torch.cat((logits, sink[None, :, None].expand(len(keys), -1, 1)), 2)
        out[s] = torch.bmm(augmented.softmax(-1)[:, :, :-1], keys)
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite dense reference")
    return out


def export_request(root, case, b, query, weights, seed, checked):
    # Rebase pages within each pool. No per-query duplication of the request history.
    r = slice(b * case.rows, (b + 1) * case.rows)
    k = slice(b * case.nkeys, (b + 1) * case.nkeys)
    fields = {}
    pages, physical, lookup = {}, {}, {}
    for i, key in enumerate(("main", "extra")):
        count = len(case.pools[i]) // case.batch
        base = b * count
        table = case.tables[i][b]
        relative = torch.where(table >= 0, table - base, -1)
        pool = case.pools[i][base:base + count]
        slots = relative[relative >= 0]
        if not torch.equal(slots.sort().values, torch.arange(count, device="cuda")):
            raise ValueError("Page table is not a permutation of this request's pool")
        mapping = (slots[:, None] * 64 + torch.arange(64, device="cuda")).flatten()
        decoded = unpack(pool)
        torch.testing.assert_close(decoded[mapping], case.history[i][b].cuda(), rtol=0, atol=0)
        fields[f"pool_{key}"] = pool.view(count, -1)
        fields[f"table_{key}"] = relative
        pages[key], physical[key], lookup[key] = count, decoded, mapping.int()
    ids = case.ids[r]
    extra = case.extra[r] - b * pages["extra"] * 64
    local = case.local[r] - b * pages["main"] * 64
    ends = torch.arange(case.rows, device="cuda", dtype=torch.int32) + case.first + 1
    visible = ends // 4
    if (ids < 0).any() or (ids >= visible[:, None]).any() or (ids[:, 1:] <= ids[:, :-1]).any():
        raise ValueError("Invalid, unordered or noncausal winners")
    logical = ends[:, None] - case.main_start - 128 + torch.arange(128, device="cuda")
    torch.testing.assert_close(local, lookup["main"][logical], rtol=0, atol=0)
    torch.testing.assert_close(extra, lookup["extra"][ids.long()], rtol=0, atol=0)
    kv = torch.cat((physical["extra"], physical["main"]))
    aq = query[r, 0]
    ref = dense_reference(aq, kv, local + case.nkeys, extra, case.prep.sink)
    fields.update(q_idx=torch.cat((case.q_index[r], case.qs[r]), -1),
                  k_idx=torch.cat((case.k[k], case.ks[k]), -1),
                  weights=weights[r], n_visible=visible, local_cnt=case.lens[r],
                  aq=aq, ak=kv, token_map=lookup["extra"], local_map=local + case.nkeys,
                  sink=case.prep.sink, ref_ids=ids, ref_local=local, ref_extra=extra,
                  ref_out_fp32=ref, native_out=case.out[r, 0])
    directory = root / f"request-{b:03d}"
    entries = dump(directory, fields)
    name = f"e1-b{case.batch}-h{case.length // 1024}k-s{seed}-r{b}"
    meta = dict(name=name, suite="e1_compact", split="paired" if seed == 713 else "independent",
                batch=case.batch, request=b, length=case.length, seed=seed,
                first=case.first, main_start=case.main_start, Q=case.rows, N_c=case.nkeys,
                K=512, H_idx=64, D_idx=128, H_q=64, D_qk=512, kv_rows=len(kv),
                key_stride_rows=0, kv_stride_rows=0, sm_scale=512**-0.5,
                sha256={n: v["sha256"] for n, v in entries.items()}, tensors=entries,
                native_validation=checked)
    save(directory / "meta.json", meta)


def check_archive(path, case, seed, env, fingerprints):
    archive = json.loads(path.read_text())
    if (archive["status"], archive["batch"], archive["length"], archive["rows_per_request"],
        archive["seed"], archive["environment"]["flashinfer_revision"],
        archive["environment"]["verified_sources"], len(archive["correctness"])) != (
            "ok", case.batch, case.length, case.rows, seed, env["flashinfer_revision"],
            env["verified_sources"], case.batch):
        raise ValueError("Archive workload or code mismatch")
    expected = archive["fixture_sha256"]
    if set(expected) != set(fingerprints):
        raise ValueError("Incomplete archive fingerprints")
    return archive["correctness"], {k: v == expected[k] for k, v in fingerprints.items()}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e1", type=Path, required=True)
    p.add_argument("--batch", type=int, choices=(1, 32), required=True)
    p.add_argument("--length-k", type=int, choices=(128, 256), required=True)
    p.add_argument("--seed", type=int, default=713)
    p.add_argument("--rng-library", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--require-replay-match", action="store_true")
    p.add_argument("--diagnose-input-mismatch", action="store_true")
    p.add_argument("--replay-splits", action="store_true")
    p.add_argument("--emit", choices=("all", "first", "none"), default="all")
    p.add_argument("--prep-inputs", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (a.seed == 713 or a.require_replay_match) and not a.archive:
        p.error("The paired seed and strict replay require --archive")
    a.output.mkdir(parents=True, exist_ok=False)
    case, fingerprints, env = build_case(a.e1, a.batch, a.length_k * 1024, a.seed, a.rng_library, a.replay_splits)
    record = dict(status="running", batch=a.batch, length=case.length, seed=a.seed, rows=case.rows,
                  environment=env, e1_sources=E1, fixture_sha256=fingerprints, command=sys.argv,
                  rng="170-SM Philox" if a.rng_library else "torch.randn")
    manifest = a.output / "manifest.json"
    save(manifest, record)
    archive = None
    if a.archive:
        archive, matches = check_archive(a.archive, case, a.seed, env, fingerprints)
        record.update(archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
                      archive_input_match=all(matches.values()), archive_inputs=matches)
        save(manifest, record)
        if not record["archive_input_match"] and not a.diagnose_input_mismatch:
            raise ValueError(f"E1 input mismatch against {a.archive}")
    if a.prep_inputs:
        prep_inputs(a.output / "prep", case)
    print("Validating dynamic E1 selection, mapping and sparse MLA", flush=True)
    checked = case.validate()
    record.update(validation=checked, status="validated")
    if archive:
        keys = ("ids_sha256", "slots_sha256", "output_sha256")
        matches = [{k: got[k] == expected[k] for k in keys}
                   for got, expected in zip(checked, archive, strict=True)]
        record.update(archive_replay=matches, archive_replay_match=all(all(x.values()) for x in matches))
        print("Archived replay matches", {k: sum(x[k] for x in matches) for k in keys}, flush=True)
    save(manifest, record)
    if a.require_replay_match and not record["archive_replay_match"]:
        raise ValueError("Native replay differs from E1 archive")
    if a.emit != "none":
        from batch import digest
        query, weights = case.prepare()
        case.ids.fill_(-2)
        case.extra.fill_(-2)
        case.local.fill_(-2)
        case.out.fill_(float("nan"))
        case.select(weights)
        case.count_and_map()
        case.attend(query)
        for b in range(case.batch if a.emit == "all" else 1):
            rows = slice(b * case.rows, (b + 1) * case.rows)
            for key, observed in (("ids", case.ids), ("slots", case.extra), ("output", case.out)):
                if digest(observed[rows]) != checked[b][key + "_sha256"]:
                    raise ValueError(f"Replay changed {key} for request {b}")
            export_request(a.output, case, b, query, weights, a.seed, checked[b])
    record.update(status="ok" if not archive or (
        record["archive_input_match"] and record["archive_replay_match"]) else "diagnostic",
        emitted=a.emit, peak_gpu_bytes=torch.cuda.max_memory_allocated())
    save(manifest, record)
    print("Completed", a.output, flush=True)


if __name__ == "__main__":
    main()
