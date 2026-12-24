"""Replay preserved request-zero support with the original consumer kernels."""

from dataclasses import replace
import hashlib
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np

from design import check, sha

MAPS = Path.home() / ".local/share/remote-rtx5080/runs/v11-axmap-1224-a/artifacts/maps"
WIDTH = {"csa": 584, "glm": 528, "ernie": 1152, "ax": 656, "mistral": 656,
         "kimi": 1152, "dots_bf": 1152}


def decode(path, name, length, offset, source, extra_pages=None):
    check(sha(path) == source["map_sha256"], f"Changed map {path}")
    data = path.read_bytes()
    magic, rows, cols, width, passes, heads, n, o = struct.unpack_from("<8I", data)
    check((magic, rows, width, n, o) == (0x31314D41, 1024, WIDTH[name], length, offset), "Header")
    address = np.frombuffer(data, dtype="<u4", offset=32).reshape(rows, cols)
    if name == "csa":
        word = address[:, 128:]
        inverse = np.argsort(extra_pages).astype("<i4")
        ids = inverse[word // 37376 - 18] * 64 + (word % 37376) // 576
    elif name == "glm":
        ids = address[:, :2048:4] // width // 4
    else:
        ids = address[:, :2048] // width
    ids = np.ascontiguousarray(ids, dtype="<i4")
    check(hashlib.sha256(ids).hexdigest() == source["request"]["ids_sha256"], "Changed ID order")
    return ids, address, heads, passes


def fixture(torch, name, length, offset, source):
    """Use original mapping and attention methods. Only dense fixture values are new."""
    import batch
    import dsa
    import reference as ref
    from dsa_native import NativeFP8Consumer
    from dsa_sglang import SGLangBF16Consumer
    from operator_input import _CSA, _DSA, TOKEN_HEADS
    from flashinfer.mla import SparseMLASm120Wrapper

    seed = offset + (713 if name == "csa" else 20261210)
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def dense(*shape):
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16).normal_(std=.6, generator=generator)

    def buf(*shape, dtype=torch.int32):
        return torch.empty(shape, device="cuda", dtype=dtype)

    path = MAPS / source["file"]
    if name == "csa":
        c = batch.Batch.__new__(batch.Batch)
        c.batch, c.rows, c.nr, c.length, c.first = 1, 1024, 1024, length, length-1024
        c.ids, c.counts, c.local, c.extra, c.lens = ref.allocated(1024)
        c.pools, c.tables = [], []
        for tokens, skip, salt in ((length, length-1152, 11), (length//4, 0, 13)):
            pages, pool, _ = ref.cache_pool(tokens-skip, seed+salt)
            table = buf(1, tokens//64).fill_(-1)
            table[0, skip//64:] = pages
            c.tables.append(table)
            c.pools.append(pool)
        ids, address, heads, passes = decode(path, name, length, offset, source,
                                               c.tables[1][0].cpu().numpy())
        c.ids.copy_(torch.from_numpy(ids))
        c.prep = SimpleNamespace(sink=buf(64, dtype=torch.float32).uniform_(3, 7, generator=generator))
        c.out = buf(1024, 1, 64, 512, dtype=torch.bfloat16)
        op = _CSA.__new__(_CSA)
        op.case, op.ids, op.maps, op.output = c, c.ids, {"local": c.local, "compressed": c.extra}, c.out
        op.query, op.lse = dense(1024, 1, 64, 512), buf(1024, 64, dtype=torch.float32)
        op.runner = SparseMLASm120Wrapper(max_num_tokens=1024, max_num_heads=64,
                                         device=c.ids.device, backend="sparse")
        op.mapping = c.count_and_map
        pools = c.pools
        op.inputs = [op.query, *pools, c.prep.sink, *c.tables]
    else:
        if name in TOKEN_HEADS:
            contract = replace(dsa.CONTRACTS["kimi"], model=name, revision="shape-only",
                               index_heads=64, heads=TOKEN_HEADS[name], scale=192**-.5)
        elif name == "mistral":
            contract = replace(dsa.CONTRACTS["kimi"], heads=64, scale=128**-.5)
        else:
            contract = dsa.CONTRACTS["glm_mxfp4" if name == "glm" else name]
        ids, address, heads, passes = decode(path, name, length, offset, source)
        op = _DSA.__new__(_DSA)
        op.c, op.name, op.length = contract, name, length
        check(contract.heads == heads, "Wrong heads")
        op.query = dense(1024, heads, 512+contract.rope)
        op.output = buf(1024, heads, 512, dtype=torch.bfloat16)
        op.ids = torch.from_numpy(ids).cuda()
        op.maps = {"mapped": buf(1024, 2176)} if name in ("glm", "ernie") else {}
        op.support = op.maps.get("mapped", op.ids)
        kv = dense(length, 512+contract.rope)
        op.lse, op.consumer = None, None
        if name in ("ax", "mistral", "glm"):
            op.consumer = NativeFP8Consumer(contract, op.query, kv, op.support, op.output)
            op.kv = op.consumer.packed.view(length, -1)
            op.lse = op.consumer.out_lse
        else:
            op.kv = kv
            if name == "ernie":
                op.p = {"sink": buf(heads, dtype=torch.float32).uniform_(3, 7, generator=generator)}
            else:
                SGLangBF16Consumer.requested_heads = 32
                op.consumer = SGLangBF16Consumer(contract, op.query, kv, op.ids, op.output)
        pools = [op.kv]
        op.inputs = [op.query, op.kv] + ([op.p["sink"]] if name == "ernie" else [])
    for pool in pools:
        check(pool.is_contiguous() and pool.shape[-1] * pool.element_size() == WIDTH[name]
              and pool.data_ptr() % 128 == 0, "KV layout")
    op.mapping()
    op.attention()
    op.results = [op.ids, *op.maps.values(), op.output] + ([op.lse] if op.lse is not None else [])
    check(torch.isfinite(op.output).all().item() and
          (op.lse is None or torch.isfinite(op.lse).all().item()), "Nonfinite output")
    maps = {k: batch.digest(v) for k, v in op.maps.items()}
    check(maps == source["request"]["maps_sha256"], "GPU mapping changed")
    if name == "csa":
        slots = torch.cat((c.local, c.extra + 1152), dim=1)
        result = slots//64*37376 + slots%64*576
    else:
        result = torch.where(op.support < 0, -1, op.support*WIDTH[name])
    check(np.array_equal(address, result.cpu().numpy().astype("<u4")), "Physical offsets changed")
    if name in ("kimi", "dots_bf"):
        check(op.consumer.backend == source["request"]["validation"]["backend"], "Triton tile changed")
    identity = dict(name=name, length=length, offset=offset, seed=seed, heads=heads, passes=passes,
                    pools=[list(t.shape) for t in pools], width=WIDTH[name],
                    map_sha256=source["map_sha256"], ids_sha256=batch.digest(op.ids), maps_sha256=maps,
                    dense_sha256=batch.digest(*op.inputs), results_sha256=batch.digest(*op.results))
    return op, identity
