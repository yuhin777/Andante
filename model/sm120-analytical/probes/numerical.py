"""Recompute numerical evidence without timing the operator or opening old measurements."""
import argparse
import gc
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import torch

from batch import Batch, digest
from native import check_lse, fused_map, linear_pages, save
import reference as ref


def tasks(dev):
    old = dev["legacy"]
    for b,q,k in product(old["batch"], old["rows"], old["context_k"]):
        yield f"b{b}-h{k}k", b,q,k,old["seed"],"random","B0",False
    f = dev["fresh"]
    for b,q,k,loc in product(*(f[key] for key in ("batch","rows","context_k","locality"))):
        tag = f"B1-b{b}-q{q}-h{k}k-{loc}"
        yield tag,b,q,k,f["seed"],loc,"B1",False
        if k*1024-q > 4*49152:
            yield tag+"-tie",b,q,k,f["seed"],loc,"B1",True


def verify(b, q, k, seed, loc, design, tied):
    case = Batch(b,k*1024,seed,rows=q,compact=True)
    fingerprints = case.fixture_fingerprints()
    if loc == "linear":
        linear_pages(case)
    if design == "B1":
        case.count_and_map = lambda: fused_map(case)
    if tied:
        original = case.prep.run

        def prepare():
            values = original()
            values[-1][-1].zero_()
            return values
        case.prep.run = prepare
    checked = case.validate()
    lse = check_lse(case)
    _, weights = case.prepare()
    if tied:
        expected = torch.arange(case.nkeys-512, case.nkeys, device="cuda", dtype=torch.int32)
        torch.testing.assert_close(case.ids[-1], expected, rtol=0, atol=0)
    return dict(fixture_sha256=fingerprints, correctness=checked, lse=lse,
                ids_sha256=digest(case.ids), weights_sha256=digest(weights),
                map_sha256=digest(case.counts,case.lens,case.local,case.extra))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    args.out.mkdir()
    torch.backends.cuda.matmul.allow_tf32 = False
    env = ref.metadata()
    if not __debug__ or env["sms"] != 170 or env["gpu"] != "NVIDIA GeForce RTX 5090":
        raise ValueError("expected assertions and RTX 5090")
    raw = (Path(__file__).resolve().parents[1]/"protocol.json").read_bytes()
    for name,b,q,k,seed,loc,design,tied in tasks(json.loads(raw)["development"]):
        print(name,flush=True)
        result = verify(b,q,k,seed,loc,design,tied)
        save(args.out/(name+".json"),dict(result, environment=env, batch=b, rows=q, length=k*1024,
             seed=seed, locality=loc, design=design, tied=tied, protocol_sha256=sha256(raw).hexdigest()))
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
