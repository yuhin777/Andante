"""Paired PDL development diagnostics for the unchanged SM120 indexer binary."""
import argparse
from functools import partial
import gc
from hashlib import sha256
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import pynvml
import torch
from flashinfer.experimental.sm120_dsa_indexer import _api

import batch
from activity import activity
from graph import launches
from native import fused_map, linear_pages, save, untimed
import reference as ref
from sweep import measure


PROTOCOL = "d300f3d117526dd14b80fd1e2b3a9d7cca09110b097d3285c897d67f17c82f7f"


def arm(case, checked, device, enabled):
    original = _api._module()
    observed = []

    class Observer:
        def run(self, *a):
            if len(a) != 33 or bool(a[32]) != enabled:
                raise ValueError("unexpected PDL argument at the native binding")
            observed.append(bool(a[32]))
            original.run(*a)

    opt = partial(batch.dsa_indexer_det_topk, enable_pdl=enabled)
    with patch.object(batch, "dsa_indexer_det_topk", opt), patch.object(_api, "_module", lambda: Observer()):
        case.full()
        grid = launches(case, full=True)
        out = dict(enabled=enabled, graph=grid)
        for name in ("uninstrumented", "marked"):
            out[name] = measure(case, checked, device, marked=name == "marked")
        out["kernels"] = activity(case, {"correctness": checked})
    out["observed_calls"] = len(observed)
    if not observed:
        raise ValueError("native observer did not execute")
    for a, b in zip((x for x in grid if x["kernel"] != "memset"), out["kernels"], strict=True):
        if a["kernel"] not in b["symbol"]:
            raise ValueError("graph launch does not match CUPTI")
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", help="A single shape from the development grid")
    args = parser.parse_args()
    raw = (Path(__file__).resolve().parents[1] / "protocol.json").read_bytes()
    if sha256(raw).hexdigest() != PROTOCOL:
        raise ValueError("unknown protocol")
    f = json.loads(raw)["development"]["fresh"]
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = ref.metadata()
    if environment["gpu"] != "NVIDIA GeForce RTX 5090" or environment["sms"] != 170:
        raise ValueError("expected the RTX 5090")
    args.out.mkdir(parents=True)
    pynvml.nvmlInit()
    try:
        _, _, device = ref.nvml_device(0)
        shapes = itertools.product(*(f[x] for x in ("batch", "rows", "context_k", "locality")))
        done = 0
        for i, (b, q, k, loc) in enumerate(shapes):
            tag = f"b{b}-q{q}-h{k}k-{loc}"
            if args.only and args.only != tag:
                continue
            case = batch.Batch(b, k*1024, f["seed"], rows=q, compact=True)
            if loc == "linear":
                linear_pages(case)
            checked = case.validate()
            work = untimed(case)
            for d, design in enumerate(("B0", "B1")):
                stem = design + "-" + tag
                print(stem, flush=True)
                if design == "B1":
                    case.count_and_map = lambda: fused_map(case)
                # Balance first-arm effects across both variants and layouts.
                order = (True, False) if (i+d) % 2 else (False, True)
                arms = [arm(case, checked, device, enabled) for enabled in order]
                if arms[0]["graph"] != arms[1]["graph"]:
                    raise ValueError("PDL switch changed native dispatch")
                data = dict(batch=b, rows=q, length=k*1024, seed=f["seed"], design=design,
                            locality=loc, **work)
                save(args.out / (stem+".json"), dict(case=stem, protocol_sha256=PROTOCOL,
                     environment=environment, correctness=checked, arms=arms,
                     work_sha256=sha256(json.dumps(data, allow_nan=False).encode()).hexdigest()))
                done += 1
            del case
            gc.collect()
            torch.cuda.empty_cache()
        if not done:
            raise ValueError("unknown development case")
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
