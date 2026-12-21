"""Measure one warmed B=1 prepared Mapping + Attention graph with NCU.

Run this driver beside the frozen prepared bundle, passing --bundle to
its directory. Use NCU application-range replay with cache and clock
controls off. Supply request-zero records from the prepared acquisition.
The indexer and all validation execute outside the profiled range.
With --addresses the measured board regenerates dense Q and KV values.
Replay the reference winner IDs exactly and verify every mapped address.
This provides a cross-board address proxy only.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def traffic(name):
    """Logical offers for one 1,024-row grid. Passes count repeated KV visits."""
    size, heads, passes = {
        "ax": (656, 64, 1), "mistral": (656, 64, 1), "glm": (528, 64, 1),
        "csa": (584, 64, 2), "kimi": (1152, 96, 3), "dots_bf": (1152, 128, 4),
        "ernie": (1152, 64, 4),
    }[name]
    rows = 1024
    visits = {"csa": rows * 640, "glm": rows * 2048 + 1536, "ernie": rows * 2176}.get(name, rows * 2048)
    ids = rows * (512 if name in ("glm", "csa") else 2048) * 4
    qdim = 512 if name in ("glm", "csa") else 576
    main = rows * heads * (2 * (qdim + 512) + 4 * (name == "csa"))
    kv = visits * size * passes
    return dict(visits=visits, record_bytes=size, head_passes=passes, kv_bytes=kv,
                ids_bytes=ids, main_io_bytes=main, total_bytes=kv + ids + main)


def check(rec, prior):
    for field in ("workload", "context", "seed", "rows", "contract", "hidden_sha256", "weights_sha256",
                  "inputs_sha256", "ids_sha256", "maps_sha256"):
        if rec[field] != prior[field]:
            raise ValueError(f"Changed prepared {field}")
    for field in ("selected_score_bits_sha256", "backend"):
        if rec["validation"][field] != prior["validation"][field]:
            raise ValueError(f"Changed {field}")
    # The independent eager oracle is enforced on both devices. Preserve
    # any output-only difference across hardware separately.
    return {field: rec[field] == prior[field] for field in ("output_sha256", "lse_sha256", "results_sha256")}


def install_addresses(torch, op, digest, prior, path):
    """Replay the reference IDs on the locally generated, validated fixture."""
    for field in ("workload", "context", "seed", "rows", "contract"):
        if op.record[field] != prior[field]:
            raise ValueError(f"Changed prepared {field}")
    if op.record["validation"]["backend"] != prior["validation"]["backend"]:
        raise ValueError("Changed attention backend")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != prior["ids_sha256"] or len(raw) != op.ids.numel() * 4:
        raise ValueError("Wrong request-zero address trace")
    op.ids.copy_(torch.frombuffer(bytearray(raw), dtype=torch.int32).view_as(op.ids))
    op.mapping()
    if (digest(op.ids) != prior["ids_sha256"]
            or {name: digest(x) for name, x in op.maps.items()} != prior["maps_sha256"]):
        raise ValueError("Changed winner order or mapped support")
    pools = op.case.pools if hasattr(op, "case") else [op.kv]
    size = traffic(prior["workload"])["record_bytes"]
    if not all(pool.is_contiguous() and pool.shape[-1] * pool.element_size() == size for pool in pools):
        raise ValueError("Unexpected sparse KV storage layout")
    op.attention()
    if not bool(torch.isfinite(op.output).all()) or (op.lse is not None and not bool(torch.isfinite(op.lse).all())):
        raise ValueError("Nonfinite consumer output")
    op.record = dict(op.record, ids_sha256=digest(op.ids), maps_sha256=prior["maps_sha256"],
                     output_sha256=digest(op.output), results_sha256=digest(*op.results),
                     lse_sha256=None if op.lse is None else digest(op.lse),
                     kv_layout=[dict(shape=list(x.shape), stride=list(x.stride()),
                                     itemsize=x.element_size(), dtype=str(x.dtype)) for x in pools])
    op.record["backend"] = op.record.pop("validation")["backend"]


def profile(torch, op, capture, digest):
    graph, _ = capture.graph_for(torch, [op.mapping, op.attention], False, False)
    for tensor in op.results[1:]:
        tensor.fill_(float("nan") if tensor.is_floating_point() else -2)
    if hasattr(op, "case"):
        op.case.counts.zero_()
        op.case.lens.zero_()
    graph.replay()
    if digest(*op.results) != op.record["results_sha256"]:
        raise ValueError("Poisoned Mapping or Attention replay failed")
    for _ in range(10):
        graph.replay()
    cuda = torch.cuda
    cuda.synchronize()
    runtime = cuda.cudart()
    runtime.cudaProfilerStart()
    graph.replay()
    cuda.synchronize()
    runtime.cudaProfilerStop()
    if digest(*op.inputs) != op.record["inputs_sha256"] or digest(*op.results) != op.record["results_sha256"]:
        raise ValueError("Prepared inputs or outputs changed during profiling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--addresses", type=Path, help="Directory of prepared offset/length/profile/first.i32")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("keys", nargs="+", help="offset/length/profile")
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle.resolve()))
    import prepared
    import capture
    import torch
    from batch import digest
    from reference import metadata

    manifest = prepared.suite.validate(args.bundle)
    capture.sources()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = dict(metadata(), flashinfer=capture.version("flashinfer-python"))
    if device["uuid"] != args.uuid or device["sms"] not in (84, 170) or torch.cuda.device_count() != 1:
        raise ValueError("Unexpected board")
    references = json.loads(args.reference.read_bytes())
    rows = []
    for key in args.keys:
        offset, length, name = key.split("/")
        seed = (713 if name == "csa" else 20261210) + int(offset)
        ref = references[key]
        if ref["bundle"] != manifest:
            raise ValueError("Wrong prepared bundle")
        print("Building", key, flush=True)
        op = prepared.make_request(torch, name, int(length), seed)
        if name == "csa":
            op.record["validation"]["backend"] = prepared.benchmark.kernels.BACKENDS["csa"]
        original = op.record
        if args.addresses:
            install_addresses(torch, op, digest, ref["request"], args.addresses / key / "first.i32")
            matches = {f: op.record[f] == ref["request"][f] for f in
                       ("hidden_sha256", "weights_sha256", "inputs_sha256", "ids_sha256",
                        "maps_sha256", "output_sha256", "lse_sha256", "results_sha256")}
        else:
            matches = check(op.record, ref["request"])
        profile(torch, op, capture, digest)
        rows.append(dict(key=key, request=op.record, reference_sha256=ref["raw_sha256"],
                         matches=matches, logical=traffic(name), original=original if args.addresses else None))
        print("Verified", key, matches, flush=True)
        del op
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(dict(bundle=manifest, device=device, cases=rows, batch=1,
                                         warmups=10, replays=1, address_replay=bool(args.addresses), stages=["mapping", "attention"],
                                         source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                                    indent=2) + "\n")


if __name__ == "__main__":
    main()
