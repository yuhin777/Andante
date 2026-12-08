"""Collect full, intervened B1 development graphs on RTX 5090."""
import argparse
import difflib
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .forced import BINDING, HEADER, cases, require
else:
    from forced import BINDING, HEADER, cases, require

PROTOCOL = "d300f3d117526dd14b80fd1e2b3a9d7cca09110b097d3285c897d67f17c82f7f"
NAME = "sm120_dsa_indexer.cuh"
SOURCES = {
    "binding.cu": BINDING,
    NAME: HEADER,
    "decode_candidates.cuh": "7648a1dfd8165fee4a8e8bcf48845b3ff89e7338bc810e4db176b16c8fb77707",
    "decode_common.cuh": "2554c3081bcc8a7e541dc57c19e8f5f6cfc5e9f2c4a52c30121ff682a57c2599",
    "decode_scan.cuh": "5d11df912f08333a299f08391dfd789642524e7ee0b182867d81e38882791864",
    "decode_select_long.cuh": "dc2097118f158d33b4fff854fed3b7d1aaa0c9d8a74603d239ab9053a06fa9df",
    "decode_select_row.cuh": "3da56d81d2991603b17bc3b8b283c21eaf74025d54aa192fcbe39834e50fd6a9",
}


def checksum(data):
    return sha256(data).hexdigest()


def build(out):
    from flashinfer.experimental.sm120_dsa_indexer import _api
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    src = (out / "full-exact-csrc").resolve()
    src.mkdir(parents=True, exist_ok=True)
    require(src != _api._CSRC.resolve(), "private build directory required")
    for name, expected in SOURCES.items():
        raw = (_api._CSRC / name).read_bytes()
        require(checksum(raw) == expected, f"unrecognized source {name}")
        if name == NAME:
            original = raw
            line = b"if (threadIdx.x == 0) p.tau[r] = order_value(o);"
            require(raw.count(line) == 1, "unexpected tau assignment")
            raw = raw.replace(line, b"if (threadIdx.x == 0) p.tau[r] = r == p.num_rows - 1 ? INFINITY : order_value(o);")
            diff = b"".join(difflib.diff_bytes(
                difflib.unified_diff, original.splitlines(True), raw.splitlines(True),
                fromfile=("a/" + NAME).encode(), tofile=("b/" + NAME).encode()))
            patched = checksum(raw)
        path = src / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        require(path.read_bytes() == raw, f"stale private source {name}")
    path = src / "threshold.patch"
    if not path.exists():
        with path.open("xb") as f:
            f.write(diff)
    require(path.read_bytes() == diff, "stale intervention patch")
    flags = current_compilation_context.get_nvcc_flags_list(supported_major_versions=[12])
    jit = "andante_full_exact_" + patched[:16]
    module = gen_jit_spec(
        jit, [src / "binding.cu"], extra_cuda_cflags=[*flags, "-O3", "-Xptxas=-uumn"],
        extra_include_paths=[src], extra_ldflags=["-lcuda"], use_fast_math=False,
    ).build_and_load()
    return module, dict(kind="last_row_tau_positive_infinity", stock_binary=False,
                        source_sha256=SOURCES, patched_header_sha256=patched,
                        patch_sha256=checksum(diff), jit_module=jit)


def main():
    import pynvml
    import torch
    import reference as ref

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--only", help="One development shape, e.g. b2-q64-h224k-random")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    env = ref.metadata()
    require(__debug__ and env["gpu"] == "NVIDIA GeForce RTX 5090" and env["sms"] == 170,
            "expected assertions and RTX 5090")
    raw = (Path(__file__).resolve().parents[1] / "protocol.json").read_bytes()
    require(checksum(raw) == PROTOCOL, "unexpected development protocol")
    selected = [r for r in cases(json.loads(raw)) if not args.only or r[0] == args.only]
    require(selected, "unknown development case")
    module, intervention = build(args.out)
    if args.build_only:
        print(json.dumps(intervention, indent=2))
        return
    pynvml.nvmlInit()
    try:
        _, _, device = ref.nvml_device(0)
        with torch.inference_mode():
            for tag, b, q, k, loc, seed in selected:
                for passes in (4, 7):
                    stem = f"B1-{tag}-exact{passes}"
                    print(stem, flush=True)
                    collect(args, stem, b, q, k, loc, seed, passes, module, intervention, env, device)
                    gc.collect()
                    torch.cuda.empty_cache()
    finally:
        pynvml.nvmlShutdown()


def tie_projection(prep):
    """Keep the weight GEMM in the graph. Only that GEMM gets a zero final input row."""
    import torch

    hidden = prep.hidden.clone()
    hidden[-1].zero_()
    original = prep.run
    matmul = torch.Tensor.__matmul__

    def run():
        hits = 0

        def project(left, right):
            nonlocal hits
            if left is prep.hidden and right.data_ptr() == prep.head_weights.data_ptr():
                hits += 1
                left = hidden
            return matmul(left, right)

        # Restrict the Python dispatch override to this single-threaded fixture's
        # preparation call. CUDA graph replay uses the captured pointers directly.
        with patch.object(torch.Tensor, "__matmul__", project):
            outputs = original()
        require(hits == 1, "expected one head-weight projection")
        return outputs

    prep.run = run


class Observer:
    """Hold existing scratch tensors through replay without launching a reader."""

    def __init__(self, module):
        self.module = module

    def run(self, *a):
        require(len(a) == 33 and a[31] and a[8:10] == (512, 8192), "unexpected indexer ABI")
        self.weights, self.tau, self.counts = a[3], a[13], a[14]
        self.queue, self.sizes, self.state, self.pdl = a[18], a[19], a[23], a[32]
        self.module.run(*a)

    def queued(self):
        require(int(self.sizes[1]) == 0, "secondary EXACT fallback")
        return self.queue[0, :int(self.sizes[0])].tolist()


def geometry(stock, forced, n):
    # Compare the actual B1 graph with an untouched B0 dispatch template.
    require([x["kernel"] for x in stock[-3:-1]] == ["count_ids", "map_batch"]
            and forced[-2]["kernel"] == "fused" and forced[-2]["gx"] == n,
            "unexpected mapping launch")
    require(len(stock) == len(forced) + 1, "unexpected operator launch count")
    for a, b in zip(stock[:-3] + stock[-1:], forced[:-2] + forced[-1:], strict=True):
        for key in ("kernel", "symbol", "size", "gx", "gy", "gz", "threads"):
            require(a.get(key) == b.get(key), f"changed {key} in {a['kernel']}")
    for name in ("tau_kernel", "finalize_kernel"):
        require(sum(x["kernel"] == name for x in forced) == int(n > 170),
                f"unexpected fused or standalone dispatch of {name}")


def collect(args, stem, b, q, k, loc, seed, passes, module, intervention, env, device):
    import torch
    from flashinfer.experimental.sm120_dsa_indexer import _api
    from activity import activity
    from batch import Batch, digest
    from graph import launches
    from native import check_lse, fused_map, linear_pages, save
    from sweep import measure

    def file(suffix):
        return args.out / (stem + suffix + ".json")

    sidecars = {"work": ".work", "graph": ".graph", "b1_graph": ".b1.graph", "activity": ".activity"}
    if args.resume and file("").exists():
        saved = json.loads(file("").read_bytes())
        require(saved["status"] == "ok" and saved["environment"] == env
                and saved["intervention"] == intervention and saved["protocol_sha256"] == PROTOCOL
                and saved["driver_sha256"] == checksum(Path(__file__).read_bytes())
                and all(saved[name + "_sha256"] == checksum(file(ext).read_bytes())
                        for name, ext in sidecars.items()), "stale or incomplete development record")
        return
    require(not any(file(ext).exists() for ext in ("", *sidecars.values())), "use a fresh directory")
    case = Batch(b, k*1024, seed, rows=q, compact=True)
    row = case.nr - 1
    require(case.nr <= 4096 and case.first//4 > 49152, "expected one wholly sampled chunk")
    fixture = case.fixture_fingerprints()
    if loc == "linear":
        linear_pages(case)
    _, expected_weights = case.prepare()
    if passes == 7:
        expected_weights[row].zero_()
        tie_projection(case.prep)

    # The stock binding and ordinary count/map supply an independent reference
    # for both branches. Batch.validate also checks packing and score arithmetic.
    checked = case.validate()
    lse = check_lse(case)
    stock = Observer(_api._module())
    with patch.object(_api, "_module", lambda: stock):
        case.full()
    require(torch.equal(stock.weights, expected_weights), "unexpected head weights")
    unforced = stock.queued()
    require(unforced == ([row] if passes == 7 else []), "unexpected natural fallback")
    require(math.isfinite(float(stock.tau[row])), "invalid initial threshold")
    if passes == 7:
        winners = torch.arange(case.nkeys-512, case.nkeys, dtype=torch.int32, device="cuda")
        require(torch.equal(case.ids[row], winners), "wrong winners for the tied row")
    template = launches(case, full=True)
    ids = digest(case.ids)
    mapping = digest(case.counts, case.lens, case.local, case.extra)
    output = digest(case.out)
    weights = digest(stock.weights)
    require(case.out.dtype == torch.bfloat16, "unexpected output precision")

    observed = Observer(module)

    def verify():
        require(observed.queued() == [row] and observed.pdl == stock.pdl,
                "unexpected queue or launch mode")
        require(float(observed.tau[row]) == math.inf and torch.equal(observed.tau[:row], stock.tau[:row]),
                "threshold intervention leaked into another row")
        require(torch.equal(observed.counts[:row], stock.counts[:row])
                and 512 <= int(observed.counts[row]) <= 8192, "unexpected candidate counts")
        require(int(observed.state[row, 5]) == int(passes == 7), "unexpected EXACT pass count")
        require(digest(observed.weights) == weights and digest(case.ids) == ids
                and digest(case.counts, case.lens, case.local, case.extra) == mapping
                and digest(case.out) == output, "B1 disagrees with the unforced reference")

    case.count_and_map = lambda: fused_map(case)
    with patch.object(_api, "_module", lambda: observed):
        case.ids.fill_(-2)
        case.out.fill_(float("nan"))
        case.full()
        verify()
        require(check_lse(case) == lse, "forced and unforced LSE disagree")
        # EXACT reuses the failed row's counter. Its initial count follows
        # from the forced threshold, while the other counters survive intact.
        candidates = observed.counts[:row].tolist() + [0]
        require(all(512 <= c <= 8192 for c in candidates[:-1]), "unexpected SCAN counter")
        work = dict(batch=b, rows=q, length=case.length, seed=seed, design="B1", locality=loc,
                    candidates=dict(enumerate(candidates)), fallback={row: passes},
                    addresses=case.extra.tolist())
        actual = launches(case, full=True)
        geometry(template, actual, case.nr)
        result = dict(status="ok", environment=env, batch=b, rows_per_request=q, length=case.length,
                      design="B1", locality=loc, seed=seed, fixture_sha256=fixture, correctness=checked,
                      lse=lse, path=f"exact{passes}", score_passes=passes, forced_rows=1, forced_row=row,
                      zero_weights=passes == 7, unforced_queue=unforced, original_threshold=float(stock.tau[row]),
                      forced_threshold="+infinity", intervention=intervention, pdl=bool(stock.pdl),
                      ids_sha256=ids, map_sha256=mapping, output_sha256=output, weights_sha256=weights,
                      header_sha256=HEADER, patch_sha256=intervention["patch_sha256"],
                      driver_sha256=checksum(Path(__file__).read_bytes()), protocol_sha256=PROTOCOL)
        for arm in ("uninstrumented", "marked"):
            result[arm] = measure(case, checked, device, marked=arm == "marked")
            verify()
        labels = activity(case, result)
        verify()
        result.update(exact_state=observed.state[row].tolist(), collected=int(observed.counts[row]),
                      checks=dict(ids=True, pages=True, bf16=True, fp32_lse=True, causal=True, precision=True))

    kernels = [node for node in actual if node["kernel"] != "memset"]
    for node, label in zip(kernels, labels, strict=True):
        require(node["kernel"] in label["symbol"], "CUPTI and graph launch order disagree")
    for name, payload in (("work", work), ("graph", template), ("b1_graph", actual)):
        path = file(sidecars[name])
        save(path, payload)
        result[name + "_sha256"] = checksum(path.read_bytes())
    save(file(".activity"), dict(work_sha256=result["work_sha256"], graph_sha256=result["graph_sha256"],
                                 b1_graph_sha256=result["b1_graph_sha256"], kernels=labels,
                                 replay_checked=True, intervention=intervention))
    result["activity_sha256"] = checksum(file(".activity").read_bytes())
    save(file(""), result)


if __name__ == "__main__":
    main()
