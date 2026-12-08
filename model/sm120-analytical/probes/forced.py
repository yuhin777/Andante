"""Isolated four- and seven-pass EXACT controls for the development split."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
from unittest.mock import patch


# E2 stage mask. Role zero uses the original FlashInfer device header.
SAMPLE, SCAN, EXACT, RESIDENT, TAU, FINALIZE, ROWS = (1 << i for i in range(7))
BINDING = "9e1cb04e0892bc1d0e67cf2d941ae4de0f364926708739437527ca76b0e80204"
HEADER = "94d4f8eaffed51dd165b0c9dcc1f62c5e565691d673974ac982408deca752361"
PATCH = "0d2cb705265efd56c5bcfec449bfdd91c13bf55669c8dd5a43d7e39459a2dcc8"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def staged_binding(csrc, path, output):
    """Apply the E2 binding hunks to a private copy. Never patch the installed sources."""
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == PATCH, "unrecognized E2 patch")
    output.mkdir(parents=True, exist_ok=True)
    binding = output/"binding.cu"
    for name, expected in (("binding.cu", BINDING), ("sm120_dsa_indexer.cuh", HEADER)):
        raw = (csrc/name).read_bytes()
        require(sha256(raw).hexdigest() == expected, f"unrecognized source {name}")
        (output/name).write_bytes(raw)
    hunks, _ = payload.split(b"--- a/sm120_dsa_indexer.cuh\n", 1)
    subprocess.run(["patch", "-s", "-p1"], input=hunks, cwd=output, check=True)
    require(sha256((output/"sm120_dsa_indexer.cuh").read_bytes()).hexdigest() == HEADER,
            "stock header changed")
    return binding.resolve()


def build(path, output):
    from flashinfer.experimental.sm120_dsa_indexer import _api
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    binding = staged_binding(_api._CSRC, path, output)
    flags = current_compilation_context.get_nvcc_flags_list(supported_major_versions=[12])
    return gen_jit_spec(
        "andante_e2_stock_" + sha256(binding.read_bytes()).hexdigest()[:12],
        [binding], extra_cuda_cflags=[*flags, "-O3", "-Xptxas=-uumn", "-DP2_ROLE=0"],
        extra_include_paths=[binding.parent, _api._CSRC],
        extra_ldflags=["-lcuda"], use_fast_math=False,
    ).build_and_load()


def experiment(case, module, passes, seed, locality, env, out, stem):
    import torch
    from flashinfer.experimental.sm120_dsa_indexer import _api
    from native import fused_map, save
    from batch import digest
    from run import summarize

    require(case.nr <= 4096 and case.first//4 > 49152, "one fully sampled chunk required")
    row = case.nr-1
    _, weights = case.prepare()
    if passes == 7:
        weights[row].zero_()
    # First get stock winners for the exact same inputs without a threshold intervention.
    case.select(weights)
    reference = case.ids.clone()
    case.count_and_map()
    reference_map = digest(case.counts, case.lens, case.local, case.extra)
    if passes == 7:
        expected = torch.arange(case.nkeys-512, case.nkeys, device="cuda", dtype=torch.int32)
        require(torch.equal(reference[row], expected), "all-zero row must keep the largest IDs")

    captured = []

    class Capture:
        def run(self, *args):
            captured.append(args)

    with patch.object(_api, "_module", return_value=Capture()):
        case.select(weights)
    require(len(captured) == 1 and len(captured[0]) == 33, "unexpected indexer ABI")
    a = captured[0]
    require(a[31] and a[20].data_ptr() == case.ids.data_ptr(), "unexpected route or ID storage")
    tau, counts, scratch, queue, sizes, state = (a[i] for i in (13, 14, 16, 18, 19, 23))

    def run(stages):
        module.configure(stages, 0, case.nkeys, 0, 0, 0, 0, False, 0)
        module.run(*a)

    case.ids.fill_(-2)
    run(ROWS | RESIDENT | SAMPLE | TAU | SCAN | FINALIZE | EXACT)
    require(torch.equal(case.ids, reference), "E2 stock binding disagrees with production")
    unforced = queue[0, :int(sizes[0])].tolist()
    require(int(sizes[1]) == 0, "secondary fallback in stock execution")
    case.ids.fill_(-2)
    run(ROWS | SAMPLE | TAU)
    original = float(tau[row])
    tau[row] = float("inf")
    run(SCAN | FINALIZE)
    require(int(sizes[0]) == 1 and int(queue[0, 0]) == row and int(sizes[1]) == 0,
            "expected exactly the forced final row in the fallback queue")
    before = state[row].clone()
    candidates = counts.tolist()
    require(candidates[row] == 0 and all(512 <= c <= 8192 for c in candidates[:-1]),
            "unexpected SCAN counters")
    # The forced threshold precludes every finite score. The value reset by
    # finalize is also zero. Other rows kept their original SCAN counters.
    run(EXACT)
    require(torch.equal(case.ids, reference), "forced winners disagree with stock")
    after = state[row].tolist()
    require(4 + 3*int(bool(after[5])) == passes, "unexpected score-pass count")
    require(int(sizes[1]) == 0, "secondary fallback after exact collection")
    fused_map(case)
    require(digest(case.counts, case.lens, case.local, case.extra) == reference_map,
            "fused mapping disagrees with stock")
    work = dict(batch=case.batch, rows=case.rows, length=case.length, seed=seed,
                design="B1", locality=locality, candidates=dict(enumerate(candidates)),
                fallback={row: passes}, addresses=case.extra.tolist())
    save(out/(stem+".work.json"), work)

    def restore():
        queue[0, 0] = row
        sizes[0] = 1
        sizes[1] = 0
        state[row].copy_(before)
        scratch[row, :2048].zero_()
        counts[row] = 0
        case.ids[row].fill_(-2)

    restore()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    start, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
    with torch.cuda.graph(graph):
        start.record()
        run(EXACT)
        end.record()
    samples = []
    for rep in range(-3, 21):
        restore()
        graph.replay()
        end.synchronize()
        if rep >= 0:
            samples.append(start.elapsed_time(end)*1000)
        require(int(sizes[1]) == 0 and torch.equal(case.ids, reference),
                f"replay {rep} did not produce stock winners")
    save(out/(stem+".json"),
         dict(status="ok", environment=env, batch=case.batch, rows_per_request=case.rows,
              length=case.length, seed=seed, design="B1", locality=locality, forced_row=row,
              forced_threshold="+infinity", original_threshold=original,
              zero_weights=passes == 7, unforced_queue=unforced, score_passes=passes,
              pdl=bool(a[32]), exact_state=after, visible=case.nkeys,
              collected=int(counts[row]), ids_sha256=digest(reference), map_sha256=reference_map,
              weights_sha256=digest(weights), header_sha256=HEADER, patch_sha256=PATCH,
              work_sha256=sha256((out/(stem+".work.json")).read_bytes()).hexdigest(),
              exact=summarize(samples)))


def cases(protocol):
    group = protocol["development"]["fresh"]
    for b, q, k, loc in itertools.product(*(group[x] for x in ("batch", "rows", "context_k", "locality"))):
        if k*1024-q > 4*49152:
            yield f"b{b}-q{q}-h{k}k-{loc}", b, q, k, loc, group["seed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--patch", required=True, type=Path)
    parser.add_argument("--only", help="One development shape, e.g. b2-q64-h224k-random")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    import gc
    import torch
    from native import linear_pages
    from batch import Batch
    import reference as ref

    torch.backends.cuda.matmul.allow_tf32 = False
    env = ref.metadata()
    require(env["gpu"] == "NVIDIA GeForce RTX 5090" and env["sms"] == 170, "wrong device")
    module = build(args.patch, args.out/"e2-stock")
    if args.build_only:
        return
    protocol = json.loads((Path(__file__).resolve().parents[1]/"protocol.json").read_text())
    selected = [r for r in cases(protocol) if not args.only or r[0] == args.only]
    require(selected, "unknown development shape")
    with torch.inference_mode():
        for tag, b, q, k, locality, seed in selected:
            case = Batch(b, k*1024, seed, rows=q, compact=True)
            if locality == "linear":
                linear_pages(case)
            for passes in (4, 7):
                stem = f"B1-{tag}-exact{passes}"
                print(stem, flush=True)
                experiment(case, module, passes, seed, locality, env, args.out, stem)
            del case
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
