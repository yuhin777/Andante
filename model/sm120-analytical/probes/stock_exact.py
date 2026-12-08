"""Collect full B1 development stress graphs using the stock SM120 indexer."""
import argparse
import gc
import json
import math
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .forced import HEADER, cases, require
    from .full_exact import PROTOCOL, SOURCES, Observer, checksum, geometry, tie_projection
else:
    from forced import HEADER, cases, require
    from full_exact import PROTOCOL, SOURCES, Observer, checksum, geometry, tie_projection


SIDECARS = {"work": ".work", "graph": ".graph", "b1_graph": ".b1.graph", "activity": ".activity"}
SWAPS = 96


def sample_plan(visible):
    """Pinned sample_count, chunk_of and tau_row for an aligned final query pair."""
    require(visible % 128 == 0, "unaligned request")
    tiles = visible // 128
    target = 1024
    by_rank = (64 * tiles + target - 1) // target
    sampled = min(tiles, 64, max(by_rank, min(32, max(8, tiles // 8))))
    positions = [16 * (chunk * tiles // sampled) + lane
                 for chunk in range(8 * sampled) for lane in range(16)]
    slots = len(positions)
    target = min(6144, max(target, (32 * visible + slots - 1) // slots))
    rank = (target * slots + visible - 1) // visible
    require(len(set(positions)) == slots and max(positions) < visible
            and 0 < rank < SWAPS < 512, "unexpected sample geometry")
    return positions, rank


def permute_history(case, positions):
    import torch
    from batch import digest

    winners = case.ids[-1].tolist()
    selected, sampled = set(winners), set(positions)
    end = case.first // 4
    require(len(selected) == 512 and min(selected) >= 0 and max(selected) < case.nkeys
            and winners == sorted(winners), "unexpected original winners")
    src = [i for i in winners if i < end and i not in sampled][:SWAPS]
    dst = [i for i in positions if i < end and i not in selected][:SWAPS]
    require(len(src) == len(dst) == SWAPS, "insufficient historical swap pairs")
    keys, scales = case.k[-case.nkeys:], case.ks[-case.nkeys:]
    before = digest(keys[:end], scales[:end])
    indices = torch.tensor(src + dst, device=keys.device)
    for tensor in (keys, scales):
        tensor[indices] = tensor[indices.roll(SWAPS)]
    return dict(swaps=SWAPS, source_ids=src, destination_ids=dst,
                history_before_sha256=before, history_after_sha256=digest(keys[:end], scales[:end]))


class SampleObserver(Observer):
    """Retain the untimed stock sample to check both the positions and the rank."""

    def run(self, *a):
        super().run(*a)
        require(a[10] == 1024, "unexpected sample target")
        self.sample, self.slots = a[15], a[24]


def evidence(case, stock, positions, rank, passes):
    import torch
    import reference as ref
    from batch import digest

    keys = ref.dequant_index(case.k[-case.nkeys:], case.ks[-case.nkeys:])
    query = ref.dequant_index(case.q_index[-1:], case.qs[-1:])
    dots = (query @ keys.T).clamp_min_(0)
    require(torch.equal(dots, dots.float().double()), "inexact FP4 dot products")
    scores = ref.ordered_head_scores(dots, stock.weights[-1:])[0]
    require(bool(torch.isfinite(scores).all()), "nonfinite reference scores")
    sample = scores[positions]
    require(int(stock.slots[-1]) == len(positions)
            and torch.equal(sample, stock.sample[-1, :len(positions)]), "stock SAMPLE disagrees")
    threshold = float(stock.tau[-1])
    require(math.isfinite(threshold) and float(sample.topk(rank).values[-1]) == threshold,
            "stock threshold disagrees with sampled rank")
    count = int((scores >= threshold).sum())
    if passes == 4:
        require(rank <= count < 512, "expected candidate underflow")
    else:
        winners = torch.arange(case.nkeys - 512, case.nkeys, dtype=torch.int32, device="cuda")
        require(count == case.nkeys and threshold == 0 and not bool(scores.any())
                and torch.equal(case.ids[-1], winners), "expected all-zero overflow and largest IDs")
    return dict(method="independent_ordered_scores", visible=case.nkeys, sample_slots=len(positions),
                sample_rank=rank, scores_sha256=digest(scores), threshold=threshold, initial_candidates=count)


def check_queue(observer, row, passes, diagnostics):
    size, secondary = observer.sizes[:2].tolist()
    queue = observer.queue[0, :size].tolist()
    threshold = float(observer.tau[row])
    diagnostics.update(queue=queue, size=size, secondary=secondary,
                       threshold=threshold if math.isfinite(threshold) else str(threshold))
    require(size == 1 and queue == [row] and secondary == 0 and math.isfinite(threshold),
            "expected only the final row in the stock queue and a finite threshold")
    diagnostics.update(need_ids=int(observer.state[row, 5]), collected=int(observer.counts[row]))
    require(diagnostics["need_ids"] == int(passes == 7) and 512 <= diagnostics["collected"] <= 8192,
            "unexpected EXACT path or collection count")


def collect(b, q, k, loc, seed, passes, result, diagnostics, device, file):
    import torch
    from flashinfer.experimental.sm120_dsa_indexer import _api
    from activity import activity
    from batch import Batch, digest
    from graph import launches
    from native import check_lse, fused_map, linear_pages, save
    from sweep import measure

    case = Batch(b, k * 1024, seed, rows=q, compact=True)
    row = case.nr - 1
    require(case.nr <= 4096 and case.first // 4 > 49152 and q % 4 == 0,
            "expected one aligned, wholly sampled chunk")
    result["fixture_sha256"] = case.fixture_fingerprints()
    if loc == "linear":
        linear_pages(case)
    positions, rank = sample_plan(case.nkeys)
    module = _api._module()
    base = Observer(module)
    with patch.object(_api, "_module", lambda: base):
        case.full()
    diagnostics["base_queue"] = base.queued()
    require(not diagnostics["base_queue"], "ordinary fixture already queued a row")
    expected_weights = base.weights.clone()

    def appended():
        return digest(*(t.reshape(b, case.nkeys, -1)[:, case.first // 4:] for t in (case.k, case.ks)))

    append_hash = appended()
    intervention = result["intervention"]
    if passes == 4:
        intervention.update(permute_history(case, positions))
    else:
        expected_weights[row].zero_()
        tie_projection(case.prep)

    stock = SampleObserver(module)
    with patch.object(_api, "_module", lambda: stock):
        case.full()
    check_queue(stock, row, passes, diagnostics)
    require(torch.equal(stock.weights, expected_weights) and appended() == append_hash,
            "unexpected weight or appended key change")
    proof = evidence(case, stock, positions, rank, passes)
    candidates = stock.counts[:row].tolist() + [proof["initial_candidates"]]
    require(all(512 <= c <= 8192 for c in candidates[:-1]), "unexpected ordinary SCAN count")
    ids = digest(case.ids)
    mapping = digest(case.counts, case.lens, case.local, case.extra)
    output = digest(case.out)
    weights = digest(stock.weights)
    require(case.out.dtype == torch.bfloat16, "unexpected output precision")

    def verify_outputs():
        require(digest(case.ids) == ids and digest(case.counts, case.lens, case.local, case.extra) == mapping
                and digest(case.out) == output and appended() == append_hash, "stock oracle mismatch")

    checked = case.validate()
    lse = check_lse(case)
    verify_outputs()
    template = launches(case, full=True)
    observed = Observer(module)

    def verify():
        check_queue(observed, row, passes, diagnostics)
        require(observed.pdl == stock.pdl and torch.equal(observed.tau, stock.tau)
                and torch.equal(observed.counts, stock.counts) and digest(observed.weights) == weights,
                "B1 indexer disagrees with B0")
        verify_outputs()

    case.count_and_map = lambda: fused_map(case)
    with patch.object(_api, "_module", lambda: observed):
        case.ids.fill_(-2)
        case.out.fill_(float("nan"))
        case.full()
        verify()
        require(check_lse(case) == lse, "B0 and B1 LSE disagree")
        work = dict(batch=b, rows=q, length=case.length, seed=seed, design="B1", locality=loc,
                    candidates=dict(enumerate(candidates)), fallback={row: passes}, addresses=case.extra.tolist())
        actual = launches(case, full=True)
        geometry(template, actual, case.nr)
        result.update(correctness=checked, lse=lse, queued_rows=1, queued_row=row, zero_weights=passes == 7,
                      threshold=proof["threshold"], initial_candidates=candidates[row], candidate_evidence=proof,
                      pdl=bool(stock.pdl), ids_sha256=ids, map_sha256=mapping, output_sha256=output,
                      weights_sha256=weights, appended_index_sha256=append_hash, base_queue=diagnostics["base_queue"])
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
        path = file(SIDECARS[name])
        save(path, payload)
        result[name + "_sha256"] = checksum(path.read_bytes())
    save(file(".activity"), dict(work_sha256=result["work_sha256"], graph_sha256=result["graph_sha256"],
                                 b1_graph_sha256=result["b1_graph_sha256"], kernels=labels,
                                 replay_checked=True, intervention=intervention))
    result["activity_sha256"] = checksum(file(".activity").read_bytes())
    save(file(""), dict(result, status="ok"))


def main():
    import pynvml
    import torch
    import reference as ref
    from flashinfer.experimental.sm120_dsa_indexer import _api
    from native import save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", help="One development shape, e.g. b2-q64-h224k-random")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--passes", type=int, choices=(4, 7))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    env = ref.metadata()
    require(__debug__ and env["gpu"] == "NVIDIA GeForce RTX 5090" and env["sms"] == 170,
            "expected assertions and RTX 5090")
    raw = (Path(__file__).resolve().parents[1] / "protocol.json").read_bytes()
    require(checksum(raw) == PROTOCOL, "unexpected development protocol")
    selected = [r for r in cases(json.loads(raw)) if not args.only or r[0] == args.only]
    require(selected, "unknown development case")
    for name, expected in SOURCES.items():
        require(checksum((_api._CSRC / name).read_bytes()) == expected, f"unrecognized source {name}")
    args.out.mkdir(parents=True, exist_ok=True)
    pynvml.nvmlInit()
    try:
        _, _, device = ref.nvml_device(0)
        with torch.inference_mode():
            for tag, b, q, k, loc, seed in selected:
                for passes in ([args.passes] if args.passes else [4, 7]):
                    stem = f"B1-{tag}-exact{passes}"
                    print(stem, flush=True)

                    def file(suffix):
                        return args.out / (stem + suffix + ".json")

                    kind = "sampled_history_permutation" if passes == 4 else "zero_last_weight_projection"
                    result = dict(environment=env, batch=b, rows_per_request=q, length=k * 1024, design="B1",
                                  locality=loc, seed=seed, path=f"exact{passes}", score_passes=passes,
                                  intervention=dict(kind=kind, stock_binary=True, source_sha256=SOURCES),
                                  header_sha256=HEADER, driver_sha256=checksum(Path(__file__).read_bytes()),
                                  protocol_sha256=PROTOCOL)
                    if args.resume and file("").exists():
                        saved = json.loads(file("").read_bytes())
                        require(saved["status"] == "ok" and all(saved[key] == v for key, v in result.items()
                                                               if key != "intervention")
                                and all(saved["intervention"][key] == v for key, v in result["intervention"].items())
                                and all(saved[name + "_sha256"] == checksum(file(ext).read_bytes())
                                        for name, ext in SIDECARS.items()), "stale or incomplete record")
                        continue
                    require(not any(file(ext).exists() for ext in ("", ".rejected", *SIDECARS.values())),
                            "use a fresh directory")
                    diagnostics = {}
                    try:
                        collect(b, q, k, loc, seed, passes, result, diagnostics, device, file)
                    except Exception as exc:
                        save(file(".rejected"), dict(status="rejected", stem=stem, diagnostics=diagnostics,
                                                     intervention=result["intervention"], error=repr(exc)))
                        raise
                    gc.collect()
                    torch.cuda.empty_cache()
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
