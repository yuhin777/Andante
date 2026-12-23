"""CSA fixture and independent oracles adapted from the 2026-11-30 baseline archive."""

import hashlib
import math
import platform
import subprocess
from pathlib import Path

import flashinfer
import pynvml
import torch
import triton
import triton.language as tl
from flashinfer.dsa_indexer import dsa_indexer_det_topk
from flashinfer.mla import trtllm_batch_decode_sparse_mla_dsv4

PIN = "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"
SOURCES = {
    "dsa_indexer.py": "f84b94b53b0a10c773bb9fd2a747e9e86f2d127293c21e5517770c0cbaa5628a",
    "experimental/sm120_dsa_indexer/_api.py": "38fcc235f65578aaf500101fbc4f0ff30d12bf0d3dd09f3bd446aed487550e86",
    "experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh": "94d4f8eaffed51dd165b0c9dcc1f62c5e565691d673974ac982408deca752361",
    "mla/_core.py": "fb1bf80b172718fc7fc25ec0c0d4cb292e6847923e88c1df84339e39b0348524",
}
HEADS, TOPK, WINDOW, PAGE = 64, 512, 128, 64
GPU = "cuda"


@triton.jit
def count_ids(ids, counts, K: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, K)
    tl.store(counts + row, tl.sum((tl.load(ids + row * K + lane) >= 0).to(tl.int32), 0))


@triton.jit
def map_ids(
    ids,
    counts,
    main_pages,
    extra_pages,
    local_slots,
    extra_slots,
    local_counts,
    first_q,
    K: tl.constexpr,
    W: tl.constexpr,
    P: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.load(counts + row)
    lane = tl.arange(0, K)
    logical = tl.load(ids + row * K + lane)
    valid = (lane < n) & (logical >= 0)
    page = tl.load(extra_pages + logical // P, mask=valid, other=0)
    tl.store(extra_slots + row * K + lane, tl.where(valid, page * P + logical % P, -1))
    window_lane = tl.arange(0, W)
    end = first_q + row + 1
    length = tl.minimum(end, W)
    token = end - length + window_lane
    page = tl.load(main_pages + token // P, mask=window_lane < length, other=0)
    slot = tl.where(window_lane < length, page * P + token % P, -1)
    tl.store(local_slots + row * W + window_lane, slot)
    tl.store(local_counts + row, length)


def gen(seed):
    return torch.Generator(device=GPU).manual_seed(seed)


def int32(*values):
    return torch.tensor(values, dtype=torch.int32, device=GPU)


def index_inputs(rows, nkeys, offset, seed):
    stream = gen(seed)

    def packed(shape):
        data = torch.randint(
            256, (*shape, 64), generator=stream, dtype=torch.uint8, device=GPU
        )
        scales = torch.randint(
            127, 129, (*shape, 4), generator=stream, dtype=torch.uint8, device=GPU
        )
        return data, scales

    q, qs = packed((rows, HEADS))
    k, ks = packed((nkeys,))
    weights = (
        torch.randint(-2, 3, (rows, HEADS), generator=stream, device=GPU)
        .float()
        .mul_(0.5)
    )
    return dict(
        q=q,
        k=k,
        q_scales=qs,
        k_scales=ks,
        weights=weights,
        q_bounds=int32(0, rows),
        k_bounds=int32(0, nkeys),
        offset=torch.tensor([offset], dtype=torch.int64, device=GPU),
    )


def index(x, ids, counts, scores=None):
    dsa_indexer_det_topk(
        x["q"],
        x["k"],
        x["weights"],
        x["q_bounds"],
        x["k_bounds"],
        top_k=TOPK,
        backend="sm120",
        ratio=4,
        q_causal_offsets=x["offset"],
        k_scale=x["k_scales"].view(torch.int32).squeeze(-1),
        q_scale=x["q_scales"].view(torch.int32).squeeze(-1),
        indices=ids,
        scores=scores,
        return_scores=scores is not None,
    )
    count_ids[(ids.shape[0],)](ids, counts, TOPK)


def dequant_index(data, scales):
    # Independent of FlashInfer: packed low nibble first, four E8M0 groups of 32.
    code = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    magnitude = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64, device=GPU
    )
    values = magnitude[(code & 7).long()] * torch.where(code < 8, 1.0, -1.0)
    return values * torch.exp2(scales.double() - 127).repeat_interleave(32, dim=-1)


def ordered_head_scores(dots, weights):
    # The pinned SM120 epilogue assigns a pair of heads to each of four
    # lanes, then accumulates eight tiles and applies two shuffle additions.
    r, _, n = dots.shape
    products = (dots * weights[:, :, None].double()).reshape(r, 8, 4, 2, n)
    even = products[:, :, :, 0]
    odd = products[:, :, :, 1].float().double()
    pairs = (even + odd).float()
    partial = torch.zeros_like(pairs[:, 0])
    for tile in range(8):
        partial = partial + pairs[:, tile]
    return (partial[:, 0] + partial[:, 1]) + (partial[:, 2] + partial[:, 3])


def check_index(x, ids, counts, scores, offset, arithmetic=None, *, collector=None):
    rows, nkeys = ids.shape[0], x["k"].shape[0]
    keys = dequant_index(x["k"], x["k_scales"])
    expected = torch.full_like(ids, -1)
    expected_scores = torch.full_like(scores, -torch.inf)
    expected_counts = []
    # Reverse logical order before a stable score sort: higher logical ID wins ties.
    for lo in range(0, rows, 4):
        sl = slice(lo, min(lo + 4, rows))
        query = dequant_index(x["q"][sl], x["q_scales"][sl])
        dots = (query @ keys.T).clamp_min_(0)
        exact = (dots * x["weights"][sl, :, None].double()).sum(dim=1)
        value = exact if arithmetic is None else ordered_head_scores(dots, x["weights"][sl])
        if collector is not None:
            # Replay the full ordered FP32 stream before applying the causal mask.
            collector.add(lo, value, ids, heads=HEADS, ratio=4)
        if arithmetic is not None:
            assert torch.equal(dots, dots.float().double())
            arithmetic["max_score_difference_vs_fp64"] = max(
                arithmetic.get("max_score_difference_vs_fp64", 0),
                float((value.double() - exact).abs().max()))
        for i, row in enumerate(range(sl.start, sl.stop)):
            visible = min(nkeys, max(0, (offset + row + 1) // 4))
            n = min(TOPK, visible)
            expected_counts.append(n)
            if n:
                order = torch.argsort(
                    value[i, :visible].flip((0,)), descending=True, stable=True
                )
                selected = torch.sort(visible - 1 - order[:n]).values
                if arithmetic is not None:
                    exact_order = torch.argsort(exact[i, :visible].flip((0,)),
                                                descending=True, stable=True)
                    math_ids = visible - 1 - exact_order[:n]
                    changed = int((~torch.isin(selected, math_ids)).sum())
                    arithmetic["winner_substitutions_vs_fp64"] = (
                        arithmetic.get("winner_substitutions_vs_fp64", 0) + changed)
                expected[row, :n] = selected.int()
                expected_scores[row, :n] = value[i, selected].float()
    torch.testing.assert_close(ids, expected, atol=0, rtol=0)
    torch.testing.assert_close(scores, expected_scores, atol=0, rtol=0)
    torch.testing.assert_close(counts, int32(*expected_counts), atol=0, rtol=0)
    return expected


def page_table(nitems, seed):
    return torch.randperm(
        math.ceil(nitems / PAGE), dtype=torch.int32, device=GPU, generator=gen(seed)
    )


def verify_map(ids, counts, main_pages, extra_pages, local, extra, lens, first):
    # Scalar CPU oracle shares neither code nor arithmetic intrinsics with the mapper.
    rows = []
    it = zip(
        ids.cpu().tolist(),
        counts.cpu().tolist(),
        local.cpu().tolist(),
        extra.cpu().tolist(),
        lens.cpu().tolist(),
        strict=True,
    )
    main_table, extra_table = main_pages.cpu().tolist(), extra_pages.cpu().tolist()

    def translate(i, table):
        page, token = divmod(i, PAGE)
        assert table[page] >= 0, f"logical page {page} is outside resident history"
        return table[page] * PAGE + token

    for row, (all_ids, n, local_row, extra_row, window_len) in enumerate(it):
        end = first + row + 1
        start = max(0, end - WINDOW)
        ids_row = all_ids[:n]
        expected_main = [translate(i, main_table) for i in range(start, end)]
        expected_extra = [translate(i, extra_table) for i in ids_row]
        assert window_len == end - start and local_row == expected_main + [-1] * (
            WINDOW - window_len
        )
        assert extra_row == expected_extra + [-1] * (TOPK - n)
        rows.append(
            dict(
                query_row=row,
                absolute_q=end - 1,
                valid_count=n,
                global_ids=ids_row,
                global_slots=expected_extra,
                local_slots=expected_main,
                window_start=start,
                window_end_exclusive=end,
            )
        )
    return rows


def allocated(rows):
    def i32(*shape):
        return torch.empty(shape, dtype=torch.int32, device=GPU)

    return (i32(rows, TOPK), i32(rows), i32(rows, WINDOW), i32(rows, TOPK), i32(rows))


def boundary_checks():
    outcomes = []
    # Include initial partial compression, the SWA saturation point, and tie at k+1.
    for first, rows, nkeys in [
        (0, 8, 2),
        (125, 6, 40),
        (2043, 12, 520),
        (2061, 4, 511),
    ]:
        x = index_inputs(rows, nkeys, first, 917 + first)
        x["k"].zero_()
        ids, counts, local, extra, lens = allocated(rows)
        scores = torch.empty_like(ids, dtype=torch.float32)
        index(x, ids, counts, scores)
        expected = check_index(x, ids, counts, scores, first)
        mp, ep = page_table(first + rows, 22), page_table(nkeys, 33)
        map_ids[(rows,)](
            ids, counts, mp, ep, local, extra, lens, first, TOPK, WINDOW, PAGE
        )
        trace = verify_map(expected, counts, mp, ep, local, extra, lens, first)
        outcomes.append(
            dict(
                first_query=first,
                resident_keys=nkeys,
                visible=[min(nkeys, (first + i + 1) // 4) for i in range(rows)],
                counts=[r["valid_count"] for r in trace],
                window_lengths=lens.cpu().tolist(),
                tail_first_ids=ids[-1, :3].tolist(),
            )
        )
    return outcomes


def cache_pool(nitems, seed, packed=None, oracle_device=GPU):
    # Build each page in logical order; move complete pages into the physical pool.
    page_map = page_table(nitems, seed)
    pages = page_map.numel()
    if packed is None:
        packed = torch.empty(pages, 1, PAGE, 584, device=GPU, dtype=torch.uint8)
    logical_ref = torch.empty(pages, PAGE, 512, device=oracle_device, dtype=torch.bfloat16)
    stream = gen(seed + 1)
    for p in range(0, pages, 64):
        sl = slice(p, min(p + 64, pages))
        size = sl.stop - sl.start
        raw = (
            torch.randn(
                size, PAGE, 512, dtype=torch.float32, device=GPU, generator=stream
            )
            .mul_(0.25)
            .bfloat16()
        )
        groups = raw[..., :448].float().reshape(size, PAGE, 7, 64)
        exp = (groups.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil()
        scale = torch.exp2(exp)
        fp8 = (groups / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        payload = torch.empty(size, PAGE, 576, dtype=torch.uint8, device=GPU)
        payload[..., :448] = fp8.view(torch.uint8).flatten(-2)
        payload[..., 448:] = raw[..., 448:].contiguous().view(torch.uint8)
        footer = torch.zeros(size, PAGE, 8, dtype=torch.uint8, device=GPU)
        footer[..., :7] = (exp + 127).to(torch.uint8)
        page_bytes = torch.cat((payload.flatten(1), footer.flatten(1)), dim=1)
        packed[page_map[sl].long()] = page_bytes.view(size, 1, PAGE, 584)
        # Separate oracle consumes rounded logical vectors before physical placement.
        logical_ref[sl, :, :448] = (fp8.float() * scale[..., None]).flatten(-2)
        logical_ref[sl, :, 448:] = raw[..., 448:]
    return page_map, packed, logical_ref.flatten(0, 1)


def attention_oracle(q, main, compressed, rows, actual, sink=None, fp8_weight_check=False,
                     main_start=0):
    result = torch.empty_like(actual, dtype=torch.float32)
    if fp8_weight_check:
        magnitude = torch.empty_like(result)
    for offset in range(0, len(rows), 4):
        chunk = rows[offset : offset + 4]
        for row in chunk:
            i = row["query_row"]
            keys = torch.cat(
                (
                    main[row["window_start"] - main_start : row["window_end_exclusive"] - main_start],
                    compressed[row["global_ids"]],
                )
            ).float()
            logits = q[i, 0].float() @ keys.T * 512**-0.5
            if sink is not None:
                logits = torch.cat((logits, sink[:, None]), dim=-1)
            weight = logits.softmax(dim=-1)[:, : keys.shape[0]]
            result[i, 0] = weight @ keys
            if fp8_weight_check:
                magnitude[i, 0] = weight @ keys.abs()
    delta = actual.float() - result
    rms = float(delta.square().mean().sqrt())
    rel = rms / float(result.square().mean().sqrt())
    archive_bound = 0.005 + 0.03 * result.abs()
    archive_misses = int((delta.abs() > archive_bound).sum())
    if fp8_weight_check:
        # The kernel rounds tile-local softmax weights to E4M3 for XV. Preserve
        # the archive precision test and separately bound rare cancellation cases.
        scaled_bound = 0.005 + magnitude / 16
        assert torch.isfinite(actual).all() and (delta.abs() <= scaled_bound).all()
        assert archive_misses <= 0.0001 * result.numel()
    else:
        torch.testing.assert_close(actual.float(), result, atol=0.005, rtol=0.03)
    assert rel < 0.05, f"relative RMS error {rel}"
    return dict(
        max_abs=float(delta.abs().max()),
        rms=rms,
        relative_rms=rel,
        atol=0.005,
        rtol=0.03,
        relative_rms_limit=0.05,
        archive_tolerance_misses=archive_misses,
        elements=result.numel(),
        **(dict(fp8_weight_bound_violations=0, archive_miss_fraction_limit=0.0001)
           if fp8_weight_check else {}),
    )


def nvml_device(index=0):
    prop = torch.cuda.get_device_properties(index)
    uuid = f"GPU-{prop.uuid}"
    handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
    return prop, uuid, handle


def metadata():
    package = Path(flashinfer.__file__).resolve().parent
    for rel, sha in SOURCES.items():
        if hashlib.sha256((package / rel).read_bytes()).hexdigest() != sha:
            raise ValueError(f"installed {rel} differs from FlashInfer {PIN}")
    if (package.parent / ".git").exists():
        rev = subprocess.check_output(
            ["git", "-C", str(package.parent), "rev-parse", "HEAD"], text=True
        ).strip()
        if rev != PIN:
            raise ValueError(f"unexpected checkout {rev}")
    prop = torch.cuda.get_device_properties(0)
    if (prop.major, prop.minor) != (12, 0):
        raise ValueError(
            f"expected SM120 GPU, found {prop.name}, sm{prop.major}{prop.minor}"
        )
    pynvml.nvmlInit()
    try:
        prop, uuid, handle = nvml_device(0)
        board_memory_bytes = int(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
        board_memory_mib = board_memory_bytes // 1024**2
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode()
    finally:
        pynvml.nvmlShutdown()
    return dict(
        flashinfer_revision=PIN,
        verified_sources=SOURCES,
        flashinfer_path=str(package),
        gpu=prop.name,
        uuid=uuid,
        sms=prop.multi_processor_count,
        sm=[prop.major, prop.minor],
        l2_bytes=prop.L2_cache_size,
        total_memory_bytes=prop.total_memory,
        board_memory_bytes=board_memory_bytes,
        board_memory_mib=board_memory_mib,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        python=platform.python_version(),
        driver=driver,
    )
