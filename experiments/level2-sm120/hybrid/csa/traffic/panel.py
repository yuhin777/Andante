"""Build panel.cu from the retained x4 fixture and FlashInfer's MG layout.

Run python3 panel.py beside kernels.cu and include/. The baseline, retained
double-panel kernel, and both W_FP8 parities are unchanged. Only the KV
storage and the producer/consumer schedule differ in the third kernel.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADER = ROOT / "include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/smem_layout.cuh"


def edit(text, before, after, count=1):
    found = text.count(before)
    if found != count:
        raise ValueError(f"Expected {count} occurrences of {before!r}, found {found}")
    return text.replace(before, after)


def single_layout():
    src = HEADER.read_text()
    begin = src.index("// MG (multi-group) layout:")
    end = src.index("// swapAB (warp specialized)", begin)
    layout = src[begin:end].replace("SmemLayoutMG", "PanelLayout").replace("SmemPtrsMG", "PanelPtrs")
    layout = edit(layout, "  static constexpr size_t OFF_KV1 = OFF_KV0 + SMEM_KV_BUF;\n", "")
    layout = edit(layout, "OFF_KV_SC0 = OFF_KV1 +", "OFF_KV_SC0 = OFF_KV0 +")
    layout = edit(layout, "  static constexpr size_t OFF_KV_SC1 = OFF_KV_SC0 + SMEM_KV_SCALE_BUF;\n", "")
    layout = edit(layout, "OFF_REDUCE = OFF_KV_SC1 +", "OFF_REDUCE = OFF_KV_SC0 +")
    layout = edit(layout, "SMEM_MBAR_KV = 2 * sizeof(uint64_t)", "SMEM_MBAR_KV = sizeof(uint64_t)")
    layout = edit(layout, "? 2 * TILE_BI * sizeof(uint64_t)", "? TILE_BI * sizeof(uint64_t)")
    # Remove the slot arguments so no future caller can overrun the panel.
    for name in ("kv_buf", "kv_scale_buf", "mbar_kv"):
        layout = edit(layout, name + "(int i)", name + "()")
    layout = edit(layout, " + i * LMG::SMEM_KV_BUF", "")
    layout = edit(layout, " + i * LMG::SMEM_KV_SCALE_BUF", "")
    return edit(layout, "LMG::OFF_MBAR_KV) + i;", "LMG::OFF_MBAR_KV);")


def single_kernel(body):
    body = edit(body, "retained_", "single_panel_", 3)
    body = edit(body, "SmemPtrsMG", "PanelPtrs")
    body = edit(body, "SmemLayoutMG", "PanelLayout", 3)
    body = edit(body, "BulkReady::init_slots<2>", "BulkReady::init_slots<1>")
    body = edit(body, "int logical_ti, int buf, int staged", "int logical_ti, int staged")
    body = edit(body, "addresses[buf * BI + io_tid]", "addresses[io_tid]")
    body = edit(body, "AddressReady::publish(buf)", "AddressReady::publish(logical_ti & 1)")
    start = body.index("    int staged = load_idx(0);")
    end = body.index("    // ── Math warps", start)
    body = body[:start] + """    int staged = load_idx(0);
#pragma unroll 1
    for (int ti = 0; ti < loop_bound; ti++) {
      issue_tile(ti, staged);
      // Prefetch the next ID into a register. The next scale, address and
      // bulk stores all wait until the last transposed XV read has retired.
      staged = load_idx(ti + 1);
      Fp8PrefillSync::KvFree<IO_THREADS, MATH_THREADS>::acquire(ti & 1);
    }

""" + body[end:]
    body = edit(body, "this slot two tiles later", "the panel on the next tile")
    body = edit(body, "addresses[(ti & 1) * BI + qk_nb + gid]", "addresses[qk_nb + gid]")
    body = edit(body, "Layout::OFF_KV0 % 16 == 0 &&\n                      Layout::OFF_KV1 % 16 == 0",
                "Layout::OFF_KV0 % 16 == 0")
    body = edit(body, "const int next_phase = ((ti + 1) >> 1) & 1;",
                "// One bulk barrier advances once per tile, across both caches.\n"
                "        const int next_phase = (ti + 1) & 1;")
    for name, arg, count in [
        ("kv_buf", "buf", 3), ("kv_buf", "ti & 1", 1), ("kv_buf", "0", 1),
        ("kv_scale_buf", "buf", 5), ("kv_scale_buf", "ti & 1", 5),
        ("mbar_kv", "buf", 4), ("mbar_kv", "0", 2), ("mbar_kv", "(ti + 1) & 1", 1),
    ]:
        body = edit(body, f"sm.{name}({arg})", f"sm.{name}()", count)
    # Alternate named handoffs by logical tile, independently of physical storage.
    for event in ("AddressReady::wait", "MATH_THREADS>::acquire", "MATH_THREADS>::release"):
        if body.count(event + "(ti & 1)") != 1:
            raise ValueError(event)
    return body


DISPATCH = r"""
namespace {
struct AttnPlan {
    const void* kernel;
    int bytes;
};

AttnPlan plan_for(int variant) {
    constexpr auto mt = ModelType::DSV4;
    constexpr auto md = QkComputeMode::BF16;
    using Double = SmemLayoutMG<mt,md>;
    using Single = PanelLayout<mt,md>;
    static_assert(Double::TOTAL == 97936 && Single::TOTAL == 67208);
    static_assert(Double::TOTAL - Single::TOTAL ==
                  Single::SMEM_KV_BUF + Single::SMEM_KV_SCALE_BUF +
                  Single::SMEM_KV_ADDRESS + Single::SMEM_MBAR_KV);
    static_assert(Single::SMEM_KV_BUF >= HPB * KVCacheTraits<mt>::D_V * sizeof(bf16));
    static_assert(Single::OFF_KV_ADDRESS % alignof(const uint8_t*) == 0 && Single::OFF_MBAR_KV % 8 == 0);
    static_assert(BLOCK_THREADS == 384);
    switch (variant) {
    case 0: return {reinterpret_cast<const void*>(sparse_mla_prefill_mg_dual_kernel<mt,md,64,0,0,2>), Double::TOTAL};
    case 1: return {reinterpret_cast<const void*>(retained_dual_kernel<4,mt,md,64,0,0,2>), Double::TOTAL};
    case 2: return {reinterpret_cast<const void*>(single_panel_dual_kernel<4,mt,md,64,0,0,2>), Single::TOTAL};
    // Reserve the remaining selector, descriptor and rank footprint.
    // The unused bytes exercise the resident allocation, with no synthetic traffic.
    case 3: return {reinterpret_cast<const void*>(single_panel_dual_kernel<4,mt,md,64,0,0,2>), 94856};
    case 4: return {reinterpret_cast<const void*>(single_panel_dual_kernel<4,mt,md,64,0,0,2>), 101000};
    default: return {nullptr, 0};
    }
}
}  // namespace

extern "C" int attn_attrs(int variant, int* out) {
    auto [kernel, bytes] = plan_for(variant);
    if (!kernel || !out) return int(cudaErrorInvalidValue);
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return int(e);
    cudaFuncAttributes attrs{};
    e = cudaFuncGetAttributes(&attrs, kernel);
    if (e != cudaSuccess) return int(e);
    int active = 0;
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, BLOCK_THREADS, bytes);
    if (e != cudaSuccess) return int(e);
    out[0] = attrs.numRegs;
    out[1] = bytes;
    out[2] = int(attrs.localSizeBytes);
    out[3] = int(attrs.sharedSizeBytes);
    out[4] = active;
    return 0;
}

"""


def main():
    src = (ROOT / "kernels.cu").read_text()
    begin = src.index("// Shared MG implementation")
    end = src.index("// The kernel definitions above")
    launch = src[src.index('extern "C" int attn('):]
    start = launch.index("    constexpr auto mt")
    stop = launch.index("    cudaError_t e=")
    launch = launch[:start] + """    auto [kernel, bytes] = plan_for(variant);
    if (!kernel) return int(cudaErrorInvalidValue);
""" + launch[stop:]
    compiled = src[:end] + single_layout() + single_kernel(src[begin:end]) + DISPATCH + launch
    (ROOT / "panel.cu").write_text(compiled)


if __name__ == "__main__":
    main()
