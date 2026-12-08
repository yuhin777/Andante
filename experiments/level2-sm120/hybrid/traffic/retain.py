"""Generate the archived rotary-retention specialization from pinned headers."""
from pathlib import Path

root = Path(__file__).resolve().parent
headers = root / "include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill"
mg = (headers / "prefill_mg.cuh").read_text()
xv = (headers / "xv_rope_mma.cuh").read_text()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def between(text, start, end):
    first = text.index(start)
    return text[first:text.index(end, first)]


# Model the prefetch and the row addresses supplied to ldmatrix.trans. Test all
# 4096 BF16 values, including the high halves of the prefetch registers.
def check_layout(matrices):
    words = {}
    for warp in range(8):
        for lane in range(32):
            row = 8 * warp + lane // 4
            for k in range(8):
                pair = 4 * k + lane % 4
                addr = 32 * row + (pair ^ (4 * (row % 8)))
                assert 0 <= addr < 2048 and addr not in words
                words[addr] = (row, 2 * pair)
    seen = set()
    for warp in range(8):
        for base in range(0, 64, matrices * 8):
            for m in range(matrices):
                for lane in range(32):
                    for half in range(2):
                        src = 8 * m + (lane % 4) * 2 + half
                        col = lane // 4
                        addr = 32 * (base + src) + 4 * (warp ^ (src % 8)) + col // 2
                        row, dim = words[addr]
                        value = (row, dim + col % 2)
                        assert value == (base + src, 8 * warp + col)
                        seen.add(value)
    assert len(seen) == 4096


for matrices in (2, 4):
    check_layout(matrices)

# Copy just the dynamic dual-cache implementation and wrapper under new names.
# Retain the license notices on the source fragments copied into the output.
impl = between(mg, "// Shared MG implementation", "// Single-cache __global__ wrapper.")
wrapper = between(mg, "// Dual-cache __global__ wrapper.", "// Dual-cache full-tile wrapper")
impl = once(impl, "template <ModelType MT,", "template <int MATRICES, ModelType MT,")
impl = once(impl, "void prefill_mg_impl(", "void retained_impl(")
wrapper = once(wrapper, "template <ModelType MT,", "template <int MATRICES, ModelType MT,")
wrapper = once(wrapper, "sparse_mla_prefill_mg_dual_kernel(", "retained_dual_kernel(")
wrapper = once(wrapper, "prefill_mg_impl<MT,", "retained_impl<MATRICES, MT,")
# The original helper already packs the BF16 weights and synchronizes every
# math warp. Reuse those statements and the exact two-group MMA update.
helper = xv[xv.index("void xv_rope_mma_mg("):]
weights = between(helper, "  constexpr int GROUP_STRIDE", "  int n_start =")
mma = between(helper[helper.index("    uint32_t b1 ="):], "#pragma unroll", "  }\n  // No trailing")
patch = r"""
        static_assert(MT == ModelType::DSV4 && KV::D_ROPE == 64 && BI == 64);
        static_assert(N_MATH_WARPS == 8 && ENTRIES_PER_WARP == 8);
        static_assert(MATRICES == 2 || MATRICES == 4);
        using Layout = SmemLayoutMG<MT, QkMode>;
        static_assert(Layout::SMEM_KV_BUF >= 8192 && Layout::OFF_KV0 % 16 == 0 &&
                      Layout::OFF_KV1 % 16 == 0);

        // The existing math barrier above retires all FP8 XV readers. Each
        // producer owns eight packed BF16 pairs of token qk_nb + gid.
        auto* tile = reinterpret_cast<uint32_t*>(kv_smem);
        const int row = qk_nb + gid;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          tile[row * 32 + ((4 * j + tid) ^ (4 * gid))] = rope_pf.b[j / 2][j % 2];

        // Publish both tiles with the existing weight barrier.
        constexpr int N_HG = MG_N_HG;
        auto& w_grp = p;
        auto* weight_smem = reinterpret_cast<bf16*>(sm.w_fp8());
""" + weights + r"""
        // Each 8-lane group supplies eight consecutive row addresses. After
        // transposition, lane (gid,tid) holds adjacent tokens at dim 8*warp+gid.
#pragma unroll
        for (int base = 0; base < BI; base += 8 * MATRICES) {
          const int src = lane & (8 * MATRICES - 1);
          const auto* ptr = tile + 32 * (base + src) + 4 * (mwarp ^ (src & 7));
          const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
          uint32_t b[MATRICES];
          if constexpr (MATRICES == 2) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b[0]), "=r"(b[1]) : "r"(addr) : "memory");
          } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                         : "r"(addr) : "memory");
          }
#pragma unroll
          for (int part = 0; part < MATRICES / 2; ++part) {
            int k_base = base + 16 * part;
            uint32_t b0 = b[2 * part], b1 = b[2 * part + 1];
""" + mma + """
          }
        }
        // All transposed reads precede this warp's KvFree arrival. IO cannot
        // reacquire the slot until all eight reader warps have arrived.
"""
anchor = impl.index("// ── XV rope BF16 MMA")
a = impl.index("        auto addresses =", anchor)
b = impl.index("      }\n      Fp8PrefillSync::KvFree", a)
assert "bar_sync_t<Fp8PrefillSync::MATH, MATH_THREADS>();" in impl[anchor:a]
assert "xv_rope_mma_mg<" in impl[a:b]
impl = impl[:a] + patch + impl[b:]
license_text = xv[:xv.index("#pragma once")]
prefix = (root / "prefix.cuh").read_text()
(root / "kernels.cu").write_text(prefix + license_text + impl + wrapper + (root / "invoke.cu").read_text())
