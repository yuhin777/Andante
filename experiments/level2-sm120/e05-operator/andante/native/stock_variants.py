"""Build matched SM120 baseline controls from a pinned, read-only FlashInfer tree.

Run python3 stock_variants.py FLASHINFER_ROOT LIBDIR --jobs 3 on the GPU host.
Use --reuse PREVIOUS_LIBDIR to import checked controls into a fresh directory.
Modified upstream headers exist only in per-arm temporary build directories.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

PIN = "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"
BASE = Path("flashinfer/attention/sparse_mla_sm120")
FP = BASE / "kernels/fp8_prefill"
HEADERS = {
    "prefill_mg.cuh": "6b00b65da4fc6f97dfd41c0a8d677ebb3d36202f9c6a2f78c410c351fc17931b",
    "xv_rope_mma.cuh": "557ca13ad1c149414e8c6357ea0f9b3702c4375fac143ff21e02d4b10c077255",
}
ORIGINAL = ("stock", "weights", "wave", "wave_weights", "weights_pair",
        "wave_weights_pair", "weights_pair_rowxor", "wave_weights_pair_rowxor")
VECTORS = ("stock_vec", "weights_pair_vec", "wave_weights_pair_vec")
ARMS = ORIGINAL + VECTORS
SOURCE = Path(__file__).resolve().with_name("stock.cu")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def edit(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Expected {count} occurrences of {old!r}")
    return text.replace(old, new)


def pinned(root):
    if (root / ".git").exists():
        rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
        if rev != PIN:
            raise ValueError("Wrong FlashInfer checkout")
    folder = root / "include" / FP
    for name, expected in HEADERS.items():
        if digest(folder / name) != expected:
            raise ValueError(f"Unexpected input header {name}")
    return {name: (folder / name).read_text() for name in HEADERS}


def generate(headers, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    flags = arm.split("_")
    mg, rope = headers["prefill_mg.cuh"], headers["xv_rope_mma.cuh"]
    if "vec" in flags:
        # This private specialization is built only with the stock launcher,
        # which value-initializes cold.mega. The harness checks Q alignment.
        wrapper = SOURCE.read_text()
        if "PrefillColdParams cold{};" not in wrapper or "cold.mega" in wrapper:
            raise ValueError("Vector Q staging requires a null mega transform")
        mg = edit(mg, "extern __shared__ char smem_raw[];",
                  "extern __shared__ __align__(16) char smem_raw[];")
        start = mg.rindex("#pragma unroll", 0, mg.index("      const bf16* q_base_g ="))
        end = mg.index("    // Preload Q rope", start)
        mg = mg[:start] + """    static_assert(MT == ModelType::DSV4 && QkMode == QkComputeMode::BF16);
    static_assert(MG_N_HG == 2 && HPB == 16 && VALID_HPB == 16 && MATH_THREADS == 256);
    static_assert(KV::D_QK == 512 && KV::D_NOPE == 448 && KV::D_ROPE == 64);
    static_assert(KV::Q_NOPE_BF16_STRIDE == 456);
    static_assert(SmemLayoutMG<MT, QkMode>::OFF_SCRATCH % 16 == 0);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const bf16* q_base_g = Q + ((size_t)s_i * NUM_HEADS + h_start + g * 16) * 512;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int idx = threadIdx.x + 256 * i;
        int h = idx / 64, d = (idx % 64) * 8;
        const bf16* src = q_base_g + h * 512 + d;
        bf16* dst = d < 448 ? sm.q_nope_bf16(g) + h * 456 + d
                            : sm.q_rope() + g * 16 * 64 + h * 64 + (d - 448);
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      }
    }
    bar_sync_t<2, 256>();

""" + mg[end:]
    if "wave" in flags:
        # Preserve two neighboring head CTAs per query. Enumerate rows inside
        # each wave across its active tile ordinals, including the 16-tile tail.
        mg = edit(mg, "  const int s_i = blockIdx.x / REPLICATE_H;", """  const int rank = blockIdx.x / REPLICATE_H;
  const int wave = rank / (170 * 8);
  const int within = rank % (170 * 8);
  const int active = wave == 24 ? 16 : 170;
  const int tile = wave * 170 + within % active;
  const int s_i = ((tile / 2) % 32) * 1024 + (tile / 64) * 16 +
                  (tile % 2) * 8 + within / active;""")
    if "weights" in flags:
        # Only the multi-group function consumes this transposed BF16 tile.
        first = rope.index("    group_weight[gid * BI + qk_nb + tid * 2]")
        prefix, multi = rope[:first], rope[first:]
        multi = edit(multi, " + qk_nb + tid * 2", " + (qk_nb ^ (gid * 8)) + tid * 2", 4)
        multi = edit(multi,
                     "ldmatrix_load_A_bf16(a0, a1, a2, a3, weight_smem + g * GROUP_STRIDE + k_base, BI, lane);",
                     """ldmatrix_x4(a0, a1, a2, a3, weight_smem + g * GROUP_STRIDE + (lane & 15)*BI +
          ((k_base + (lane >> 4)*8) ^ ((lane & 7)*8)));""")
        rope = prefix + multi
    if "pair" in flags:
        # Each even e0i and its successor are contiguous within a padded row.
        if "const int e0i = qk_nb + tid * 2, e1i = e0i + 1;" not in mg:
            raise ValueError("Unexpected pair alignment")
        for row in range(2):
            mg = edit(mg, f"""__nv_fp8_e4m3 f{row}0(ws{row}0 * si{row});
              __nv_fp8_e4m3 f{row}1(ws{row}1 * si{row});""",
                      f"__nv_fp8x2_e4m3 f{row}(make_float2(ws{row}0 * si{row}, ws{row}1 * si{row}));")
            mg = edit(mg, f"""p_vscale_fp8[wrow{row} * (BI + 16) + e0i] = f{row}0.__x;
              p_vscale_fp8[wrow{row} * (BI + 16) + e1i] = f{row}1.__x;""",
                      f"*reinterpret_cast<uint16_t*>(p_vscale_fp8 + wrow{row} * (BI + 16) + e0i) = f{row}.__x;")
    if "rowxor" in flags:
        mg = edit(mg, "USE_WFP8_ROW_XOR = DUAL_CACHE && (PAGE_BLOCK_SIZE_EXTRA == 2);",
                  "USE_WFP8_ROW_XOR = true;")
    return {"prefill_mg.cuh": mg, "xv_rope_mma.cuh": rope}


def build(root, dest, headers, arm):
    transformed = generate(headers, arm)
    lib = dest / f"{arm}.so"
    with tempfile.TemporaryDirectory(prefix="stock-sm120-") as tmp:
        overlay = Path(tmp)
        include = root / "include"
        shutil.copytree(include / BASE, overlay / BASE)
        for name, content in transformed.items():
            (overlay / FP / name).write_text(content)
        cmd = ["nvcc", "-std=c++17", "-O3", "--expt-relaxed-constexpr", "--use_fast_math",
               "-gencode", "arch=compute_120a,code=sm_120a", f"-I{overlay}", f"-I{include}",
               "-Xptxas=-v", "-Xcompiler=-fPIC", "-cudart", "shared", "-shared",
               str(SOURCE), "-o", str(lib)]
        log = dest / f"{arm}.log"
        with log.open("wb") as stream:
            status = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
        if status.returncode:
            raise RuntimeError(f"Build failed for {arm}\n{log.read_text()[:3000]}")
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", lib])
        (dest / f"{arm}.sass.gz").write_bytes(gzip.compress(sass, compresslevel=1, mtime=0))
        print("Built", arm, flush=True)
        return {"headers": {name: digest(overlay / FP / name) for name in transformed},
                "library_sha256": digest(lib), "sass_sha256": sha256(sass).hexdigest(),
                "command": [s.replace(str(overlay), "<temporary include root>") for s in cmd]}


def reuse_images(previous, dest, headers):
    if previous.resolve() == dest:
        raise ValueError("Use a new destination to preserve the old build")
    manifest = previous / "stock_build.json"
    old = json.loads(manifest.read_text())
    if (old["flashinfer_revision"] != PIN or old["inputs"] != HEADERS
            or old["stock_sha256"] != digest(SOURCE)):
        raise ValueError("Incompatible stock build")
    reused = {}
    for arm in ORIGINAL:
        image = previous / f"{arm}.so"
        metadata = old["variants"][arm]
        expected = {name: sha256(text.encode()).hexdigest()
                    for name, text in generate(headers, arm).items()}
        if metadata["headers"] != expected or digest(image) != metadata["library_sha256"]:
            raise ValueError(f"Unverified previous image {arm}")
        shutil.copyfile(image, dest / image.name)
        reused[arm] = dict(metadata, reused_from_manifest_sha256=digest(manifest))
    return reused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flashinfer_root", type=Path)
    parser.add_argument("libdir", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--reuse", type=Path, help="Import the original eight controls")
    args = parser.parse_args()
    root, dest = args.flashinfer_root.resolve(), args.libdir.resolve()
    headers = pinned(root)
    dest.mkdir(parents=True, exist_ok=True)
    images = reuse_images(args.reuse, dest, headers) if args.reuse else {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {arm: pool.submit(build, root, dest, headers, arm) for arm in ARMS if arm not in images}
        images.update({arm: job.result() for arm, job in futures.items()})
    record = dict(flashinfer_revision=PIN, stock_sha256=digest(SOURCE), inputs=HEADERS,
                  generator_sha256=digest(Path(__file__)), variants=images)
    (dest / "stock_build.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
