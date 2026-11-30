# BF16 tile kernel

A single Vortex lane issues four 16×16 Gemmini DMA loads and two BF16 MMA commands. The first MMA replaces a NaN-filled FP32 D tile. The second adds a distinct K tile to the first result. After each blocking call the lane copies D and its two adjacent guard words from shared memory to a separate FESVR signature region in DRAM.

On the RTX 5080 host, set `artifact` to the extracted Virgo artifact and `sim` to the full-chip simulator built with the BF16 configuration. From this directory run

```bash
out=$(mktemp -d)
./build.sh "$artifact" "$out"
./run.sh "$artifact" "$sim" "$out"
```

The build uses the RV32 GCC distributed with the artifact and verifies the linked input section. The run writes the simulator log to `$out/kernel.log` and the two 258-word snapshots to `$out/D.hex`. The independent Python oracle expands the linked BF16 payloads, indexes A by (m,k) and B by (k,n), and compares all 512 FP32 outputs and four guards bit for bit. Each product and partial sum in this fixture is exactly representable in FP32. Every first-stage dot includes a large finite BF16 encoding that represents a NaN in FP16, paired with a signed BF16 power of two to keep the product near one.

The `bf16_mma` intrinsic accepts word-aligned byte offsets relative to shared-memory base `0xff000000`. The input tiles occupy 512 bytes each, and the FP32 destination occupies 1024 bytes. One issuing lane owns the cluster command registers throughout each call. Gemmini DMA uses 32-byte row indices, while the intrinsic passes byte offsets.
