# Virgo BF16 cluster integration

`AllegroLiteBF16HopperConfig` adds one cluster-level Allegro-Lite engine to the four-core Virgo Hopper configuration. A command from the Vortex accelerator CSR reaches the cluster decoder, then a one-entry descriptor queue and the BF16 RTL. Two 32-bit TileLink ports connect the engine to the existing banked 128 KiB scratchpad at `0xff000000`. Input DMA uses Virgo's Gemmini MMIO interface at `0xff023000`. In this configuration MVIN transfers the raw 16-bit input words, including BF16 encodings that would be NaNs in FP16. Use an unscaled MVIN into scratchpad. The baseline FP16 configuration retains its original scaling function.

The configuration retains Gemmini and the per-core Hopper tensor logic. The cluster rejects legacy destination-0 CISC compute commands 0–2 in this configuration. The Gemmini MMIO command path remains available for DMA. All matrix computation in the BF16 kernel uses destination 1.

## Software interface

A single software issuer programs CSR `0xacc`. For a SET, pack the unsigned scratchpad **byte offset** into bits 31–8. Bits 7–5 select accelerator destination 1. Bits 4–0 select the operation.

| Operation | CSR write | Effect |
| --- | --- | --- |
| SET_A | `(offset << 8) \| 0x20` | Select the 512-byte row-major BF16 A tile. |
| SET_B | `(offset << 8) \| 0x21` | Select the 512-byte row-major BF16 B tile. |
| SET_D | `(offset << 8) \| 0x22` | Select the 1,024-byte row-major FP32 D tile. |
| GO | `(accumulate << 8) \| 0x23` | Snapshot all three addresses and the accumulation bit. |

Set all three offsets before the first GO. Use word-aligned tiles that fit in scratchpad and keep writable D disjoint from A and B. Bit 8 of GO selects a zero seed (0) or the current D tile (1). Reserve the input and result storage through completion. Serialize command issuers across cores and warps. The CSR write channel is valid-only, so software must poll bit 0 of `0xacc` until clear before issuing another GO. The BF16 configuration emits one CSR write on execution acceptance, including when the Vortex commit path stalls. The bit also includes the original Gemmini status. Order DMA and any core stores before GO using the corresponding Virgo completion/fence mechanism.

BF16 busy asserts on the GO edge, covers the queued and executing command, and clears after the final store receives its TileLink AccessAck and the engine completes its done handshake. Each 32-bit read returns one word. The bridge accepts the next memory request after the previous store's acknowledgment. A core can read the result after polling observes clear.

## Build on the RTX 5080

Use a dedicated writable copy of the [Virgo AE v1.0 artifact](https://zenodo.org/records/14835069). The archive MD5 is `fae642d495ff47779d87c83607511a33`. The build script verifies the Chipyard, Gemmini, Radiance and Vortex commits, applies the configuration patch, and packages the ordered SystemVerilog sources from [the RTL manifest](../../rtl/allegro_lite/files.f) into the Radiance BlackBox resource.

Use the baseline reproduction's JDK 17, sbt 1.8.2, firtool 1.75.0, DTC, jq, FESVR headers and libraries, G++ 13 and Verilator 5.020. Export `RISCV` to the FESVR toolchain prefix. Two baseline compatibility helpers pin package ordering, the boot ROM CSR and runtime assertions. Obtain them from Andante commit `5dfb8f3d1eb7f5a98ac56e0776c3f2513b45a0ee`. Run from the Andante checkout with `artifact` pointing at the extracted artifact root.

```bash
helpers=$(mktemp -d)
for name in prepare-verilator.py reset-driver.py; do
    git show "5dfb8f3d1eb7f5a98ac56e0776c3f2513b45a0ee:experiments/virgo-repro/$name" > "$helpers/$name"
done
JOBS=12 bash integration/virgo/build.sh "$artifact" "$helpers"
```

The executable is `$artifact/chipyard/sims/verilator/simulator-chipyard.harness-AllegroLiteBF16HopperConfig`. The `HopperConfig` suffix also selects the four-core and Hopper Verilog macros in the artifact's Radiance Makefile.
