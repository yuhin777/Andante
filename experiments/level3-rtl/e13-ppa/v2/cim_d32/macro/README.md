# Single-key Q macro and score-path verification

This is an experimental replacement for a D32 slice, with a behavioral memory and a separately tested digital receiver. It changes no production sources. The [retained arithmetic controls](../digital/README.md) and [fused D16](../fused/README.md) are used directly. The scorer test consumes the archived C12 Vortex floating-point RTL.

## Contract

One 1RW port stores 128 rows of 128 bits, indexed by a seven-bit logical address. Each row holds 32 raw E2M1 codes in least-significant nibble first order. Two 64-bit physical halves, where used, share one address, one operation and one issue slot. Width partitioning does not create independently accessible rows. Program metadata, including scale and weight, in the parent as before.

| Edge or signal | Requirement |
|---|---|
| clear_i | Synchronous clear wins over all other commands. Drop all issued owners and suppress writes, loads and launches. The producer and consumer must ignore pre-edge data on the clearing edge. Contents and unqualified arithmetic bits do not reset. |
| write_i | Write a complete row. A read of the same row at the following edge returns the new contents. Idle and write cycles leave the last sense result intact. |
| load_key_i | Update the single 128-bit K register from the returned half-plane. A simultaneous Q write is legal. A launch needs a previously written row and a previously loaded K. Storage after a clear may be reused only under explicit caller ownership. |
| read_i | Issue a live operation. Read plus write and read plus K update are illegal. Simulation asserts both conflicts. There is no arbitration, stall or speculative ready signal. |
| E | Launch the synchronous read and sample the row address. K is stable before this edge. |
| E+1 | Capture the product, quad or D16 result using the previous K. Nonblocking semantics admit replacing K or rewriting Q at this edge. A physical implementation must satisfy hold and recovery. Production first replaces the low half-plane at E+2. |
| E+2 | Registered terms reduce to quads, quads reduce to D16, or an already formed D16 advances. |
| E+3 | After the edge valid_o qualifies active_o and partial_o for the original launch. Consecutive launches can return every clock. |
| E+4 | The synchronous K64 consumer samples the result. The parent must accept every live result, except during clear. |

Bit ranges 12:0 and 25:13 hold independent signed 13-bit sums of sixteen products in quarter units. Both signed zeros are legal. The active flag denotes at least one nonzero product even when both sums cancel. Preserve the UE8M0 and finite-weight checks at metadata return, including on zero products. Leave the original low K64 then high K64 truncation, fused rounding, FP lane order, tie handling and synchronization intact.

| Parameter | Configuration |
|---|---|
| TOPOLOGY 0 | One 128 × 128 array. |
| TOPOLOGY 1 | Two 128 × 64 arrays. Nibbles 0 through 15 and 16 through 31 feed their corresponding D16 halves. |
| TOPOLOGY 2 | Mirrored pair. In the second array physical nibble j maps to logical 31−j at both programming and output. Bit order within a nibble stays unchanged. This is fixed wiring. |
| MODE 0 | Original C12 product equation and local per-issue K capture in addition to parent K. |
| MODE 9 | Original equation with retained K only. Use this name for the held_c12 physical graph. |
| MODE 15 | Factored terms and per-product register. |
| MODE 26 | K-dependent three-way product with registered quads. |
| MODE 27 | K-dependent three-way product with direct paired D16 capture. |
| HOLD_ZERO | Optional output-latch suppression for signed-zero K on modes 15, 26 and 27. Default off. The row still reads in full. This mechanism alone earns no wordline, precharge or bitline savings. |

The 1RW memory is a functional contract. Do not synthesize the behavioral array as a standard-cell memory to estimate SRAM cost. The shared arithmetic graph may expose explicit steering terminals in a physical experiment. Charge them there or separately document pruning when holding is disabled. The physical comparison must also allocate enable logic, K distribution, clocking, query write wiring, memory devices and metadata ownership once. The four local valid bits duplicate live ownership already present at score level. They can be omitted only when the existing mapped owner pipeline provides the same contract.

## Integration boundary

[prepare.py](prepare.py) emits a sandbox of the exact score source after checking its hash. The trial scorer changes the four slice instances and the location of the K registers. At controller steps 1 and 2 the returning line supplies the low then high slice pair. The key parity selects a 256-bit half of the returned 512-bit line. The slice parity selects 128 bits in that half. Step 3 loads scales in the parent. A selected K group remains immutable through its final product edge. All result ownership, error selection, K64, FP32 and rank logic are shared with the original unmodified scorer source.

The experimental macro deliberately suppresses writes on clear. The old slice may commit an in-flight programming beat at the abort edge, because the fetcher's unpack flag clears synchronously. That physical row has no live owner. The fetcher reloads every live query before filling any new key slot. Preserve that invariant when changing the wrapper. Never infer partial-program resume across abort from a successful score-after-clear test. The score-only restart cases reuse a complete, already programmed image.

The score adapter presents the parity-selected return bus on key_i even when this slice is not loading. An activity input that holds key_i between valid loads has the same architectural state. Its input switching is a separate assumption. Include the return mux and any data isolation in the integration boundary.

The scorer preserves masked issue slots and releases the key slot at the end of issue. Release does not imply rank completion. The caller must preserve group, head count and bounds through done. An abort invalidates prior publication and ownership. No stale owner can be recycled on a masked issue. No scheduler, external memory or selector replacement is implied by this bench.

## Reproduce

Use a full C12-compatible checkout, local Python 3.11 with an IEEE binary32 fmaf implementation, Verilator with timing support, Icarus and a C++20 toolchain. Set W to that checkout, P to the main E13 results directory and D to a fresh directory in the local E13 archive. The frozen E12 and E13 inputs must be available. Run here.

~~~sh
python3.11 -B prepare.py stage "$W" "$P" "$D"
python3.11 -B stimulus.py "$P" "$D"
python3.11 -B prepare.py run "$W" "$P" "$D"
~~~

On a macOS system with the Command Line Tools libc++ headers outside the compiler search path, set SDKROOT to the value of `xcrun --show-sdk-path` and CPLUS_INCLUDE_PATH to `$SDKROOT/usr/include/c++/v1` before running the last command.

The isolated bench checks post-edge outputs with four-state data, including uninitialized disabled lanes and live back-to-back operations. Two negative runs require explicit conflict rejections. The full scorer bench observes pre-edge state and checks values only under appropriate ownership. It compares E12 H64 first and final key groups, projected H32 inputs, directed K64 witnesses, masked invalid scales, exception priority, drain and immediate restart. Its synthetic memory responses are deterministic and checked against the issued line. It neither advances absolute memory service nor models system backpressure. Use the separate physical studies for area, energy and electrical timing.


The default is monolithic mode 26, with one retained K and full-row output updates. Mode 27 retains the direct D16 control at exactly the same consumer edge. This selection also applies to the generated score sandbox. The bench always instantiates the modes explicitly.
