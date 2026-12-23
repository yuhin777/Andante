# Verifying the OpenBPU4 port

[Native schedule](../sparse-attention.md) · [SRAM-CIM target](proposal.md) · [Programming interface](supported_instructions.md) · [Current hardware](README.md#what-runs-today)

Compare one fresh-index layer on the same input, weights, cache version and consumer. Check both dot boundaries, the ordered score, the complete ID list, the physical gathers and all output heads in that order. Qualify each arithmetic path before attributing throughput to the architecture.

## Internal implementation checks

Use [integration](../../../experiments/level3-rtl/e09-integration/README.md),
[functional verification](../../../experiments/level3-rtl/e10-verification/README.md)
and [subsystem timing](../../../experiments/level3-rtl/e11-subsystem-timing/README.md)
to diagnose changes to the interfaces, arithmetic, backpressure and slot reuse.
The [evaluation](../../../experiments/README.md#experiment-inventory) reports
kernel performance and implementation costs.

## Executable RTL coverage

Use the [baseline setup](../../../openbpu4/README.md) with an independent build directory. The module scripts use the same source tree as the [paired experiment](../../../experiments/level3-rtl/e6-verilator/README.md).

```sh
openbpu4/test/core/run.sh pe-count
openbpu4/test/core/run.sh all
ENABLE_FOLD=1 openbpu4/test/core/run.sh unit
openbpu4/test/core/run.sh fp-diff
openbpu4/test/tensor/run.sh
openbpu4/test/folded/score/run.sh
openbpu4/test/folded/engine/run.sh
openbpu4/test/folded/control/run.sh all
openbpu4/test/folded/system/run.sh
```

The [arithmetic harness](../../../openbpu4/test/folded/score/) exercises both D128 paths and ordered FP32 ranks. [Engine tests](../../../openbpu4/test/folded/engine/) cover every final group occupancy, selector spills within its private banks, masked rows and abort. [Admission and L2 tests](../../../openbpu4/test/folded/control/) exercise widened spans, single- and dual-core counts, the last ordinal, write tracking and independent fences. The [folded tests](../../../openbpu4/test/folded/system/) check the elaborated native widths, optional instance counts, busy and held replies. They also run the U250 register suite with the new capability. This checks masked row updates, write rejection across busy-to-idle transitions, fault priority, stalled reads and the counter windows.

Run [the shared L2 test](../../../openbpu4/test/core/tb_l2_shared.sv) in both feature configurations. The [Folded client test](../../../openbpu4/test/folded/control/tb_fold_l2.sv) checks admission, one-edge-later resolution, holding a read through a same-line write response, simultaneous store admission and retirement, and abort drain. Check the raw and [ASIC-bound](../../../openbpu4/asic/README.md) Tag ports for 196-bit output retention on writes and idle cycles. Reconcile the four Q banks and eight full-record candidate banks against physical enables before comparing costs.

These checks target a digital SRAM implementation. [E6](../../../experiments/level3-rtl/e6-verilator/README.md) compares six independent requests in Verilator. [E8](../../../experiments/level3-rtl/e8-fpga/README.md) covers full-head board execution. Arithmetic agreement applies to the checked formats and inputs. Physical timing and energy claims require their own implementation evidence.

The native differential test compares the shared return against the original K64 leaf and an integer reference. It includes bubbles and a separate sweep over all scale pairs. The tensor contention test injects periodic K64 reservations and checks K16/K32 progress, D assembly and credit retirement. The engine test supplies native work on every free edge, including group launch, and checks both return words five clocks later.

## Retained-key D32 regression

Run from the repository root with Python 3.11, libm and Icarus Verilog. Use a fresh directory for each invocation. The first command needs no archived measurements. The second repeats the slice test and adds the paired Verilator run with the original E12 and E13 archives.

```sh
python3.11 -B openbpu4/test/folded/score/quad.py build/quad-slice
python3.11 -B openbpu4/test/folded/score/quad.py build/quad-pair --e13 "$ASIC_ARCHIVE"
openbpu4/test/folded/engine/run.sh service
```

The four-state bench compiles the production slice directly and drives unknown data on unused input ports. It checks full-word Q retention on reads, all E2M1 pairs, both signed extremes, independent partials and activity after exact cancellation. Its adapter suppresses commands on synthetic clear vectors. The regular engine test separately checks a real abort during the second programming beat of either half-plane and immediate reuse with a different head count and selection budget.

Set `ASIC_ARCHIVE` to the main checkout's `experiments/level3-rtl/e13-ppa/results`. Keep the original `e12-kernel-performance/results` available alongside it. The paired test verifies the pinned scorer and Vortex FPU in `20261214-v2-c12-integration/cluster-c12/design` and the packed input identities in `20261215-v2-cim-d32/workload/inputs.json`. See [the vector generator](../../../openbpu4/test/folded/score/quad_vectors.py) for the exact evidence layout. Run the historical macro extraction itself from the frozen research revision.

Both scorers consume the same first and last groups from each core and request of the CSA and dots3 fixtures. H64 ranks are checked against archived streams. H32 uses projected inputs with freshly computed expectations. Use separate issue orders and latencies for C12 and the paired implementation. Pad the faster arm with checked idle cycles only in this paired bench. The standalone bench starts its next group on the first legal edge. Compare the selected K to the independent per-issue word on each live consumption edge. Compare each scorer with the independent masked oracle at the issue, partial, low K64, high K64, fault, rank, release and completion boundaries. Include directed cancellation, masked metadata, fault collisions, abort and restart. This is a bounded scorer replay. Full kernel execution and physical mapping require separate verification.

The scorer reports the first detected live error. On the same edge, ADD writeback wins over MUL/FMA, high K64, low K64 and metadata, in that order. The [directed clash cases](../../../openbpu4/test/folded/score/score.cpp) overflow row zero head 30 in the final H32 low dot of that phase. A nonfinite weight on row one head zero reaches the check two clocks earlier. Moving it to head two makes the detections simultaneous, and low K64 wins. Changing issue spacing can change which invalid operand is diagnosed when several would fail. Both cases must abort before any success indication.

## CPU contract checks

From the repository root with Python 3.11 and libm, run the following reference checks.

```sh
python3.11 -B -m unittest discover -s openbpu4/test/folded -p 'test_*.py' -v
python3.11 -B openbpu4/test/folded/folded.py
python3.11 -B -m unittest -v sm120.test.test_prefill_cim.TestCim sm120.test.test_request_join.TestLaunchLifetime
```

- The [two-row tests](../../../openbpu4/test/folded/test_folded.py) check the [15 cases](experiments.md#workload-matrix), descriptor boundaries, four-slice Q addressing, two overlapping phases, FP32 port conflicts and dependencies across all 16 keys, masked score inputs, eight-lane selection, group stops, ties and alternating slot reuse with fixed line service. The [generator](../../../openbpu4/test/folded/folded.py) reports requested lines per request and nominal score clocks on the busier core. It takes scores as input for selection. The separate `group_service` helper models fixed line spacing and overlap with merges. These checks do not execute the new numerical datapath, model L2 arbitration or measure hardware.
- The [OpenBPU4 example](../../../openbpu4/test/folded/mxfp4_contract.py) covers the five bounds, half planes, grouped and legacy dots, ordered reduction, byte-radix selection and logical KV visits. Its version 2 descriptor, nibble selector and service tests cover the retired proposal.
- The [SM120 tests](../../../sm120/test/test_prefill_cim.py) check group launch, exact selection and workload mapping. [Request lifetime tests](../../../sm120/test/test_request_join.py) exercise the abstract join. Their 32 B DMA sectors, credit assumptions and GPU scheduler do not describe the OpenBPU4 cluster.
- The [E5 tests](../../../experiments/level2-sm120/e07-design-space/README.md#digital-sram-cim) exercise individual array components. The paired XRT replay checks integrated RV64 submission, 64 B memory traffic, launch closure and native attention separately.

## Arithmetic

**A cancelled block can change the cutoff.** Use the [E5 vectors](../../../experiments/level2-sm120/e07-design-space/sram-cim/native.cu) for head 1, keys 2 and 3. Q is +1 at dimensions 0, 1 and 32. All unspecified values are zero. Scales are one except for the key's dimensions 32..63, where the scale is `2^−48` (code 79).

| K values before scaling | Grouped OpenBPU4 and SM120 reference, low and final | Legacy Allegro comparator, low and final |
| --- | --- | --- |
| +1 at 0, −1 at 1, +1 at 32 | `0x00000000` | `0x27800000` |
| +1 at 2 and 32 | `0x27800000` | `0x27800000` |

In the first case the [query array](../../sm120/datapath.md#resident-queries-and-local-products) sees two nonzero products in the first block. Its exponent remains active, so the second block's term truncates to zero. The [local model](../../../openbpu4/test/vortex_blackwell/reference.py) excludes zero group sums from exponent selection and preserves the tiny term. In the second case the first block has disjoint nonzeros and no active product. Both models preserve `2^−48`. Compare both CPU paths below.

```sh
PYTHONPATH=openbpu4/test/folded python3 -B - <<'PY'
from test_mxfp4_contract import block, ref
q = block(query=True)
q[0], q[16] = 0x22, 2
for pair in [(0xa2, 0), (0, 2)]:
    k = block()
    k[0], k[1] = pair
    k[16], k[1025] = 2, 79
    dots = ref.dot_halves(ref.half_planes(q), 0, ref.half_planes(k), 0)
    expected = 0 if pair[0] else 0x27800000
    assert dots == (expected, expected)
    assert ref.dot_halves(ref.half_planes(q), 0, ref.half_planes(k), 0,
                          legacy=True) == (0x27800000, 0x27800000)
PY
```

Give ID 0 the cancelling key, IDs 1..k zero keys and the active head unit weight. The SM120 reference retains 1..k. The legacy model retains 0 and 2..k. Both OpenBPU4 configurations in E6 use the grouped rule. This comparison makes no claim about GPU silicon.

**Scale code zero needs its own check.** Set Q to +1 at dimensions 0, 64 and 96, K to −1, +1 and +1 there, and all other values to zero. Use Q scale bytes `[127,127,0,127]` and K scale bytes `[127,127,254,92]`. The low dot is −1. In the high half the first scale product is one. The grouped reference preserves `−1 + 1 + 2^−35`, giving `0x2e000000`. The [local scale representation](../allegro/rtl_specs/dot/blackwell_fp4_dot.md#products-within-groups-scaling-across-groups-and-reduction) for code zero raises the alignment exponent by one here. The legacy model returns +0. The grouped paths use the raw scale code in the signed exponent. Correcting the activity test alone would leave this case open.

Also check the [two-step cancellation](../../sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue) with low `0x3f800000` and final +0, both zero signs, scale codes 0 and 254, subnormals and the [fused ranking discriminator](../../workloads.md#fused-fp32-ranking). Trace all four sum lanes through the last head at H32 and H64. Inject scale 255 even on a zero product, nonfinite weights, nonfinite dots before ReLU and nonfinite final scores. Only live candidates can raise numeric faults.

## Selection and mapping

Use a full sort by descending finite binary32 score and descending ID as an independent oracle. Compare strictly increasing retained IDs, `min(k,V)`, −1 padding and guard bytes. Check both budgets at V=0, 1, 15, 16, 17, k−1, k, k+1, k+496, k+497, k+512, k+513 and the maximum legal bound.

| Witness | Required result |
| --- | --- |
| k+1 equal scores | IDs 1..k, including across a group boundary |
| All ties through k+512 | Continue at k+496. With more groups left, pause at k+512. At end perform only a terminal merge. |
| Descending scores | No post-seed admissions. Export the first k IDs if V ≥ k. |
| V=k+528 in both rows, zero ties for the first k+497 and k+496 respectively, then −1 | On the penultimate group merge only the first row. Preserve the second row's cutoff and excess records. At end merge only the second row. |
| GLM n=2,051 then 2,052 | Expand 512 groups and three tail tokens, then select 512 of 513 groups with no tail. |
| ERNIE n=128 then 129 | Empty remote, then remote token zero. Append the excluded local window exactly once. |
| Kimi and Mistral n=2,049 | A tied current token wins. A low score can exclude it. Verify all 96 Kimi heads and a full-index Mistral layer. |
| dots3 BF16 n=2,049 | Include the current token in selection. Check the last ID through the list handoff and BF16 normalization without a sink. Guard neighboring SMEM and inactive output heads. |
| CSA prepared count below n/4 | Cap V and keep the local and compressed pools distinct even for equal numeric IDs. |

Compare addresses, masks, page crossings and every gathered value. Verify the [mixed-precision consumer](../sparse-attention.md#mixed-precision), BF16 outputs, required FP32 LSE, the [sink-only underflow case](../../workloads.md#csa-sink-only-underflow) and the original softmax order separately from ranking.

## Implementation gates

1. **Admission.** Check Native and Folded images for illegal encodings and the full function decode. Try partial masks, changed ordinals, held status, duplicate submits, invalid row counts, unused bounds, short pools, exact aperture ends and wraparound. Busy and unsupported must leave the next ordinal unchanged. Exercise R=0, 1, 2, 3, 16, 1,023 and 1,024. Check tile 511, single-core count 512, two-core counts 256, odd tails and idle cores. Reject an extra submission without wrapping.
2. **Fetch and compute.** Check the [line counts](analysis.md#l2-and-completion) and Q address mapping for both head counts. Assert one pending indexer read through final unpack. Collide TMA and indexer returns, vary final block occupancy and poison masked rows. Delay the alternate slot through a merge. For one real row with V=33, release slot 0 at the final high K capture of group 0 and permit its refill at e+1 for group 2. Check that the delayed high read and registered low result belong to the same issue. Change the K pair at the first legal edge. Check all four Q reads and the metadata read against the number of live even keys times H, including a masked first slot followed by a live second slot. Check 24 K reads per complete group. Check the [two FP32 issue ports](analysis.md#one-phase), same-lane recurrence, and old tree sums when new lane results arrive. Require 1,080 or 2,104 clocks per unstalled group. Leave no pending key across the group decision.
3. **Selection.** Check all eight 640 × 51-bit 1RW candidate banks. Compare whole records on synchronous reads and verify output hold through writes and stalls. A radix step reads all eight banks. Copy and live export read one. Padding issues no SRAM access. Stall export at every line boundary. Check old-mask reads, eight-lane popcounts, tail groups, residual ties and stable copies. Check all 640 addresses per bank. Deny admission when a row lacks 16 free slots. Once admitted, assert continuous append availability through all 32 scheduled slots. Forbid a split, copy, export or second group before drain. With `V=[17,0]` the final key has two masked slots. Require progress without waiting for a rank transfer. Verify the [capacity bound](analysis.md#group-stops-and-merge-service) against the actual pipeline.
4. **Visibility.** Delay the first B response past the last one, retire a write while admitting another and contend with native stores. Check per-source accounting, global LR invalidation and AMO pause. Early writer reuse must leave the request unpublished. A failed or incomplete launch authorizes no consumer. Relaunch at the same addresses with different data.
5. **Abort.** Fault an old key during the following key's load or reduction. Check the owner tag and cancel both. Exercise simultaneous R and B errors, split AW/W acceptance, a fault coincident with retirement and a deadline on normal exit. Require the first error, no false success, drain of all accepted external work and no wait on missing tiles.
6. **End to end.** Check both M8 readers of each shared CSA tile and qualify the BF16 token port independently for [Fast Iteration](experiments.md#fast-iteration). Verify every active head and the last notification. Check all heads for the [full CSA point](experiments.md#full-architecture-evaluation). Enabled-idle, serialized and repeated-submission controls isolate specific effects. Match inputs and active heads within each comparison and charge conversion and relaunch. Distinguish CPU, RTL, timing, physical macro and board evidence. The [existing regressions](../../../openbpu4/README.md#build-and-run) remain specific to the checked-in hardware.
