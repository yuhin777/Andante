# Compare one, two and four local K contexts

This isolated scorer fragment measures the cost of using one held Q response for consecutive independent K values. It leaves all production RTL unchanged. Read [the workload contract](../workload/README.md) and [the arithmetic cut](../digital/README.md) first. Each case includes four masked digital D32 slices and one shared bank of FP32 accumulation state per scorer. Use the difference between matched cases. Do not add another complete digital D32 result.

## Interface

A context holds 512 K bits, 32 bits of UE8M0 scale metadata, eight FP32 running-lane values and four FP32 pair sums. MODE 0/2/4 select one/two/four K banks locally with a delayed bank index. MODE 1/3/5 instead capture the centrally selected K into 512 more flip-flops for distribution. Both policies have identical issue and arithmetic edges. Local placement and wire lengths remain hypotheses.

- Load each bank's two 256-bit payload halves and 32-bit scale on three consecutive returns. Reserve four clocks per K. All banks in a batch must be complete before the first issue. After its last use keep the old K stable until product capture. The earliest following half-plane update is two edges after the last issue.
- Each issue has one K index and a prefix of live K values for its row. Issue all indices in ascending order even for a partial batch. For each Q address, assert read only for a nonempty prefix on index zero. Union the nonzero K magnitudes over this prefix before masking the 128 Q nibbles. Hold unrefreshed nibbles. A disabled product always becomes exact zero. A real memory returning new data on an unowned cycle needs an additional hold mechanism.
- The Q store performs a synchronous read, then holds its raw output across the remaining indices. The scale and weight path must also retain Q metadata. Capture the selected K scale independently every live issue. A nonfinite weight or reserved scale still faults on a live zero product. External owner tags qualify arithmetic and all commits. The scheduler must suppress new loads and issues on cancellation and invalidate outstanding ownership before reuse.
- The external scheduler supplies the ADD operand and writeback indices. Operands are read combinationally, written at +8 and first reusable at +9. Prior contents need no bulk reset. The first operation in each lane consumes +0. All operation tags, K64 arithmetic, FMA and ADD units, Q bank, memory traffic, selector and recovery protocol remain outside this fragment.

The interleave partitions each odd octet into subsets and walks K fastest within a position. The matching even octet follows exactly eight clocks later. See [the full-group checker](../workload/interleave.py). A four-key diagnostic deliberately drains after the fourth key, rephasing the final tree. It uses 586 clocks including initial setup and a complete tail for 512 useful D128 slots. This is a sample window, separate from the production 16-key group.

## Reproduce

Use Python 3.10+ with a native IEEE binary32 `fmaf`, Verilator and Icarus. The host needs the original E12 result archives, the previous workload and digital studies, and the sealed C12 ORFS reference under the main E13 results path. Run local steps here with absolute paths. Use fresh output directories.

~~~sh
S="$R/ob4-cim-reuse-1215b"
P="$R/ob4-cim-reuse-power-1215b"
python3 -B stage.py stage "$E13" "$S"
python3 -B verify.py "$E13" "$S" "$R/test-a"
~~~

Run `python3 -B stage.py run` in S in a reserved RTX 5080 ORFS job. Retain its reports. Place the verified bundle beside S with the suffix `.reports`. Then generate activity locally.

~~~sh
python3 -B power.py stage "$E13" "$S" "$P"
~~~

Run `python3 -B power.py run` in P under the same reservation policy and place the verified reports beside P. Audit locally.

~~~sh
python3 -B audit.py "$E13" "$S" "$P" "$R/audit-check.json"
python3 -B movement.py "$E13" "$R/audit-check.json" "$R/movement-check.json"
~~~

The mapping reuses frozen C12 timing views, the local fanout-eight graph, a 3333 ps clock, 50 ps setup uncertainty, 20 ps input and clock transitions, 100 ps external budgets, 3.898 fF output loads and the pinned ordinary Q response arrival. Flatten four repeated slices before mapping so the buffer audit charges each instance once. The only change in staged D32 arithmetic removes the duplicated key register. The selector supplies the same-edge key.

## Activity accounting

The generator uses both requests and both cores per shape. Independent streams begin with zero data, then issue the first four real K values. Metadata and FP operands come from the archived synthetic fixtures. The generator independently recomputes ordered K64 dots and the FP32 rank recurrence. It checks all returned ranks in the observed window. Each live D32 result, scale, active flag, read mask, FP operand and valid bit is compared at its use edge. Masked slots and abort are covered separately in the functional bench.

The gate evaluator uses single-output combinational library functions and inverted DFF outputs. It bit-packs independent streams and aggregates 586 pre-edge samples per descriptor. Transitions never cross descriptor boundaries. Zlib count pairs encode per-pin one-time samples and flips. The remote job reproduces each SAIF digest before invoking OpenSTA. Resolve missing coverage or driver-charge disagreement before using any cost.

`audit-check.json` reports each logic and power case. Per-cycle fields are pJ per scorer clock. Input and output records give the summed effective capacitance in fF and switching pJ per cycle. The ideal clock source charges all mapped DFF clock pins. `movement-check.json` converts to pJ per useful D32, including setup and tail. Its `gate` includes external output proxies and ideal clock drive, excluding other primary input drive. `gate_no_q_proxy` also subtracts read and enable output proxy switching. The Q response load and all other primary input charges are separate. Do not double charge interfaces. Missing interconnect, glitches, clock tree implementation, process and temperature variation and real bank behavior need independent evaluation.

The `vs_mN` fields report pairwise increments and thresholds. If F is a read's fixed cost and V its full-width lane-dependent cost, the modeled savings are `saved_read × F + saved_union × V` per useful D32. Compare this to the gate increment under exactly the same proxy convention. The history fields replace event ratios only. Ideal bank relief erases the incremental bank flip-flop internal and external clock costs while keeping all data and selector switching. It is a sensitivity bound with no implemented clock gating.
