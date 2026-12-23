# One command per prepared batch on the frozen OpenBPU4 cluster

This software experiment uses the original Native and Andante devices. It
changes RV64 programs, the simulator host and the XRT driver. Keep the
[multi-command protocol](../../../../../doc/openbpu4/batch.md) as a separate
control. The two Andante schedules use the same DDR list path. Neither needs
a new SRAM, port, instruction or RTL change.

## Ownership and synchronization

Each request has four causal rows. The arms use the same prepared bytes and
the same linked Main section. Compare the two short-list families (CSA and
GLM, K=512) and the five K=2048 profiles separately. Keep each profile's
own precision, masking and local window. A request's rows may execute in
parallel. Serial order applies **between** requests.

| Schedule | Work on hart h | CTAs per hart for B requests |
| --- | --- | --- |
| Native | Run the original producer, software TopK and Main on rows h and h+2. Pass ordered IDs through local memory. Preserve resident scores when supported, the two-row R-B variant at 18 and 24 Ki for CSA, and DDR score scratch for larger histories. | 3B−1, or 2B−1 for R-B |
| Andante Serial | Submit the two-row scan for rows 2h and 2h+1. Reload ordered IDs on the same hart, then run both Main rows. | 3B−1 |
| Andante Async | Scan request 0. Each interior CTA uses one extra warp to submit the next scan alongside the current two-row Main. Finish with Main only. | B+1 |

The descriptor, list and output addresses include the request base. Both
Andante paths use the existing CTA close condition to wait for the local
scan to retire its writes before reloading IDs. A mixed CTA also waits for
its Main. The slower side can limit overlap. No cross-hart list exchange is
required. The current owner executes all work for its rows, so one hart
cannot steal another's outstanding work.

The two serial arms execute a one-warp rendezvous CTA after each request
except the last. Without it the faster hart could begin the next request
while its peer was still in Main. Each publishes one word in a separate
64-byte line at request-relative offsets 512 and 576, fences before polling
its peer, restores the peer word to the original guard pattern once seen
and fences before leaving. Each line has one publisher and one consumer
and is used for just one boundary. There is no circular dependency on an
unpublished flag. A fence drains local stores and invalidates stale private
lines. Polling can still consume L2 and command time. Only a single device
Done/Idle with both harts and memory drained completes the batch. A fault
or timeout rejects the entire batch.

Use the command wall from the first code upload through the final driver
status checks. Input residency precedes that interval. Complete DDR download
and CPU verification follow it. Report CU cycles and the separate transfer
wall alongside this result. For RTL, use tick zero after reset to the last
status read, including capability, configuration, IRAM preload, contention,
fill and drain. A single command cannot provide host-observed per-request
completions. Do not infer an interior rate from the one timestamp.

Native/Serial includes selection, list traffic, placement and row ownership.
Serial/Async includes cross-request overlap and the change in synchronization
and CTA count. Native/Async is the combined ratio. Do not attribute the
entire second ratio to concurrent arithmetic.

## Reproduce the RTL checks

Run from the repository root on Linux with the original Vortex FPU source,
Verilator, Python 3.11, a C++17 compiler and the RV64 GNU toolchain. Choose a
new absolute output directory. Keep the service calendar fixed for all arms.
The cases in [rtl.txt](rtl.txt) are two-request full-head tests. Their
histories differ from the long-context FPGA matrix.

```bash
set -euo pipefail
s=experiments/level3-rtl/e12-kernel-performance/stream
o=$s/one
out=$(realpath -m "$OUT")
mkdir "$out" "$out/build" "$out/replay"
cp "$DEVICE/u250/native/VortexFPU.sv" "$out/build/"
bash "$s/build-rtl.sh" "$out/build"
while read -r family model history b heads; do
  d=$out/replay/$model
  bash "$o/prepare.sh" "$family" "$model" "$history" "$b" "$heads" "$d"
  python3 -B "$o/audit.py" "$d/input" "$family" "$b" >"$d/images.json"
  bash "$o/oracle.sh" "$d"
  if [[ $family != csa ]]; then bash "$o/normalizer.sh" "$d"; fi
  for arm in 0 1; do bash "$o/link.sh" "$out/build" "$d" "$arm"; done
  for mode in native serial mixed; do bash "$o/replay.sh" "$d" "$mode"; done
done < "$o/rtl.txt"
python3 -B "$o/verify.py" "$out/replay" "$out/verified"
```

`mixed` denotes Andante Async. The unchanged CPU math is checked against
ordered lists, mapping and gather traffic, intermediate arithmetic and the
final DDR image. The Folded reference adjusts only per-hart trace ownership.
CSA also checks its stored FP32 LSE. For the other six models the ABI exposes
no LSE. A passive monitor reads existing SMEM write probes, checks every
final FP32 maximum and denominator bit against the CPU oracle and derives
the natural-log LSE offline. No probe drives a DUT input or issues a
transaction. The board exposes neither these internal values nor Native's
local lists or the internal gather trace.

`trace.py CASE [--mode MODE]` checks control flow, work, payloads, request
order, active overlap and final counters. Per-stage windows can overlap.
The union of next-request busy and current Main windows differs from the
sum of useful simultaneous beats over harts. Neither is a speedup.

## Run the board matrix

Use [E8](../../../e8-fpga/README.md) for the environment, authenticated
devices and reserved-board checks. Reuse a verified original full-head
preparation directory. Keep it immutable. The new preparation hard-links
the original files and writes its own programs, manifests and XRT executable.
Supply an optional `--match PATH/TO/cases.json` to bind the base fixture and
kernel receipts to a second deployment. This does not assert that all
intermediate files of the two preparations were identical.

```bash
e=experiments/level3-rtl/e8-fpga
python3 -B "$e/one.py" "$BASE_INPUTS" "$NEW_INPUTS" --jobs 2
```

Only after accepting all RTL checks, the routed image and timing reports,
shell compatibility, reservation and device idleness, the following command
programs the reserved device. Use the original BDF and site lock convention.

```bash
OB4_ONE=1 python3 -B "$e/run.py" board "$DEVICE" "$NEW_INPUTS" "$BOARD_OUT"
python3 -B "$e/run.py" report "$BOARD_OUT/csa-88" "$REPORT_OUT"
```

The default path continues to use the original launch policy. The driver
rejects a program-policy mismatch. Recompute every input and host digest,
check one external launch, both CTA release counts and final drain, compare
the complete DDR readback to the CPU oracle and require the two Andante
images to match byte for byte. The command deadline is bounded by the sum
of the original Serial launch budgets. It does not add a sleep to execution.
