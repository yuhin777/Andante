# Retained-key D32 reduction cuts

This isolated experiment moves exact arithmetic across the first register boundary of the folded scorer. It reuses the frozen C12 controller, original arithmetic, technology files and helper code in [digital](../digital/README.md) and [digital/power](../digital/power/README.md). It has no production dependency or new instruction. Keep the parent key fixed through the product capture edge. Outside this module the parent owns scale bytes and faults, issue and return tags, flush and cancellation, masking of invalid queries, magnitude alignment, FP32 and ranking.

## Pipeline and ownership

A query issues on E. The synchronous response reaches arithmetic in time for E+1. Each variant returns two signed 13-bit D16 sums and one active bit on E+3, with initiation interval one. Each includes exactly one 128-bit parent key register. Do not charge that register again as part of a memory replacement.

| Mode | Name | Response | E+1 | E+2 | E+3 |
|---:|---|---|---|---|---|
| 15 | held_mask | 128-bit masked Q | 32 signed products | 8 quads and active | Two sums and active |
| 20 | quad | 128-bit masked Q | 8 quads and active | Two sums and active | Aligned result |
| 21 | direct | 128-bit masked Q | Two sums and active | Aligned result | Aligned result |
| 22, 23 | quad_late, direct_late | 128-bit masked Q | As in 20, 21 with deferred sign correction | As in 20, 21 | Aligned result |
| 24, 25 | quad_pp, direct_pp | 224-bit digital PP response | As in 20, 21 | As in 20, 21 | Aligned result |
| 26, 27 | quad_three, direct_three | 128-bit masked Q | As in 20, 21 with a 0, K, 2K, 3K selection | As in 20, 21 | Aligned result |

The original mode 15 uses the previous RTL unmodified. Modes 20 and 21 recode the four significand partial products to a 4-bit magnitude. Sign applies before the exponent shift. Modes 26 and 27 select a K significand multiple from the Q significand. The triple is computed combinationally, without caching any extra state. Modes 24 and 25 use the previously defined [PP interface](../digital/README.md). Its four digital products must obey the valid recode relationship. Sign and both exponent bits remain live. An entire disabled lane may return unknown values. Within a nonzero K lane each disabled partial product must be exact zero. An active bit detects the presence of any nonzero product independently of signed cancellation.

Negative terms in modes 22 and 23 contribute the one's complement of the magnitude. The sign bit adds one to the quad correction even for negative zero. An uncorrected term is bounded by −145 and +144. Four terms before correction fit in signed 11 bits. After correction the magnitude bound is 576. The magnitude of a signed D16 result is at most 2,304 and fits in 13 bits. D16 halves never merge here.

## Reproduce

Define W as the absolute source checkout and E13_RESULTS as the main checkout's absolute E13 results directory. Run the local commands from this directory. Select fresh stage and evidence paths. Use Python 3.11 or later, Verilator and Icarus. The previous C12, held and workload bundles must remain available in the main results archive.

~~~sh
R="$E13_RESULTS/20261215-v2-cim-macro/fused"
mkdir -p "$R"
M="$R/ob4-cim-fused-1215a"
A="$R/ob4-cim-fused-pwr-1215a"
Z="$R/ob4-cim-fused-zip-1215a"
python3 -B verify.py "$W" "$R/verified"
python3 -B experiment.py "$E13_RESULTS" "$M"
~~~

Dispatch `python3 -B fused_run.py run` from M as a single reserved RTX 5080 job in the pinned ORFS image. Retain reports and fetch the verified bundle into M with suffix `.reports`. Then run the following commands locally.

~~~sh
python3 -B check.py "$E13_RESULTS" "$M" "$R/timing-audit.json"
python3 -B activity.py "$E13_RESULTS" "$M" "$A"
python3 -B directed.py "$E13_RESULTS" "$M" "$A" "$R/directed.json"
python3 -B transfer.py pack "$A" "$Z"
~~~

Dispatch `python3 -B transfer.py run` from Z in a new reserved job with the same image. Retain reports and fetch to Z with suffix `.reports`. Rebuild the activity offline and verify the transferred outputs.

~~~sh
python3 -B check.py "$E13_RESULTS" "$M" "$R/charges.json" --charge "$A" "$Z"
~~~

The timing screen uses C12 ASAP7 RVT TT with ideal wires, the frozen ordinary Q response reference and the original load assumptions. Per-mode timing eligibility depends on the actual restored response and steering timing of the circuit. A shorter-clock sensitivity holds netlist, arrivals, uncertainty and slew fixed.

The gate activity uses the same independent first-key operand streams as the preceding [power check](../digital/power/README.md). The dedicated windows use real fixture responses and suppress the entire response on zero K. There is no precharge pulse or key update inside each measured window. `charged_gate_pj` includes loaded output pins and an ideal clock-net pin charge. Use it when the read circuit model drives the mapped input loads. With no such circuit, `charged_directional_pj` adds one ideal full-swing estimate for those input pins. These are alternative ledgers. A comparison must also account for K turnover, steering starts, real Q storage, precharge, sensing, return wires and any extra latches. The check does not estimate whole-chip power or dynamic glitches.

## Checks

The simulation bench uses the actual controller to drive synchronous reads, H32 and H64 schedules, partial tails, alternating key loads and stale disabled-lane poison. The mapped graph checker separately covers every nibble pair, opposite extremes, cancellation, signed zeros and all four-sign correction patterns against an independent integer table. The timing audit verifies the map script, both netlist digests, the previous mode 15 graph, library prices, register counts, setup and hold, input loads and electrical reports. The energy audit verifies every primary input and mapped-output SAIF annotation, every per-instance switching term and the registered pipeline ownership.
