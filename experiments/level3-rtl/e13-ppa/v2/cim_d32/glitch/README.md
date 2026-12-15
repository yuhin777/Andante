# Post-CTS D32 activity and pulse sensitivity

Replay a placed gate graph using single-key H64 issue windows. Compare every endpoint, the settled switching of every driver, and the additional transitions produced by nonzero delays. Keep the same operands and control timing across arithmetic cuts. The parent physical study prices the resulting activity.

## Scope

Start from the [existing scorer schedule](../reuse/README.md) and [reduction modes](../fused/README.md). The four registered-key graphs are the C12 equation, the masked factored term register, three-way quad reduction and three-way direct D16. Keep all 128 Q bits at a real read, including a zero K lane. Hold all response bits when no read is launched. A folded K updates the two low slices on one edge and the two high slices on the next. Each D32 sees the matching payload exactly once at its load edge. Four independent request/core pairs each supply all four physical slices. Each trace contains 586 pre-edge snapshots including four K loads, 512 useful results and a full drain. The local period is 3333 ps. A D32 result can be consumed three register edges after its read, observed at the following pre-edge snapshot.

Reconstruct the independent frozen input hashes and ordered outputs with the host oracle. Verify all signed partials and active flags on actual use. Initialize the logical parent key and arithmetic FF to zero separately for each trace. Do not concatenate trace boundaries or count fictitious power-up transitions. This finite-window initial state only affects unowned warm-up data. There is no production reset change.

## Procedure

Use a full checkout with the earlier E12 and E13 archives. ROOT is the absolute E13 results path. DEST is a fresh local glitch directory beside the corresponding physical archive. Run from the glitch source directory with Python 3.11 and assertions enabled. For the original input activity and a quick simulator unit test:

~~~sh
mkdir -p "$DEST/unit"
python3 -B settle.py "$ROOT" "$DEST/settled"
sed '/^int main(/,$d' wave.cpp > "$DEST/unit/wave_core.inc"
g++ -std=c++17 -I"$DEST/unit" check.cpp -o "$DEST/unit/check"
"$DEST/unit/check"
~~~

Obtain mono post-CTS SDF and SPEF from the matching placement stage. The expected files are under `../physical/mono/<mode>-mono/` relative to DEST. Netlists for the settled graph are from the original dense2 and dense3 locked input bundles. Keep the same pin names and the same TT cells. The only added data-path cells allowed for the settled replay are non-inverting hold buffers.

~~~sh
python3 -B prepare.py "$ROOT" "$DEST"
python3 -B run.py "$DEST" "$DEST/$JOB"
~~~

Transfer the flat job directory to a fresh managed RTX 5080 CPU reservation. Run `python3 -B run.py "$N"` there with N equal to the reserved CPU count. Archive the verified reports beside the input job with the suffix .reports. Continue locally:

~~~sh
python3 -B audit.py "$DEST" "$JOB" > "$DEST/audit.json"
python3 -B charge.py "$ROOT" "$DEST" > "$DEST/charge.json"
python3 -B limits.py "$ROOT" "$DEST" "$JOB" > "$DEST/limits.json"
python3 -B witness.py "$DEST" > "$DEST/witness.json"
# After the mono OpenSTA power job returns all four arithmetic modes
python3 -B reconcile.py "$ROOT" "$DEST" "$PRICE_JOB" > "$DEST/reconcile.json"
~~~

The placed and nominal directories hold accepted control and delayed SAIF for the same physical graph. The aligned, spread, strong and weak directories isolate aperture and filtering sensitivities. Annotate all non-clock primary inputs and cell outputs, including hold buffers. Model the clock network separately. Keep the activity duration of 16 × 586 clocks. Convert aggregate watts to pJ per useful D32 with the factor 3333 × 586 / 512.

## Event model

The parser reads OpenSTA SDF in ps. It uses the late scalar of each interconnect and IOPATH entry at TT, rounded to hundredths of a ps. It evaluates native cell truth tables and applicable SDF conditions using the current input state. Simultaneous crossings are grouped. A logical output transition uses the latest applicable arc among simultaneous changes. Pulse inversion on an asymmetric wire is suppressed. Each FF launches its next value at the SDF rising clock arrival plus the output-polarity-specific clock-to-Q arc. Primary command and K arrivals use 100 ps. A deterministic permutation of Q pins places the earliest input up to the selected skew ahead of the 1200 ps reference. No bit arrives after the reference. Arrivals, cell identities and lookup rules are independent of values and workloads.

A gate cancels a pending crossing when the input logic reverses within the pulse rejection interval. The nominal interval equals the scheduled propagation delay. The sensitivity cases use half and one and a half times that delay. The nominal Q skew envelope is 60 ps. Aligned and spread use zero and 180 ps with nominal filtering. The C++ runner checks all output values and rejects spill beyond one period. This event model does not certify setup, hold, metastability or variation. Use the separate STA reports for timing.

The audit recomputes stable-state counts for every post-CTS driver and checks them against an independent zero-delay packed-gate simulation. Every extra transition must belong to a pair on one wire. Primary inputs and FF outputs must have no added transitions. Delayed SAIF uses actual simulated high durations and counts each accepted crossing once. The duration histogram pairs transitions in chronological order within an edge window. It identifies short excursions rather than analog pulse amplitude.

The optional output-switching cross-check multiplies additional transition pairs by V² times the sum of the SPEF net total and the larger of the grouped rising and falling receiver pin capacitance sums. Primary output load is 3.898 fF. It excludes internal power and is a cross-check against activity-driven estimates. Never add it to full STA switching power. Pulses can be partially charged or damped. Static timing tables and two-state propagation cannot model that energy reliably. Diagnose close comparisons across multiple timing and rejection assumptions before making a selection.
