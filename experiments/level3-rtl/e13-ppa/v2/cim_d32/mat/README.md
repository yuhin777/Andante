# Matched D32 read and reduction experiments

Compare a held four-wire Q response against a seven-wire partial-product response. Separate the effect of local arithmetic from changes to storage and physical wiring. Follow [the frozen arithmetic contract](../workload/README.md), [paired circuits](../spice/README.md), [mapped reductions](../fused/README.md), [key schedule](../reuse/README.md) and [matched scorer](../reuse/integrated.md) first. The scripts use archived stimuli and place no dependency on production RTL.

## Boundaries

- The first-key calculation in compare.py uses the prior paired isolated-port record. Remove the old gate charge and population receiver term. Add the new mapped directional charge once. Identical seven-wire cuts share the same load. This is a first-order sensitivity to a different receiver, with no new history, pulse shape or slew model.
- window.py injects synthetic operand responses into the mapped logic. Each request, core and slice is an independent warmed, periodic stream. Each stream includes one synthetic wrap. Every D16 output and active bit is checked. Pulsed responses (p1) model two settled states. They would require a different capture window. A precharged output cannot drive the nominal next edge unaided. Held responses use a zero on a K-disabled lane. The u1 runs bypass lane suppression. The h2/h4 runs suppress only a lane that is zero across the group. The arithmetic cut has an external response source and omits the K context bank, next-K steering, hold protocol, metadata, ordinary gaps and drain. **Do not use this as a controller test or sum it with a scorer result.**
- scheduled.py uses the actual held response on a disabled lane. It follows the synchronous issue, mask, register hold, writeback, K loading and drain protocol of the scorer bench. It charges active lanes, clock-disabled latches under shared precharge, and local no-read idle separately. The Q pins are removed from the nominal deck by rising events, then charged by the gate audit's full-stream pin estimate. The gate subtotal already charges output proxies and clock inputs. No other term register, local K register or FP bank cost is added. Costs for Q addressing and global decode, write, clock distribution, extracted parasitics, FP arithmetic and external ownership remain open.
- wires.py estimates activity-weighted bounding boxes using cell origins and a fixed signal capacitance per length. route.py uses independent global-routing parasitic estimates, reporting both net totals and the sum of explicit node capacitors. Both use the same unique non-clock drivers. Wire costs are alternatives, never additive. These are placements of the digital receiver. Array aspect ratio, sector muxes, memory power grid, detailed route, actual drive and clock trees need their own evidence.
- Treat a high-load miss at the prior aperture as an electrical miss even if the eventual value is correct. Use the 10–90 percent transition metric for the current digital library. The slew sweep changes Q transitions alone. A sweep point does not certify every lookup or an actual slew distribution.

## Reproduction

Run with assertions enabled, using Python 3.11 from this directory. Set K and P to the main E12 and E13 results roots. Set MAC to a fresh E13 archive with completed fused, reuse and integrated subdirectories, R to its mat directory, and C to the earlier paired D32 evidence directory. Keep the same basename for the run bundles or change the lookup paths consistently. Use new managed job IDs for new dispatches. All server stages require a clean directory and the pinned ORFS environment on the designated ASIC host. Preserve job directories with the return bundles at the same path plus the suffix .reports.

~~~sh
mkdir -p "$R"
M="$MAC/fused/ob4-cim-fused-1215a"
python3 -B window.py "$K" "$P" "$M" "$R/dense1"
python3 -B window.py "$K" "$P" "$M" "$R/dense2" --modes 27 15
python3 -B window.py "$K" "$P" "$M" "$R/dense3" --modes 26 --ablate
python3 -B ../fused/transfer.py pack "$R/dense1" "$R/ob4-cim-dense-1215a"
python3 -B ../fused/transfer.py pack "$R/dense2" "$R/ob4-cim-dense-1215b"
python3 -B ../fused/transfer.py pack "$R/dense3" "$R/ob4-cim-dense-1215c"
python3 -B place.py "$M" "$R/ob4-cim-place-1215a"
python3 -B place.py "$M" "$R/ob4-cim-place-1215b" --group selected
python3 -B place.py "$M" "$R/ob4-cim-gr-1215b" --group selected --route
python3 -B slew.py "$R" "$R/ob4-cim-slew-1215b"
~~~

In separate reserved jobs run `python3 -B transfer.py run` for each activity stage, `python3 -B place.py` for each geometry stage, and `python3 -B power.py run` for the slew stage. The placement stage uses the unmodified ASAP7 LEF and RC views from the environment.

For device work copy characterize.py with the sibling spice files cards.py, lane.py and sweep.py into the mat job. Use retention.py, cards.py and lane.py in the hold and edge jobs. Supply the same three cards and validated simulator package as the paired experiment. In each job unpack env.tgz, check binary.sha256, add the working directory to LD_LIBRARY_PATH and set OMP_NUM_THREADS=1. Create reports and save `sha256sum *.py *.pm > reports/input.sha256` before running the appropriate one of these commands.

~~~sh
python3 -Bu characterize.py "$N"
python3 -Bu retention.py "$N"
python3 -Bu retention.py "$N" edge
~~~

Compress each reports directory into its own reports archive, as in the paired study. Unpack verified returns into R/mat, R/retention and R/edge respectively. Keep original artifacts and the complete input stages. audit_spice.py verifies the original job, staged code hashes, package and deck identity under /work, including retained waveforms. Use the exact original job scripts when replaying earlier evidence. Later versions of the waveform reader may add diagnostics without changing a deck.

~~~sh
python3 -B audit_spice.py "$R" > "$R/audit.json"
python3 -B ledger.py "$R" > "$R/ledger.json"
python3 -B wires.py "$R" > "$R/wires.json"
python3 -B compare.py "$R" "$C" > "$R/contrasts.json"
python3 -B route.py "$R" > "$R/route.json"
python3 -B scheduled.py "$R" > "$R/scheduled.json"
python3 -B edges.py "$R" > "$R/edges.json"
python3 -B slew.py "$R" > "$R/slew.json"
~~~

Keep measurements, job IDs, manifests, waveforms, reports and revised decisions in the local archive. A missing stage or mismatched hash is an error. Do not extrapolate a complete macro or system result from a partial charge ledger.
