# Loaded 6T Q column

This circuit study characterizes the memory side of one E2M1 bit in a held-response, single-key D32. A logical bank consists of 128 columns sharing one address per edge. The split designs use two groups of 64. Each column has the same depth in all three organizations. Decoder, wordline routes, pulse distribution, computation, output ownership and the programmed Q image belong to other stages. Changing the placement of the same columns cannot claim a cell energy reduction.

## Electrical definition

Use the same [device setup](../spice/README.md) as the paired experiments. The column has two equal RC ladders, a cross-coupled SRAM pair with two pull-down fins, one pull-up fin and one access fin per side, matched precharge transistors, a PMOS equalizer and individually gated write branches. The selected cell sits at the far end except in position checks. The final matrix instantiates **all** storage devices. Initial states alternate on unselected cells. Read and write checks include both stored polarities and both transition directions. Grounded and supply-connected gates are electrical stimuli, with ideal upstream timing confined to the characterization boundary.

The differential variant tracks both lines through PMOS pass devices into a shared-tail voltage latch. Raising sense enable isolates the samples and starts regeneration. Two symmetric inverter loads follow it. A separate transmission-gate sampler with static feedback holds a one-bit response through precharge and subsequent non-read cycles. A dedicated output inverter drives the external load. The full-swing alternative uses an inverter on the complement line with the same storage, write, precharge and hold paths. A zero K may retain its previous bit only when product logic enforces exact zero independently and scales and faults are still checked.

The main experiment uses the archived RC hypothesis per row, an internal wire stub sensitivity established in the pilot, and deterministic nominal and corner cards. Capacitances in the generator are in fF. Times are in ps. Set the complete read/write period to 3333 ps. A passing test means correct held or updated output, correct sampled cell and precharge recovery, sampled quiet-neighbor retention, no threshold crossing of the selected cell on a read, and correct sense polarity where applicable. The early-aperture check is separate. The slew metric is 10–90% as used by the digital library. Pulse widths refer to explicit plateaus excluding rise and fall. Offset, sense mismatch probability, random cell yield, exact cell pitch, write assist, power grid and read static noise margin remain open.

## Reproduce

Use Python 3.11 with assertions enabled for CPU work. Supply the archived ngspice/OSDI package, its binary digest file and the unmodified TT, SS and FF model cards outside Git. The required simulator directory must match the validated package. The managed ASIC host runs under /work. Give each stage a separate directory and unique job ID. Copy column.py, measure.py, suite.py and the sibling spice/cards.py with the package and cards to the main stage. The activation study uses chain.py and controls.json in addition to the column and card files. Keep samples local.

~~~sh
tar xzf env.tgz
sha256sum -c binary.sha256
export LD_LIBRARY_PATH="$PWD" OMP_NUM_THREADS=1
mkdir reports
sha256sum *.py *.pm > reports/input.sha256
python3 -Bu suite.py "$N"
mv reports raw
mkdir reports
tar czf reports/col.tgz -C raw .
~~~

For the two-edge stage replace suite.py with chain.py and include the PWL input manifest. Use replay.py to convert compact, sampled decoder nodes to control stimuli. The selection JSON specifies a per-architecture and per-operation list of the trace ID followed by the WL, PC, enable, capture and complementary capture node names. The retained points are piecewise-linear approximations with error bounded at the original samples. This is a one-way timing replay. The decoder must independently include the estimated load of its sinks. A second read can select the same or a different wordline. A write is followed immediately by a read of the programmed cell. All tests preserve a full next-edge capture aperture.

Restore verified matrices, archived input stages and raw reports in the main checkout. Historical pilot scripts are preserved in the original jobs. A timestep failure cannot enter the energy ledger. Retry only with another stated numerical integration configuration. Do not retry an electrically incorrect result solely to obtain a passing code.

~~~sh
python3 -B audit.py "$COL" abce > "$COL/audit.json"
python3 -B prices.py "$COL/matrix" "$COL/prices.json" "$COL/summary.json"
~~~

## Accounting

prices.json contains fJ per physical bit column over one period. Read keys are previous held bit followed by the programmed bit. Write keys are previous storage bit followed by the written bit. The output holds through writes. Idle has no active pins. Masked toggles precharge only. Skip enables a common WL and precharge but leaves sensing and capture disabled. Distinguish the two policies physically.

Use the integrated signed currents on storage, precharge, sense, hold and write rails. For a rising output remove exactly the explicit external capacitance times the squared supply. Price the actual receiver and wire capacitance once outside the circuit. All five rail terms include the leakage of that period. Do not charge a separate leakage term over those same cycles. Report end-of-period tail current as a diagnostic and use dedicated idle vectors for no-access cycles.

Control pin charge, measured around each positive edge, is reported separately as an effective capacitance and excludes distribution. With a loaded decoder simulation, add only driver terms absent from that simulation, including data-dependent write pulses where needed. A source-charge sensitivity and the full loaded driver must never both own the same sink. For absolute macro estimates include address qualification, shared write datapath, clock generation, output routes, leakage, and switched downstream circuits. No part of this study characterizes a production memory compiler.

For exact local replay, the archive contains a copy of the decoder source-node selection manifest. The two-edge generator also uses replay.py and the same simulator environment. Each blank write trace falls back to the original write pulses. Stage the generated controls with its digest. Audit the three decoder intermediates against the verified archive.

~~~sh
cd "$COL/ob4-d16-col-1215e"
python3 -B replay.py "$COL/../decoder/interim" "$COL/select.json" controls.json
~~~

In a new two-edge job, use the same shell sequence as for the matrix with these lines replacing the digest and simulation steps.

~~~sh
sha256sum *.py *.pm controls.json > reports/input.sha256
python3 -Bu chain.py "$N"
~~~

After verified extraction to the chain subdirectory, run the local evaluator from this source directory.

~~~sh
python3 -B check_chain.py "$COL/chain/data.jsonl" > "$COL/two_beat.json"
~~~

To sample outputs below the initial load range, run the same suite command with light after the worker count. This small set characterizes both directions. Keep those cases separate from the initial matrix and document whether any receiver used a clipped interpolation.
