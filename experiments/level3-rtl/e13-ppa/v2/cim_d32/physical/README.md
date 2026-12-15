# Compare D32 receivers after clock synthesis and routing

Use the archived TT arithmetic netlists from [mat](../mat/README.md), full-row read traces from [glitch](../glitch/README.md), and the [column](../column/README.md) and [decoder](../decoder/README.md) studies. The isolation boundary is the loaded held Q output. K storage, control inputs, reduction FF, real clock buffers and data wiring belong to the receiver. The behavioral array, periphery and parent score engine are never synthesized into data FF for the area comparison.

## Physical contract

- Each 36 µm square uses the same utilization target, metal stack, clock target, simultaneous setup uncertainty, hold repair and output loads. Both Max and Min input delay apply. No false path is required. The fixed interface uses an upper arrival budget and a single conservative Q transition. The load study retains the timing budget, varies the input slew per edge, and drives the event model from interpolated SPICE crossing times.
- Mono places interleaved key and sense pins along one edge at the nominal column pitch. Twin opens a central gap. Mirror reverses the upper nibble groups on the opposite edge. Separate places key inputs on the opposite side of an unchanged monolithic Q port. These are macro boundary choices. Placement of the receiver cells is automatic. Only the pin order is constrained.
- [floor.tcl](floor.tcl) runs CTS, hold repair and global routing. [detail.py](detail.py) adds track-aligned pin shapes, a design repair on the registered-term arm, detailed route, OpenRCX and a second timing pass. The only constant nets marked special must be disconnected. Check the violation files and terminal log. Supply rails, tap insertion, metal fill, statistical variation and array routing are outside this receiver experiment.
- [rcx.py](rcx.py) regenerates SDF on the extracted SPEF. It checks simulator values on live edges, settled transition counts for all data drivers, and propagation of added hold and repair buffers. Each paired replay uses an independent geometry and delay graph. Clock and FF launches follow the synthesized tree. Apply the full net capacitance at the driver for Liberty power including coupling at unity. This is a scalar loading approximation for power. Distributed parasitics drive timing. Do not add a second wire charge or a second clock-pin charge to the receiver.
- [check_rcx.py](check_rcx.py) reconstructs nominal switching power at every instance from actual pin capacitance, wire and output charge, including the clock tree. Only dummy CTS loads can have an unannotated driver. Reject missing names including escaped hierarchy dots and generated indices. This verifies output charging only. It cannot validate multi-input short circuit energy, pulse shape or the internal power tables.

## Reproduction

Use Python 3.11 locally with assertions enabled. ROOT points to the ignored E13 results, F to the experiment directory, P to its physical subdirectory, MAT to the earlier mat archive. Set BASE to the first CTS input directory. Every stage directory must be new. Transfer flat stage files to the 5080 with a fresh reservation and run the indicated Python program with the CPU reservation as its only argument. Preserve the job inputs, tool fingerprints and output manifest for each return. Use the matching ORFS image and matched technology hashes.

~~~sh
python3 -B build.py "$MAT" "$BASE" mono
python3 -B build.py "$MAT" "$STAGE" twin,mirror direct_three quad_three
# Remote in each CTS stage
python3 -Bu build.py "$N"
mkdir reports
tar czf reports/cts.tgz -C raw .
~~~

Extract into mono and splits. Run the glitch procedure to obtain settled, nominal and sensitivity traces. For an early screen use price.py with the following staged directories. Only the mono global route has its own delay graph at this step.

~~~sh
python3 -B price.py "$P" "$STAGE" placed,nominal,strong,weak mono
python3 -B price.py "$P" "$STAGE" placed,nominal twin,mirror direct_three quad_three
# Remote in each price stage
python3 -Bu price.py "$N"
~~~

Extract the raw contents into powers and splitpower. For a routed comparison use detail.py as follows.

~~~sh
python3 -B detail.py "$BASE" "$STAGE"
python3 -B detail.py "$BASE" "$STAGE" quad_three-twin quad_three-mirror quad_three-separate
# Remote in each detailed routing stage
python3 -Bu detail.py "$N"
mkdir reports
tar czf reports/detail.tgz -C raw .
~~~

Extract the contents into detail and variants. For a new complete run stage the following jobs. The paired variants pass replays the same three non-default pin layouts at fixed and load-correlated slews. The optional paired pass without variants replays just the two generated D16 bus designs in both conditions for diagnosing naming or calibration changes.

~~~sh
python3 -B rcx.py "$P" "$STAGE"
python3 -B rcx.py "$P" "$STAGE" loads
python3 -B paired.py "$P" "$STAGE" variants
# Remote per job, with the corresponding program
python3 -Bu rcx.py "$N"
python3 -Bu paired.py "$N"
~~~

Extract the raw contents from the first two jobs to rcx and loaded. Extract fixed and loaded from the variants job into variant_power and variant_loaded. Only accepted inputs go into the joined results. For historical mixed revisions consult the local run record.

~~~sh
python3 -B check_rcx.py "$F" > "$P/check_rcx.json"
python3 -B ledger.py "$F" > "$F/ledger.json"
~~~

[loaded.py](loaded.py) uses separate rising and falling curves. Clamp loads below the lowest measured point to that point and reject extrapolation above the last point. The same per-pin load and transition profile applies to all operands. [ledger.py](ledger.py) reconstructs exact rising events per held response and key bit without bridging independent streams. Count both driver loads and route segments once. Charge the first clock buffer separately. Include every idle memory cycle and the entire fixed-duration receiver window. The displayed write scenario amortizes one balanced write across the archived reads per word. It is a memory-side sensitivity separate from steady execution.

The explicit control allowance represents upstream valid, address, command capture and pulse creation. Its effective switched capacitances and register counts are scenario inputs. The equal-capacity area uses a two-half LEF proxy. Report receiver cell, array and allocated areas separately. None of these boundaries includes K64 alignment, the score engine, Rank or the system. A near-memory implementation has access to the same register choices, arithmetic, sensing and layout.

For a hold-path diagnostic, run hold.py with an existing mono load-profile input bundle and a fresh stage directory. Run python3 -Bu hold.py inside that managed job. Compare the min data-input, command and register reports, and retain the full negative path list. The diagnostic does not change the min input delays.

For the extended low-load curve, first extract the light column results under column/light. Then repeat rcx.py staging with loads light, and with variants loads light. Extract the two sets under light and variant_light. The light profile rejects out-of-grid inputs on both ends. Tables with the loaded prefix retain the earlier lower clamp as an explicit sensitivity. The light prefix refers to the wider interpolation grid. Report the minimum input checks independently of the sampled SPICE crossing times.
