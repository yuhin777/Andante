# Common-clock cluster maps

Start from each full cluster after `flow.py close` has passed the standard
repair screen. Keep the repaired map and its reports intact. Use a fresh
output directory for each arm. From the repository root, run these commands
with the pinned E7 toolchain.

```sh
script=openbpu4/asic/frozen/clock.py
python3 -B "$script" map --arm andante --netlist repaired/work/netlist.v \
    --reports repaired/reports --out frozen-o
python3 -B "$script" verify --reports repaired/reports --out frozen-o
python3 -B "$script" sta --reports repaired/reports --out frozen-o --mode both
```

The mapper also accepts a gzip input ending in `.gz`. For Native use
`--arm native` with the corresponding repaired map and reports. Native
preserves every byte of the uncompressed input.

## Conversion checks

* `replay.v.gz` is the single mapped netlist for area, timing and activity.
  Both arms retain the common clock and every original register connection.
* `selector.json` records the parent and output SHA-256 digests over
  uncompressed bytes, plus the module, instance and old and new cell type
  for each edit. The paired scorer replaces two-level private K selector
  branches with two inversions and resizes the high-lane load driver.
  The verifier undoes the recorded substitutions, checks the recovered
  parent digest and regenerates the sizing decisions from that parent.
* `summary.json` carries the area and cell counts for the mapped netlist.
  ACT-B charges each entry in `buffers` at the BUFx4 price. Replaced buffers
  move to `repair_cells` under their new inverter types. The high-lane
  driver resize updates the logic inventory and hierarchy.

## Timing

The STA command repeats verification and uses the standard cluster
`timing.tcl`, SRAM views, I/O budgets and electrical checks. The `ideal/`
directory retains the baseline clock constraints. The `propagated/` run
sets a 20 ps input transition on the common clock and propagates it over
ideal wires. Both are pre-layout checks. Each mode writes `sta.json`, the
scripts and a `reports/` directory with detailed paths and diagnostics.

The structural tests require only Python.

```sh
python3 -B -m unittest discover -s openbpu4/asic/frozen -v
```
