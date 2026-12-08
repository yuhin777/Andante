# Programmatic dependent launch on the stock indexer

Use the [pinned native environment](README.md#native-forced-and-activity-records)
and an otherwise idle RTX 5090. [The probe](pdl.py) varies the binding's
`enable_pdl` switch for each fresh development case. An observer checks the
actual boolean at the native call. Arm order alternates by shape and design.
The observer does not change the argument or insert a device operation.

```bash
source sm120-analytical/probes/env.sh
python sm120-analytical/probes/pdl.py pdl-smoke --only b2-q256-h224k-random
python sm120-analytical/probes/pdl.py pdl
```

Preserve the complete output tree, the source revision, collection conditions,
and the separate [ordinary captures](README.md). On ICT 32 run

```bash
python3 pdl_check.py "$DATA/pdl" "$DATA/fresh" "$OUT"
```

The [checker](../pdl_check.py) compares the device and software identities,
untimed work digest, replayed winners, physical slots, BF16 output and the
launch topology. For each arm it keeps the unmarked complete interval,
the marked index interval and nine independent activity traces.
The index interval starts at the rows grid and ends before the first
mapping grid. Each trace has its own origin. For intervals ordered by
start, extend the covered union by the portion of each interval beyond
the previous maximum end. The sum of durations minus this union counts
overlap with multiplicity. The last end minus the first start also includes
uncovered gaps. The exposed portion of a later grid is a timeline statistic.
It cannot identify how much execution the scheduler permitted before a
dependency or how long the grid would take in isolation.

Report all arms and ratios separately. Do not replace a gate duration by
an exposed interval, subtract overlap from a measured kernel, calibrate
dispatch with these times or add the extra replays to the frozen sample.
