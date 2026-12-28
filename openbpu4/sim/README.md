# OpenBPU4 simulation host

Use [E6](../../experiments/level3-rtl/e6-verilator/README.md)
for the prepared-input batch comparison. The local fixtures below
exercise the simulation host and individual kernel paths.

Run from the repository root. Input generation needs Bash, Python 3,
GNU coreutils, a little-endian C++17 host and the
[device toolchain](../kernels/README.md).
Full simulation adds Verilator, Make and the
[prepared Vortex FPU](../tools/prepare-fpu.sh).
Use a separate build directory per profile. No experiment checkout
or recorded replay is needed.

| Profile | Original tokens | Main heads | Selection |
| --- | ---: | ---: | --- |
| `csa24` | 24 Ki | 16 | Top-512 |
| `csa24x32` | 24 Ki | 32 | Top-512 |
| `csa88` | 88 Ki | 64 | Top-512 |
| `dots3` | 14 Ki | 8 | Top-2,048 BF16 diagnostic |

## Build and run

This example freezes two requests once, runs both configurations and checks
their complete raw output before any stream reduction.

```sh
out=$(mktemp -d)
sim=openbpu4/sim
export CSA_SCHEDULE=combined OB4_CORE_PS=3333
"$sim/build-inputs.sh" "$out/input" csa24
"$sim/sim.sh" "$out/build" 0 csa24
"$sim/sim.sh" "$out/build" 1 csa24
"$out/build/obj0/Vtb_v2" "$out/input" "$out/native" native full > "$out/native.log"
"$out/build/obj1/Vtb_v2" "$out/input" "$out/mixed" mixed full > "$out/mixed.log"
"$out/input/fixture" check "$out/native" 24576 native
"$out/input/fixture" check "$out/mixed" 24576 mixed
python3 -B openbpu4/test/kernel/kernel_contract.py --trace "$out"
```

Set `OB4_SCHEDULE_TRACE=1` before simulation to include optional core-0
cycle samples. The inventory checker reads the linked images in `input/`,
the two logs and any `schedule.txt` samples from the output directories.

For `csa88`, replace the checker history with 90112. For `dots3`,
unset `CSA_SCHEDULE` and run the checker with the frozen input directory
as its first argument after `check`.

```sh
"$out/input/fixture" check "$out/input" "$out/native" native
"$out/input/fixture" check "$out/input" "$out/mixed" mixed
```

The [service model](absolute_service.h) keeps external slots 5,000 ps apart
under `OB4_CORE_PS=5000` (default), `3333`, `2500` or `2000`.
[sim.cpp](sim.cpp) drives the same XRT boundary in both configurations.
The [testbench](tb_v2.sv) and generated [taps](taps.py) only observe
internal state. Profile arguments to `sim.sh` select the host layout.
Without one, `HISTORY`, `HEAD_BATCHES` and `DOTS3` select it and default to
the 24 Ki H16 CSA diagnostic.

The [streaming Indexer](../../doc/openbpu4/streaming.md) can start a
group before its predecessor retires. The host checks consecutive
issues in complete row-pair phases, with two setup and 54 tail clocks
per group. The `HART` service field sums individual group latencies and
can exceed elapsed busy time. The `fold_clear` field counts clocks spent
clearing the heap, including any that overlap K prefetch. Activity counts bank
accesses during selection and ordering. Each write enables one or both
52-bit halves. Direct rows need no bank access for publication.
Replay historical C2 activity with the source revision of the run.

## CPU checks

```sh
out=$(mktemp -d)
for check in check_absolute_service check_local_scores; do
    c++ -std=c++17 -O2 "openbpu4/test/kernel/$check.cpp" -o "$out/$check"
    "$out/$check"
done
c++ -std=c++17 -O3 -ffp-contract=off -DHISTORY=24576 -DHEAD_BATCHES=2 \
    -DTIES=1 -DSINK_ONLY=1 openbpu4/sim/fixture.cpp -o "$out/fixture"
"$out/fixture" selftest "$out" 24576
```

[CSA](fixture.cpp) and [dots3](dots3/fixture.cpp) share
[numerical reference code](../test/kernel/reference/).
The host keeps reference values outside the launched image. The CPU
checks exercise service, score observation and the prepared-data oracle
without simulating RTL.
