# Full-head streams on U250

Follow [E8](../../e8-fpga/README.md) to build, prepare and run the comparison.
The driver reuses the [E6 stream generators and numerical contracts](../../e12-kernel-performance/stream/)
and the [production XRT transport](../../../../openbpu4/fpga/host/host.cpp).
The production stream mode runs the same IRAM images on two qualified builds of the
dual-core processor. It changes no RTL. Test the three initial shapes for
correctness and use only six independent requests for the long streams.

| Profile | Generator | Index heads | Main heads | Initial tokens / requests |
| --- | --- | ---: | ---: | --- |
| csa | csa | 64 | 64 | 90112 / 2 |
| glm | fp8 | 32 | 64 | |
| ernie | token | 64 | 64 | |
| kimi | token | 32 | 96 | 8192 / 1 |
| mistral | fp8 | 32 | 64 | |
| dots3 | token | 64 | 128 | 8192 / 1 |
| axk2 | fp8 | 64 | 64 | |

For each profile run 131072, 262144 and 524288 original tokens visible to
the last suffix row. Always use four causal rows and all heads. The inputs
are generated at the prepared operand boundary of a single sparse attention
layer. In particular the FP8-KV paths follow the [OpenBPU4 arithmetic](../../e12-kernel-performance/stream/fp8/).
These tests do not run full language models.

## Additional four-row preflight at 1,048,576 tokens

The fixture checker also accepts full-head streaming inputs at this
length. The table gives the storage required by the generated layouts
and the count that fits in one 4 GiB DDR aperture. These are capacity
limits. The E8 matrix and its archived measurements remain unchanged.

| Profile | MiB per request | Maximum requests by capacity |
| --- | ---: | ---: |
| CSA | 169 | 24 |
| GLM | 555 | 7 |
| Mistral, A.X-K2 | 746 | 5 |
| ERNIE, Kimi, dots3 | 1,242 | 3 |

Two requests fit all seven profiles. The multi-command host accepts
batches of 1, 2 or 6 within the aperture. Other batch sizes require
the [single-command path](../../e12-kernel-performance/stream/one/)
and its own linked program and CTA checks. Keep a different batch
separate from six-request rate measurements.

<details>
<summary>Manual fixture generation and board checks</summary>

## Prepare one shared fixture

Run from the repository root on 64-bit Linux with Python 3.10+, C++17,
GNU coreutils, a RISC-V bare-metal toolchain, patch and XRT 2.16.
Use fresh paths outside the checkout. The board mode suppresses large
simulator-only traces. The largest cases need several GiB each for input,
reference and readback plus XRT buffers. Allow at least 24 GiB of free
host RAM per running case, and check both disk space and contiguous bank
capacity. Generate each shape once for both arms.

```bash
set -euo pipefail
st=experiments/level3-rtl/e12-kernel-performance/stream
u=experiments/level3-rtl/e14-fpga/stream
out=$(mktemp -d)
family=token profile=kimi tokens=131072 n=6 heads=96
unset TOKEN_SCORES
OB4_BOARD=1 OB4_BOARD_JOBS=4 bash "$st/$family/build.sh" \
    "$out/input" "$profile" "$tokens" "$n" "$heads"
python3 -B "$st/audit.py" "$out/input" "$n" triple >"$out/images.json"
(cd "$out/input" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >"$out/inputs.sha256"
python3 -B "$u/fixtures.py" "$out/input" "$profile" >"$out/fixture.json"
openbpu4/fpga/host/build.sh "$out/xrt" --stream "$family" "$out/input"
python3 -B "$u/check.py"
```

The [independent checker](fixtures.py) verifies the actual descriptors,
payload separation, request-specific hashes, page mappings, live counts,
ordering and exact winners from stored FP32 scores with larger ID winning
ties. It does not recompute the scores. The numerical oracles generate
the expected outputs. The host checks linked Main bytes and constructs the
expected full DDR image for all modes without opening a device during
`--check`. Keep the fixture, layout, compiler versions and digests.

## Run and qualify

Follow the [production reservation and platform checks](../../../../openbpu4/fpga/README.md#run-on-a-reserved-board).
Set `BDF`, export `SHARED_LOCK` and point `OB4_BUILD` to the qualified
build root. Keep the build-generated image records, route reports,
CDC review and trusted hashes. Run one arm at a time on the same device.
The reducer checks the binding but cannot certify a bitstream.

```bash
for mode in native serial mixed; do
    arm=native
    if [[ $mode != native ]]; then arm=andante; fi
    r="$out/$mode"
    sha256sum "$out/xrt/board" openbpu4/fpga/host/host.cpp >"$out/$mode.host"
    (cd "$out/input" && sha256sum --quiet -c ../inputs.sha256)
    openbpu4/fpga/host/run.sh "$mode" "$out/xrt/board" "$out/input" "$r" "$BDF" "$OB4_BUILD/u250/$arm"
    cp "$out/inputs.sha256" "$out/images.json" "$r/"
    mv "$out/$mode.host" "$r/host.sha256"
    sha256sum --check "$r/host.sha256"
    (cd "$out/input" && sha256sum --quiet -c ../inputs.sha256)
done
```

The input data stays resident in a single address window between requests.
A single DDR BO covers disjoint request arenas. XRT syncs the initial and
final images in bounded chunks. The hardware execution watchdog is set per
launch. A timeout, status error, missing drain or mismatch invalidates that
stream. Retain individual failures without joining shorter runs.
All output bytes, unmodified scratch, guards and inactive locations are
checked. Baseline scores are observable in DDR for long streams. Baseline
IDs and short token-profile scores remain internal. Main output checks
their effect. Andante publishes the exact IDs. Do not require equal
whole-image hashes across arms with different scratch contracts.

</details>

## Compare

To recheck a case from the [board run](../../e8-fpga/README.md#run-on-a-reserved-board)
without opening a device, set `out` to the board output directory and run

```bash
case_dir="$out/csa-128"
python3 -B experiments/level3-rtl/e14-fpga/stream/compare.py \
    "$case_dir/fixture.json" "$case_dir/native" "$case_dir/mixed" --serial "$case_dir/serial"
```

Use Native / Serial and Native / Async command time ratios for the
prepared-input sparse path. Require all three complete readbacks and the
same Andante DDR digest in both schedules. Omit `--serial` only to read a
historical two-schedule archive.

Native submits A through F. Serial alternates a scan and Main for each
request. Async submits scan A, then five mixed
launches, then Main F. A mixed completion closes the preceding request
only after both Main and the following scan have joined. Capture `C1`
through `C6` at the first host observation of Done and Idle. For Andante
`C1` includes scan A and mixed A. As diagnostics, the four observed intervals run from
`C1` to `C5`. Report `4 / (C5 - C1)` requests per second, the intervals,
prefix rates, population coefficient of variation, fill, drain and finite
time. A short correctness run has no interior rate. A six-request sample
cannot establish stationarity for an arbitrary queue depth.

* `observed_seconds` uses the monotonic host clock with the initial bulk
  upload subtracted. Fill retains the initial idle check and upload logging.
  Differences retain code uploads, IRAM preload, CSR
  access, diagnostics, polling and host scheduling. Both arms use the
  same driver. Andante reads additional engine counters.
* `execution_cycles` accumulates the CU elapsed counters. It excludes
  host gaps and the IRAM preload. Its derived active rate is a separate
  diagnostic. Do not substitute it for observed throughput.
* `commands_seconds` includes all launch calls through the final checks.
  `data_seconds` spans initial DDR upload through final download, including
  readback buffer allocation. Device setup, bulk H2D/D2H and code transfers
  are also reported separately. Preparation, offline verification and
  writing the readback file are outside this interval.
* Ratios divide Baseline time by Andante time for identical work. Keep
  measured board results separate from E6 simulated service. Report real
  DDR, preparation and transfer boundaries with any performance claim.
