# Full-head streams on U250

This experiment reuses the [E12 stream generators and numerical contracts](../../e12-kernel-performance/stream/)
and the [production XRT transport](../../../../openbpu4/fpga/host/host.cpp).
The host overlay runs the same IRAM images on two qualified builds of the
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
python3 -B "$st/audit.py" "$out/input" "$n" full >"$out/images.json"
(cd "$out/input" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >"$out/inputs.sha256"
python3 -B "$u/fixtures.py" "$out/input" "$profile" >"$out/fixture.json"
bash "$u/build.sh" "$family" "$out/input" "$out/xrt"
python3 -B "$u/check.py"
```

The [independent checker](fixtures.py) verifies the actual descriptors,
payload separation, request-specific hashes, page mappings, live counts,
ordering and exact winners from stored FP32 scores with larger ID winning
ties. It does not recompute the scores. The numerical oracles generate
the expected outputs. The host checks linked Main bytes and constructs the
expected full DDR image for both modes without opening a device during
`--check`. Keep the fixture, layout, compiler versions and digests.

## Run and qualify

Follow the [E14 board admission checks](../README.md). Require a compatible
shell, passing post-route and DFX checks, readback of the generated CU
clock, calibrated DDR, explicit reservation checks and an idle board before
each load. Use the same device, bank, platform and real clock on both arms.
The advisory lock and XRT checks cannot establish authorization or exclude
all other users. Do not reset a shared board. Run one arm at a time.

For each qualified XCLBIN prepare an `image.json` from the verified reports
and metadata with `verified` true, `arm` equal to `native` or `andante`,
integer `mhz` (40 or 25), `interface` (platform UUID), `bank` (0) and
`uuid` (loaded image UUID). Use an existing shared lock file and a trusted SHA-256 manifest for the XCLBIN.
Retain the route, bitstream and image hashes
and the checks behind this record. Verify the XCLBIN hash immediately
before each run. The reducer checks the binding but cannot certify a bitstream.

```bash
# Set MODE to native on Native or mixed on Andante. Use the same out directory.
# Use one mutually agreed lock file and the site admission checks on this device.
r="$out/$MODE"
mkdir "$r"
exec 8<"$SHARED_LOCK"
flock -n 8
cp "$IMAGE_RECORD" "$r/image.json"
cp "$out/inputs.sha256" "$out/images.json" "$r/"
sha256sum "$out/xrt/board" "$out/xrt/host.cpp" >"$r/host.sha256"
sha256sum --check "$IMAGE_HASH_FILE"
(cd "$out/input" && sha256sum --quiet -c ../inputs.sha256)
"$out/xrt/board" "$MODE" "$out/input" "$r/raw" "$BDF" "$XCLBIN" | tee "$r/board.log"
(cd "$out/input" && sha256sum --quiet -c ../inputs.sha256)
sha256sum "$r/raw/output.bin" >"$r/output.sha256"
sha256sum --check "$r/host.sha256"
flock -u 8
```

The input data stays resident in a single address window between requests.
A single DDR BO covers disjoint request arenas. XRT syncs the initial and
final images in bounded chunks. The hardware execution watchdog is set per
launch. A timeout, status error, missing drain or mismatch invalidates that
stream. Retain individual failures without joining shorter runs.
All output bytes, unmodified scratch, guards and inactive locations are
checked. Native scores are observable in DDR for long streams. Native
IDs and short token-profile scores remain internal. Main output checks
their effect. Andante publishes the exact IDs. Do not require equal
whole-image hashes across arms with different scratch contracts.

## Compare

```bash
python3 -B "$u/compare.py" "$out/fixture.json" "$out/native" "$out/mixed" >"$out/pair.json"
```

Native submits A through F. Andante submits scan A, then five mixed
launches, then Main F. A mixed completion closes the preceding request
only after both Main and the following scan have joined. Capture `C1`
through `C6` at the first host observation of Done and Idle. For Andante
`C1` includes scan A and mixed A. The four observed intervals run from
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
* Ratios divide Native time by Andante time for identical work. Keep
  measured board results separate from E12 simulated service. Report real
  DDR, preparation and transfer boundaries with any performance claim.
