# Internal check · Shared-key contention controls

Use the [base setup and disabled controls](README.md#build-and-inputs) first.
Keep the same shell, board, launcher and inputs. Use a fresh directory, the
same eight CPUs per D/J pair, NumPy 1.22+ and gzip. No scheduler or external
service calibration is needed for the simulation or packet audit.

## Router regression

Link the [fixture](../../../../../tools/flashgpu-sim/rtx5090/indexer/test_router.cpp)
to the optional runtime. It exercises competing replies and both traversal
orders for two destinations on one input.

```bash
sim="$OUT/indexer/simulator"
libdir=$(dirname "$sim/$(awk '{print $2}' "$OUT/indexer/runtime.sha256")")
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$sim/src/gpgpu-sim" \
    "$idx/test_router.cpp" -L"$libdir" -Wl,-rpath,"$libdir" -lcudart -o "$OUT/test_router"
env -u ANDANTE_NETWORK LD_LIBRARY_PATH="$libdir" "$OUT/test_router"
for net in reply-rr request-voq single; do
    LD_LIBRARY_PATH="$libdir" ANDANTE_NETWORK="$net" "$OUT/test_router"
done
```

## Paired replays

Run the calibrated network first. Each launch uses a fresh process and the
[base acceptance checks](README.md#timing-and-acceptance). The driver clears
inherited Andante and simulator overrides. Only `--study` enables packet
tracing and router metrics. `D85` holds all 170 CTAs and checks its entire
sector trace against D, which holds two.

```bash
mkdir "$OUT/contention"
diagnose_keys() {
    local variant=$1 mode path
    shift
    for mode in "$@"; do
        path="$OUT/contention/$variant-$mode"
        python3 -B "$e4/replay.py" "$mode" "$OUT/indexer" "$OUT/launchers" \
            "$INPUTS" "$NATIVE" "$path" --study "$variant"
        if [[ -e "$path/sectors.bin" ]]; then gzip -1 "$path/sectors.bin"; fi
    done
}
diagnose_keys uniform off85 D J D85
calibrated=(uniform sync random permuted spread4 spread8 base32 base4k base64k
            rotate r2 r4 r8 striped4 private)
for v in "${calibrated[@]:1}"; do diagnose_keys "$v" D J; done
python3 -B "$e4/study.py" "$OUT/contention" "$NATIVE" \
    "${calibrated[@]}" > "$OUT/calibrated.json"
```

For a subset pass only completed variants. Each calibrated pair uses
`uniform-off85`. The optional S4 interventions each require a separate
`off85`. Report even a failed S4 timing gate. Never substitute an alternate
router for the calibrated control. H32 changes the indexer only.

```bash
diagnostics=(reply-rr single request-voq)
for v in "${diagnostics[@]}"; do diagnose_keys "$v" off85 D J; done
python3 -B "$e4/study.py" "$OUT/contention" "$NATIVE" \
    "${calibrated[@]}" "${diagnostics[@]}" > "$OUT/h64.json"
stress=(uniform private random request-voq)
for v in "${stress[@]}"; do diagnose_keys "$v" DH32 H32; done
python3 -B "$e4/study.py" "$OUT/contention" "$NATIVE" \
    --frame 320 "${stress[@]}" > "$OUT/h32.json"
```

[Layouts](layouts.py) generate `scan.txt` for every enabled scan. The first
line holds the case label, expected CTAs, hold flag, frame, group count and
phase. Next come owner count and byte offset, then skew, owner and rotation
for each of 128 producer ranks. Owners use disjoint pools of 1,088 bytes per
group. All offsets preserve 32 B alignment.

| Control | Change relative to shared K on the publication network |
| --- | --- |
| S1 · uniform, sync, spread4, spread8 | Skew `floor(i × span × F / 128)` with spans 1, 0, 4 and 8. |
| S1 · random, permuted | Seed 713. Draw from [0,F) with replacement or shuffle the same uniform skews across SMs. |
| S2 · base32, base4k, base64k | Displace the cold K base by 32, 4,096 or 65,536 bytes. |
| S2 · rotate | Start at sector `floor(34i/128)` and wrap within the group. |
| S3 · r2, r4, r8, private | For R owners use `floor(iR/128)`. Private has 128 owners. |
| S3 · striped4 | Use `i mod 4` to spread each owner's phases and SMs. |
| S4 · reply-rr | Advance the FIFO reply pointer relative to its first input. |
| S4 · single | Disable multiple grants per input on requests only. |
| S4 · request-voq | Enable virtual output queues on requests only. Keep the total input limit and FIFO replies. |

## Recompute and interpret

[Analysis](study.py) accepts `sectors.bin` or its gzip equivalent. Each
committed K write supplies twelve little-endian uint32 words, in order
SM, issue ordinal on that SM, sector offset from K base, channel, bank,
subpartition, core issue edge, SRAM commit edge, request wait, FIFO predecessor
delay, reply wait and L2 outcome. Outcomes 1, 2 and 3 mean direct hit, new
read and merge or forward. The replay records the uncompressed trace digest.

- `cases` contains first-free intervals, per-SM `sites` and wait distributions.
  At equal core and network clocks the router advances before SM injection.
  The absolute grant is `issue + 1 + request wait`. To compare permuted
  launches match by skew and physical sector, then compare the first four
  groups before any slot can be reused.
- `sites[].exposure` divides recurring stalls at the first free edges after
  the last issue, last grant and last write of each group. Each boundary is
  clipped to the previous frame end before differencing. These are observed
  states during a gap. Earlier queueing can affect all three.
- `packets` verifies every tag and address, credit peak, slot reuse and
  completion. `issue_windows` counts K injections by output in 1,024-clock
  bins. For held multi-grant FIFO scans, `hol` counts idle output opportunities
  hidden by earlier heads for other outputs, preserving same-pair order and
  excluding possibly full outputs. These per-sector counts can overlap.
- Router waits end at grant. FIFO conflicts count competing heads and VOQ
  exposes more destinations. Process totals include any trailing grid.
  Count accepted accesses once, excluding reservation retries. Pending hits
  and MSHR hits overlap. Count 32 B per logical sector and 64 B per modeled
  DRAM burst, using actual read column commands for K.
- Cross-check `uniform-off85/D/J` and `private-D/J` against `off85/D/J`
  and `DP/P` in the base results. Compare CTA boundaries, output hashes,
  `memory` and `scan`. The upstream parallel push totals can race and the
  legacy DRAM read summary truncates a sector-to-burst ratio. Use the serial
  grant counters, cluster sums and per-controller counts. Upstream cache
  warming can truncate high addresses. The retirement callback has a potential
  race, so the scorer requires exactly one record.

## Optional v4 comparison

Pass `--board FILE` to the same study command for [absolute forecasts](window.py).
Use the `board` object in an archived projection `services.json` or extract the same
input from the frozen calibration using the [board reader](../../../e05-operator/prefill/board.py).
Set `CALIBRATION` to the [frozen run directory](../../../e05-operator/prefill/README.md) with the referenced probe run beside it.

```bash
python3 -B "$e4/../../../e05-operator/prefill/board.py" \
    --calibration "$CALIBRATION" --out "$OUT/calibration.json"
python3 -B "$e4/study.py" "$OUT/contention" "$NATIVE" \
    --board "$OUT/calibration.json" uniform private > "$OUT/windows.json"
```

`comparisons` retains the observed intervals. The optional forecast uses
the matched simulated Q85 control, rescales the fixed latency to 2,895 MHz
with rounding up and uses 136 credits. It integrates the v4 common bandwidth
factor, charging full CSA payload and either all K bytes or one copy per
owner externally. Compare absolute durations before ratios. This calculation
excludes the full scheduler and selector. Delays may move selector watermarks.
