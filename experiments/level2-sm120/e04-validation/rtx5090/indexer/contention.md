# E4 · Diagnosing contention on shared index keys

Start with the [same two builds, launcher, capture and native blocks](README.md#build-and-inputs).
Run the stock and disabled controls there first. Use Python 3.10+ with NumPy
1.22+ for packet analysis. Set `SERVICES` to the archived E7
[`services.json`](../../../e07-design-space/README.md). Use a fresh study
directory. Keep the board, kernel, SM count, launch, input hashes and CUDA
toolchain fixed. Run all builds and replays on the RTX 5080 host.

## Check the router and analysis

The fixture links the actual optional runtime. It probes the FIFO reply
pointer with two memory inputs contending for one SM. It also sends both
orders of a two-output burst through one request input, with and without
multi-grant. The publication result is a regression control.

```bash
set -eo pipefail
sim="$OUT/indexer/simulator"
libdir=$(dirname "$sim/$(awk '{print $2}' "$OUT/indexer/runtime.sha256")")
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$sim/src/gpgpu-sim" \
    "$idx/test_router.cpp" -L"$libdir" -Wl,-rpath,"$libdir" -lcudart -o "$OUT/test_router"
env -u ANDANTE_NETWORK LD_LIBRARY_PATH="$libdir" "$OUT/test_router"
for net in reply-rr request-voq single; do
    LD_LIBRARY_PATH="$libdir" ANDANTE_NETWORK="$net" "$OUT/test_router"
done
python3 -B "$e4/test_window.py"
python3 -B "$e4/test_study.py"
```

## Run the pairs

Use the variables from the build instructions. Keep each pair on the same
eight CPUs. The 35-minute limit, progress check and numerical checks in the
[base recipe](README.md#run-and-check) also apply here. A complete trace has
one 48-byte row per committed K sector. The analysis accepts the binary or
its gzip equivalent. Keep the output directories separate from ordinary
replays. Use the calibrated set first.

```bash
study="$OUT/contention"
mkdir "$study"
diagnose_keys() {
    local variant=$1 mode path
    shift
    for mode in "$@"; do
        path="$study/$variant-$mode"
        python3 -B "$e4/replay.py" "$mode" "$OUT/indexer" "$OUT/launchers" \
            "$INPUTS" "$NATIVE" "$path" --study "$variant"
        if [[ -e "$path/sectors.bin" ]]; then gzip -1 "$path/sectors.bin"; fi
    done
}
diagnose_keys uniform off85 D J D85
calibrated=(uniform sync random permuted spread4 spread8 base32 base4k base64k
            rotate r2 r4 r8 striped4 private)
for variant in "${calibrated[@]:1}"; do diagnose_keys "$variant" D J; done
python3 -B "$e4/study.py" "$study" "$NATIVE" "$SERVICES" \
    "${calibrated[@]}" > "$OUT/calibrated.json"
```

Run the optional router controls when FIFO arbitration warrants investigation.
The switches apply to a single process. Each intervention gets its **own**
disabled Q85 baseline and timing comparison with the archived hardware.
Retain even a failed timing gate in these diagnostic comparisons. Leave all
publication files and the calibrated case directories intact.

```bash
diagnostics=(reply-rr single request-voq)
for variant in "${diagnostics[@]}"; do diagnose_keys "$variant" off85 D J; done
python3 -B "$e4/study.py" "$study" "$NATIVE" "$SERVICES" \
    "${calibrated[@]}" "${diagnostics[@]}" > "$OUT/h64.json"
stress=(uniform private random request-voq)
for variant in "${stress[@]}"; do diagnose_keys "$variant" DH32 H32; done
python3 -B "$e4/study.py" "$study" "$NATIVE" "$SERVICES" \
    --frame 320 "${stress[@]}" > "$OUT/h32.json"
```

## What changes

All profiles use producer `i` on SM `floor(170 i / 128)`. The [layout file](layouts.py)
records owner count, byte offset and one row per producer with skew, owner and
sector rotation. D holds two CTAs until completion. D85 holds all 170 and
checks the entire D packet trace, including commit order, against the same
release edge. J always starts with the first Q85 CTA. H32 changes the frame
and group count, preserving useful clocks and the CSA consumer.

| Profiles | Perturbation relative to uniform shared K |
| --- | --- |
| uniform, sync, spread4, spread8 | Start at `floor(i × span × F / 128)` for spans 1, 0, 4, 8. Count skew from common release. |
| random, permuted | Seed 713. Sample uniformly from [0,F) with replacement or shuffle the exact uniform starts among SMs. |
| base32, base4k, base64k | Shift the cold allocation by 32, 4,096 or 65,536 bytes. Preserve 32 B alignment. |
| rotate | Start at sector `floor(34 i / 128)` within each block and wrap once. Same physical set and logical group. Only the order changes. |
| r2, r4, r8, private | For R owners use `floor(i R / 128)`. Each disjoint pool spans all groups of one scan. Private means R = 128. |
| striped4 | Use `i mod 4`, spreading an owner's SMs and phases across the window. |
| reply-rr | Make the FIFO reply round-robin pointer relative to its first input. |
| single | Disable multiple grants to a single request input on one clock. Retain FIFO. |
| request-voq | Enable the existing virtual output queues for requests only. Retain the total input limit, output walk and multi-grant. |

## Audit and interpretation

Each trace row has twelve little-endian unsigned 32-bit words. In order they
are SM, issue ordinal on that SM, physical sector offset from K base, decoded
channel, bank, subpartition, issue edge, SRAM commit edge, request queue wait,
FIFO predecessor delay, reply queue wait and L2 outcome. Outcome 1 is a direct
hit, 2 generates a read and 3 is accepted without a new read through a pending
or merged access. The DRAM hook counts actual read commands independently.

[study.py](study.py) verifies every tag, address and decoded destination,
reconstructs completion, stalls, retries and credit peaks, checks the actual
network mode, and pairs scans by frame and layout. `sites` contains the SM
breakdown. `packets.issue_windows` counts accepted K injections in 1,024-clock
bins by L2 output, before routing. Request and reply wait run from push to
crossbar grant. Full-process router, L2 and DRAM counters include the trailing
kernel in D. Pending hits and MSHR hits overlap other L2 counters.

For held FIFO multi-grant scans, `packets.hol` counts idle destination ticks
while the packet is hidden behind other destinations. Keep same-pair ordering
and the recorded grants. Exclude every output that could have filled.
These opportunities overlap across packets. The broader predecessor time
also includes unavoidable service to a busy destination. Neither quantity
can be added to the DMA's exposed stall clocks. FIFO conflicts count competing
head packets. VOQ exposes more simultaneous destinations per input and changes
the population used by that counter.

[window.py](window.py) applies the existing fixed-latency recurrence to these
group counts at the replay clock. It uses the matched Q85 active interval as
input and integrates the v4 common bandwidth scale over producer starts and
completions. One scenario charges every logical key byte to external memory.
The other charges one copy per owner. Both charge the full CSA payload.
These are payload assumptions, independent of physical burst counts. Compare
absolute intervals before ratios. This calculation omits the full scheduler,
query preload, preparation, selector, output publication and joins. A real
pause can move a selector watermark. Do not apply a measured scan multiplier
directly to full-request predictions.
