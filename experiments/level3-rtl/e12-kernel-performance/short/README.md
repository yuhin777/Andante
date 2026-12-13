# Short index and attention kernels

Start with **`csa24`** to look for overlap on the proposed [two-core Andante-OpenBPU4](../../../../doc/andante-openbpu4/experiments.md). Use the [revision 1 controls](../csa/README.md#measure-latency-and-interior-intervals) with `--suite interval` for interior timing on existing RTL. It has a different selector, handoff, attention precision and minimum batch size.

## Choose a shape

Four consecutive suffix rows give each core **one complete two-row scan**. A shorter suffix leaves a row slot or a core empty. Each row scores the entire visible prefix with all 32 or 64 D128 index heads. Keep exact Top-512 or Top-2,048. Reduce the number of independent **attention** heads in multiples of eight, the [native M8 batch](../../../../doc/openbpu4/sparse-attention.md#bounded-panel-schedule). Every active head visits the full ordered list and uses its original dimensions, precision, normalization and any sink. Both arms compute the same heads.

| Case | Original tokens in Ki | Attention heads | Purpose |
| --- | ---: | ---: | --- |
| `csa24` | 24 | 8 | First mixed launch, 128 local and 512 compressed visits per head |
| `csa12`, `csa48` | 12, 48 | 8 | Halve or double the scan at fixed consumer work |
| `csa24x16` | 24 | 16 | Change only the number of consumer heads |
| `csa48x16` | 48 | 16 | Double both parts and check sensitivity to fixed costs |
| `csa192x64` | 192 | 64 | Occasional long, full-head check with the same four rows |
| `ernie20` | 20 | 8 | BF16, H64, 2,048 remote visits followed by 128 local visits and one sink |
| `kimi32` | 32 | 8 | BF16, H32, 2,048 token visits and a shared list |
| `mistral32` | 32 | 8 | Same index shape as Kimi with the Mistral FP8 latent consumer |
| `glm144` | 144 | 8 | H32, 512 groups expanded to 2,048 tokens plus the causal tail |

For CSA, 24 Ki / 8, 48 Ki / 16 and 192 Ki / 64 have **768 visible compressed entries per active attention head** on the last row. The short case executes one eighth of the long case's score groups and head batches. It also selects 1/12 of the last row's candidates instead of 1/96. Merge frequency, cache behavior, reuse and launch costs can all change. Run the full-head check before drawing conclusions about long contexts. Keep [full-workload comparisons](../../../../doc/andante-openbpu4/experiments.md#workload-matrix) separate.

## Generate and build

Run from the repository root. The planner needs Python 3.11 and libm. The last command needs RV64 bare-metal GCC and binutils.

```sh
src=experiments/level3-rtl/e12-kernel-performance/short
python3.11 -B -m unittest discover -s "$src" -p 'test_*.py' -v
python3.11 -B "$src/kernels.py" csa24
tmp=$(mktemp -d)
python3.11 -B "$src/kernels.py" csa24 --emit "$tmp/case"
"$src/build-scans.sh" "$tmp/case"
```

- [kernels.py](kernels.py) emits `plan.json` and one independent prepared index image per request. The default is two requests. Each image contains two 128 B descriptors, four Q rows, one shared K pool and poisoned ID space. The plan records physical DDR addresses, the minimum scan aperture and per-core **score-only** clocks. Use `--first-head 8` to rotate an M8 slice without changing the index data. Use `--ki` for a separate calibration run.
- Dense unit-scale E2M1 signs give `dot = 128 − 2 × popcount(q XOR key)`. Signed integral weights of magnitude at most 127 keep all sums exact in FP32. Compare the [streaming selector](../../../../test/openbpu4_andante/folded.py) with a full sort. Keep `*.expected.ids` and `*.expected.json` on the host. They contain ordered little-endian i32 lists, logical visits and row merge events. These inputs isolate ownership and selection. Keep rounding, distribution and [numerical qualification](../../../../doc/andante-openbpu4/verification.md) as separate tests.
- [scan.S](scan.S) builds standalone **index-only** programs for the [proposed image](../../../../doc/andante-openbpu4/supported_instructions.md#capability-and-instruction). Require capability `01` and two cores. Load every request image from the plan into one DDR arena at its own `base − ddr_base` offset. Start a scan with the corresponding `*.scan.bin`, `expected_ctas_per_core=1` and `0x02c=4`. Core c submits descriptor c from SMEM row 511. A missing submission must fail the join. After successful completion compare the entire ID array and verify that every other byte is unchanged, including the neighboring request.
- The generator stops at logical visits. The new two-row RTL, physical KV and page fixtures, full native and mixed programs and numerical attention oracles remain to be implemented. Reserve all of those buffers separately and check aggregate capacity. An index-only B binary cannot execute the mixed step.

## Time the same work

Start each schedule with pristine images. Use independent histories, outputs and page tables. The table shows two requests A and B. Each arrow below is a **successful cluster join and fresh launch**. Reject all outputs of a failed launch.

| Schedule | Launch sequence | Scan rows |
| --- | --- | --- |
| Native or enabled idle | native A → native B, consume each local list in its owner | 0, 0 |
| Serial | scan A → attend A → scan B → attend B | 4, 0, 4, 0 |
| Mixed | scan A → (attend A alongside scan B) → attend B | 4, 4, 0 |

Program `0x02c` only on an image that exposes it. Zero denotes a launch without an indexer submission. The baseline wrapper has no scan-row setting.

For a mixed CTA, one warp submits B's tile and a second consumes rows c and c+2 of **joined A** on core c. Keep the descriptor at `0xff80` disjoint from [attention scratch](../../../../doc/openbpu4/sparse-attention.md#common-attention). Pass A's row count separately. TMA the entire joined list once per row, wait for completion and retain it across active head batches. Release A only after its final reader. The middle join covers both A's outputs and B's ID stores. Verify all gathers, active outputs and required LSE, plus untouched guards on omitted heads. Never supply golden IDs to a timed pair.

1. Measure the fastest qualified native index time N to local list readiness and its attention time A. From the serial launches measure scan B through join I and consumption of A including reload C. Keep consistent launch boundaries. A useful initial band is **`N/(N+A) ≥ 0.5` and `0.8 ≤ I/C ≤ 1.25`**. These are screening criteria. More index work alone can leave the consumer idle.
2. Start with one shape. If the consumer dominates, increase Ki. If the scan dominates, decrease Ki. Try `Ki × C/I` rounded to a nearby whole Ki, then remeasure. Retain both flanks and freeze shapes before timing mixed execution. Test BF16 ERNIE and Kimi early. Exact CSA FP8 PV emulation can move the crossing substantially.
3. Time the middle launch M. Compare M with `max(I,C)` and `I+C` to expose contention and launch savings. Include fill and drain in the two-request comparison. Even with identical requests and perfect overlap the pair costs `I + max(I,C) + C`. A longer stream has a different limit. Report elapsed clocks and host simulation time separately. Partial-head kernels cannot establish completed model rows/s or application speedup.

## Measure independent requests

Keep **four suffix rows per request**. A single longer suffix still has just one request join. Instead, vary the number of consecutive independent requests. Each request has a different seed and a disjoint DDR span. For m requests, native has m launches, serial has 2m, and mixed has one scan, m−1 mixed launches and one final consumer. Keep one scan request live per launch. After each successful mixed join, the next consumer may read that scan's IDs.

| `--requests` | Total rows | Mixed launches between fill and drain | Use |
| ---: | ---: | ---: | --- |
| 1 | 4 | 0 | Single-request latency and correctness |
| 2 | 8 | 1 | One overlap opportunity, including both edges in the total |
| 4 | 16 | 3 | One interior completion interval for a four-row request |
| 8 | 32 | 7 | Five interior intervals to check the short estimate |

For each arm start a continuous 64-bit tick counter before the first preload. Retain all launch gaps, visibility checks and final drains. Record successful joins of **consumer outputs** in request order as `t[0..m−1]`. Include native completions. A scan-only join publishes IDs and contributes no consumer sample. Independent per-launch durations can omit host and preload time.

Use `t[m−1]` for the total. For m≥4 take the mean of `t[i]−t[i−1]` for i=2..m−2. This excludes both the first gap and the last consumer-only transition. Four requests give `II = t[2]−t[1]`. Predict eight requests as `t[3] + 4 × II` for each arm and compare with `t[7]` from the eight-request run. Keep both the interval ratio and the total ratio. Confirm with repeated inputs and a matched active-count sweep before reporting steady throughput.

The [join reader](joins.py) accepts a JSON object keyed by `native`, `serial` and `mixed`. Each entry has `plan_sha256` from `joins.plan_digest(plan)`, a shared `config_id` identifying the build pair, fixture version, clock and memory service, and an ordered `events` list. Copy each planned step's four fields and add `tick` and `first_err` from the observed completion. Require every step, strictly increasing ticks and zero errors. Verify the physical inputs, programs and outputs separately with the replay oracle. A single request gives identical serial and mixed schedules. Treat a difference there as a control discrepancy.

The optional `--check` compares the four-request prediction with an eight-request run at the same configuration and shape. Match all four initial request images. Report signed relative errors as `prediction / observation − 1` for each arm and ratio.

```sh
python3.11 -B "$src/kernels.py" csa24 --requests 4 --emit "$tmp/four"
python3.11 -B "$src/kernels.py" csa24 --requests 8 --emit "$tmp/eight"
# Once the proposed device and consumer provide validated launch traces
python3.11 -B "$src/joins.py" "$tmp/four/plan.json" "$tmp/four-joins.json" \
    --check "$tmp/eight/plan.json" "$tmp/eight-joins.json"
```
