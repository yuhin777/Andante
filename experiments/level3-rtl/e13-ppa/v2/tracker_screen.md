# Commit to L1D control path

Use this Native-only screen to compare changes in commit reservation counts, Barrier logic and command grants. First reproduce an observed C5 path from the repaired graph. Then replace all three control blocks with separate fresh maps of the C9 baseline and candidate. The C5 replay calibrates the cut. Rank only the two freshly mapped cases against each other.

## Boundaries

- Extract the C5 hart 0 Tracker, Barrier, Router, complete L1D, four bank wrappers, asynchronous control gates and core fence owner logic from the sealed repaired graph. Retain the actual fence merge, its side receivers and fence completion feedback. All internal links use their mapped pin capacitances. The tracker counts, Barrier permission, command arbitration, merged fence and RAM control have no synthetic port load between them.
- The Native profile enables K32, direct fetch and Vector, and disables both Indexers. C5 uses its original mapped status. C9 and its successor use compact status. Set the candidate Router attention parameter when present. One request payload broadcasts to all eight external lanes. Only the four lower valid inputs are independent, the upper four are zero and all responses are ready. These are link-time bindings. The independent maps retain any generic eight-port logic that is not specialized within the production module.
- The other execution units, SIMT, SMEM and L2 are outside this graph. Keep the common rising clock, synchronous reset, abort and mapped reset gating. Omitted loads change reset fanout. Time the remaining interface pins independently, including controls such as flush that a parent can further constrain in hardware. External outputs get the standard 3.898 fF load. Inspect aliases on unrelated outputs separately. External I/O paths, the register count of the wrapper and the cut-wide worst slack cannot estimate a full cluster.
- Apply the sealed local and receiving-side buffer transforms to each fresh control block and charge their area. The sum in the summary covers the three remapped modules only. The fixed L1D and parent gates are outside that sum. Retain their C5 buffer placement. Use the archived RVT TT views, ideal clock and wires, a 2000 ps period, 50 ps setup uncertainty, 100/0 ps maximum/minimum I/O delays and 20 ps input transitions. No exceptions. The exact archived macro interface uses 1 fF inputs and scalar setup, hold, read latency and slew. This proxy cannot establish physical SRAM timing.

## Reproduction

Set `results` to the main checkout E13 results directory and `scripts` to this directory. Use the [module workflow](README.md) for the managed image, reservations, host checks, run ID and local archive. Choose an unused input directory and an immutable candidate revision descending from `44de0b4`. For exploratory uncommitted sources replace `--revision "$revision"` with `--worktree` and retain the staged hashes.

```sh
archive="$results/20261214-v2-timing-closure"
c5="$results/20261214-v2-c-checkpoint/ob4-c-cluster-native-1214b.reports/artifacts"
python3 -B "$scripts/tracker_screen.py" stage "$archive" "$c5" "$input" --revision "$revision"
(cd "$input" && python3 "$remote_cli" --host 5080 sync --run-id "$id" *)
python3 "$remote_cli" --host 5080 run --run-id "$id" --cpus 2 --memory-gb 6 \
    --image "$image" --output reports -- python3 -B tracker_screen.py run
python3 "$remote_cli" --host 5080 status --run-id "$id"
```

After terminal success fetch the complete archive and run the linked timing audit.

```sh
python3 "$remote_cli" --host 5080 fetch --run-id "$id" --to "$destination/$id"
python3 -B "$scripts/audit_screen.py" "$archive" "$audit_output" "$destination/$id"
```

## Qualification

Check `reports/families.json`, the three summaries and the raw reports. In `continuous`, compare the calibrated launch and capture with the full C5 report. Require the same pin sequence, transitions, fanout, capacitance, delay and slew after removing the enclosing hierarchy. The slack comparison subtracts the 3000 ps clock-period change. A different worst endpoint does not invalidate a pinned path match, but requires separate analysis.

In `c9` and `c10`, compare `tc_commit_tracker-l1d.rpt` through the actual Router fence driver, `tracker_all_l1d.rpt` without that filter and the Barrier, Router and Tracker register endpoints. Verify that a removed path has a valid structural explanation. Review the C5 and paired launch clocks, all four macro clocks and the register census. Inspect setup diagnostics, macro reads and writes, minimum paths, electrical checks, warnings and high and low table excursions. A qualified family flag establishes coverage only. Repeat with full graphs for both arms before making a frequency claim.
