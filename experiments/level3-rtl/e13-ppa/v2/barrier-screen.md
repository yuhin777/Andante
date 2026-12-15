# Router to Barrier response capture

Use the C5 and C8 isolated pair to test whether encoding status before replication relieves the path into the SIMT retained response. This is a timing and electrical experiment. It cannot establish functional equivalence or whole-cluster closure.

## Boundary

The script reads the C5 Router from commit `875cd22` and the candidate Router from the requested revision. Both use the same package, production Barrier, capture wrapper and sealed T4 timing tools. A package or Barrier change stops staging. The candidate needs the `COMPACT_STATUS` parameter. For a worktree overlay the source hashes define identity. All inputs are staged before launch. The remote invocation has no repository or absolute checkout dependency.

- Preserve the actual request arbitration, response hold logic and slot feedback. One 148-bit command broadcasts to eight request ports. Independent valid inputs can stress paths beyond the one-hot producer contract. Keep real valid, payload, return, drain, wake, parity and ownership links between Router and Barrier. Router and Barrier share the core reset gated by abort. Commit, TMA returns and omitted engine interfaces remain independent timing boundaries.
- The capture block presents constant ready as in the integrated SIMT. An active core reset inhibits capture without clearing its payload. Each asserted response valid writes that warp's retained fields. The capture excludes the redundant warp identifier. C5 retains the five-bit destination, asynchronous-window and park flags, and 32-bit status. The candidate retains the same metadata and status bits 1 and 0. Verify the legal code set separately. The status reconstruction and RF fanout downstream of capture are outside this cut.
- Preserve the 42-bit Router response interface in both maps. The response and Barrier buses are internal wires with actual mapped receiver loads. Never apply an output load to those internal aliases. Each retained Q and every other external output gets the archived 3.898 fF load. The Q load anchors the register and approximates a receiving stage. It cannot describe real X arbitration. Output area and bus width differ only as implied by the two retention policies.
- Run independent fast maps in a single managed job with sequential cases. Apply the original local and crossing buffer transforms, charge every buffer and retain the repaired graphs. Time at 2000 ps with the unchanged ideal clock, nets, I/O boundary and uncertainty from the module flow. Only use the early control for ranking this pair. Keep the fresh integrated C5 receiver report as an external calibration point.

## Reproduction

Set `archive` to the main E13 results directory `20261214-v2-timing-closure`. Set `scripts` to this directory in the C worktree. Choose an empty input destination and a new managed ID. Follow the host and admission checks in the [module workflow](README.md).

```sh
python3 -B "$scripts/barrier_screen.py" stage "$archive" "$input" native --revision 9db8d01
(cd "$input" && python3 "$remote_cli" --host 5080 sync --run-id "$id" *)
python3 "$remote_cli" --host 5080 run --run-id "$id" --cpus 3 --memory-gb 5 \
    --image "$image" --output reports -- python3 -B barrier_screen.py run
python3 "$remote_cli" --host 5080 status --run-id "$id"
```

After terminal success fetch the complete archive. Run the shared technology, graph, area and timing audit and verify both family flags.

```sh
python3 "$remote_cli" --host 5080 fetch --run-id "$id" --to "$destination/$id"
python3 -B "$scripts/audit_screen.py" "$archive" "$audit_output" "$destination/$id"
python3 -c 'import json,sys
if json.load(open(sys.argv[1])) != {"c5":True,"c8":True}: raise SystemExit("Review path families")' \
    "$destination/$id/artifacts/reports/families.json"
```

## Report checks

Inspect the unfiltered max and min, all register paths, worst capture and Router-to-capture reports. The `high`, `low` and `park` queries bind actual mapped output cells inside the Barrier. They traverse the high status alias, status bit zero and the park signal respectively, starting from Router registers and ending at the retained data pins. Compare the high driver and the next receiver for fanout, load, transition, delay and library applicability. An electrical maximum in `violations.rpt` can use a different edge from the setup path. Keep per-pin counts separate from distinct nets. Compare each path family and the worst new endpoint, then inspect voltage, corner and cell accounting before ranking.

A successful job alone does not qualify these diagnostics. Require all family flags, 312 or 72 retained data pins respectively, empty constraint diagnostics, and the expected driver and endpoint in each report. Reject a missing, merged or renamed witness until the exact graph is reviewed. A high-fanout violation can involve multiple individually small port groups that share one physical driver. The common buffer method counts graph-local branch degrees and may leave these alias loads unresolved. Report this separately from any independent isolation-tree control.
