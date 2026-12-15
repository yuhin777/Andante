# SMEM return to FP4 operand timing

This Native diagnostic tests whether consuming completed operand slots breaks the combinational path from synchronous SMEM reads into the first FP4 stage. A successful screen still requires cycle-accurate testing of operand ownership, same-edge reuse, completion and backpressure. Check both arms at cluster level before claiming a clock or a net execution-time benefit.

## Fixed receiver graph

Start with the first hart of the sealed C5 Native repaired graph. Retain the complete SMEM fabric, Tensor parent and all Tensor children, including Vector, Window, TMEM and the two-lane dot array. Reproduce the full-graph path with the original Engine. For the paired comparison replace exactly the production MMA Engine, its direct-fetch unit and its D FIFO. The C10 control uses `836a9a4`. Only the Engine source may change in the candidate. Stage checks the original sources against the C5 release manifest. Both fresh maps use production `DOT_P=2`, `ENABLE_DIRECT=1`, the same ABC fast recipe and the charged local and receiving-side buffer passes.

The fixed graph intentionally retains the C5 Window as a side receiver in both cases. Other harts, SIMT, Router, TMA and the rest of the cluster are outside the cut. Preserve the common clock, synchronous reset and local abort gate. Omitted receivers change reset loads. Independent control and external data ports have the archived 20 ps input transition, 100/0 ps maximum/minimum I/O delays and 3.898 fF external output load. The unused Native Indexer read port aliases SMEM data and must remain an unloaded internal wire. Keep the actual SMEM response and all three beat handshakes internal.

Use all 32 SMEM and 16 TMEM banks with the same scalar timing arcs, input capacitance, setup and hold as the full graph. Bank `b`, bit `i` supplies payload bit `32*b+i`, which reaches Engine response bit `32*b+i+5` above five tag bits. The macro read arc comes from the sealed C5 timing model. Do not add a second latency or a synthetic swept input delay. STA uses the archived ASAP7 RVT TT views, a 2000 ps ideal clock, ideal wires and 50 ps setup uncertainty. No path exceptions. Macro timing and ideal interconnect remain model assumptions.

## Run and audit

Set `results` to the main checkout E13 results directory and `scripts` to the worktree directory containing this file. Use the [managed workflow](README.md) for image identity, host checks, reservations, unique run IDs and archive destinations. Choose a new input directory. The script also accepts `--worktree` for exploratory overlays identified by source hashes.

```sh
archive="$results/20261214-v2-timing-closure"
c5="$results/20261214-v2-c-checkpoint/ob4-c-cluster-native-1214b.reports/artifacts"
python3 -B "$scripts/smem_screen.py" stage "$archive" "$c5" "$input" --revision ea56c59
(cd "$input" && python3 "$remote_cli" --host 5080 sync --run-id "$id" *)
python3 "$remote_cli" --host 5080 run --run-id "$id" --cpus 2 --memory-gb 8 \
    --image "$image" --output reports -- python3 -B smem_screen.py run
python3 "$remote_cli" --host 5080 status --run-id "$id"
```

After terminal success fetch the complete archive and use the linked timing audit.

```sh
python3 "$remote_cli" --host 5080 fetch --run-id "$id" --to "$destination/$id"
python3 -B "$scripts/audit_screen.py" "$archive" "$audit_output" "$destination/$id"
```

## Evidence

- Require all three entries in `reports/families.json`. In `continuous`, inspect `calibration.rpt` against the original bank 24, bit 5 to lane 0 FP4 capture. The comparison checks each reported pin, transition, delay, load, slew and fanout after removing the outer hierarchy. Expected slack shifts by the clock-period difference. A matched replay calibrates that specific path only.
- In `c10` and `c11`, compare the fresh graph areas and register counts for the three Engine modules, including their added buffers. Fixed receiver area is excluded. Review `slots.json`. For each payload bit a traversal of mapped Engine gates must find six distinct immediate data sinks for four A locations and two B locations. The complete set must contain 6144 unique flops. The structural traversal stops at register inputs and module boundaries. Confirm the physical paths independently with STA.
- Compare `smem_fp4`, `bit_fp4` and `smem_dots`. The original direct paths should disappear in the registered candidate. At the same time require paths through `smem_slots`, `bit_slots`, `slots_fp4` and `slots_dots` on the two sides of the retained edge. Compare `engine_fp4`, `engine_dots`, `all_fp4` and the unfiltered extrema to identify other controlling inputs. Never add two delays separated by a register into one setup requirement.
- Inspect memory pin coverage, setup diagnostics, minimum paths, electrical checks, stress reports, warning classes and visible NLDM excursions. An absent path alone cannot demonstrate correct dataflow. No isolated timing number here establishes routed frequency, physical memory performance or the cycle cost of the change.
