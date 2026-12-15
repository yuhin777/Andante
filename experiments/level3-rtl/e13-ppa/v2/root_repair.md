# Reversible electrical diagnosis on an existing cluster graph

The local and receiver buffer passes group loads by Verilog signal spelling within a module. One physical driver can still feed multiple slices, replicated aliases or distinct receiving scopes. Use this optional pass after a complete paired screen to identify loaded primitive outputs. Analyze each arm separately and use the same selection rule on both.

## Discover and review

Use a verified Native or Andante artifact directory containing `cross.v.gz` and `reports`. Keep the original intact. Set `archive` to the main E13 timing closure archive `20261214-v2-timing-closure` and `scripts` to this worktree directory. Choose a new directory for each review.

```sh
python3 -B "$scripts/root_repair.py" discover "$archive" "$artifacts" "$review" --check-ddr
```

The default view directory is `$archive/t3-andante-map-a/work`. An alternate `--views` must contain the identical five decompressed Liberty files. The script verifies the T4 helpers, ranges, tool identity, compressed and uncompressed graph hashes, completed timing run, archived screen and macro interface. It accepts the original C5 5 ns and C9 onward 2 ns cluster scripts by digest. It does not translate a 5 ns run into a 2 ns run.

Inspect `plan.json` before editing `allow.json`. Each record identifies the original primitive by specialized module path, instance, type, output pin and exact net spelling. The root module has an empty path. The load list preserves actual receiver types and pin names. The two loads in `load_ff` sum maximum rise and fall capacitance independently. The corresponding sums in `min_load_ff` use the lower ends of the per-pin Liberty ranges. A matching full-graph load is a useful check on replicated aliases. Review any difference from a sampled arc in the original timing report.

- Discovery starts with library violation pins and high excursions on visible delay-table arcs. It joins only module bindings, slices, concatenations and wire aliases. It keeps escaped identifiers distinct. The graph must have one specialized definition per instance. Unsupported syntax or unresolved target pins stop discovery.
- Exclude clock pins, literal ties, external ports, memories, ambiguous drivers and sequential outputs. Inspect low-load victims of excessive upstream transition separately. Many violating pins can reflect the same driver. Some remaining high-load gates may also recover after an upstream repair. Remove any unsupported IDs from the list.
- Each selected combinational output drives one noninverting BUFx6f. The original output name stays on the buffer output. The full 0.902790 to 1.202870 fF input range must lie within the original driver table on both transitions. All four output loads must fall within the 2.88 to 184.32 fF characterization. For each output, bound transitions across all input rows and the load knots bracketing minimum and maximum load. Reject a bound outside 5 to 320 ps. These bounds assume a characterized input slew and do not replace checking actual timing reports. A legal maximum capacitance alone does not guarantee a legal transition.
- A large physical fanout remains a placement concern. This pass makes no guarantee about wire delay or a uniform fanout stress test. For heavier loads, split receiving pins by scope and capacitance, balance branch load and count, and recheck the resulting first-stage load. Preserve all receivers and account for every inserted cell. Such trees are outside this diagnostic.

The separate DDR hold check is optional. The parser checks every occurrence of the size input in the affected top and core scopes against direct bindings and mapped D inputs. Unexpected aliases, additional primitive or macro receivers and unknown expressions stop discovery. It requires the original top-level 64-bit size input, one direct connection to each core, exactly two DFFHQNx1 D pins per bit and no additional aliases. To enable this experiment set `hold_ddr` to true in the reviewed list. Leave it false for root isolation alone. Use an empty `ids` list for hold alone. Each bit drives an INVxp67 followed by an INVx1 and both cores receive the same restored polarity. Check `ddr_arcs` for minimum and maximum rise and fall loads and bracketing output-slew bounds. The provisional bounds cover the two data arcs only. An ideal zero-slew clock can still fall below a sequential constraint table's first clock-transition knot. Recheck hold, setup and both transitions. No clocks, input delays or external service parameters change.

## Replay

Retain only the sorted unique IDs accepted for this graph. Preserve the plan hash in the list. Stage the reviewed list with an explicit digest and a new input directory.

```sh
approved=$(shasum -a 256 "$review/allow.json" | cut -c1-64)
python3 -B "$scripts/root_repair.py" stage "$archive" "$artifacts" "$review" "$input" \
    --allow-sha256 "$approved"
```

By default staging includes the verified repaired graph. To test the transformation locally without duplicating a large input, stage a separate directory with `--external-graph` and use the following command. It performs no synthesis or timing.

```sh
(cd "$trial" && python3 -B root_repair.py patch --graph "$artifacts/cross.v.gz")
```

For timing, follow the [cluster workflow](README.md) for host admission, image and reservation. Use a fresh stage and run ID. Include the extra cells in the memory admission limit. Use an external graph only when the job already has read-only access to its verified input. Otherwise use normal staging.

```sh
(cd "$input" && python3 "$remote_cli" --host 5080 sync --run-id "$id" *)
python3 "$remote_cli" --host 5080 run --run-id "$id" --cpus 4 --memory-gb "$memory" \
    --image "$image" --output reports -- python3 -B root_repair.py run --max-cells "$limit"
```

The staged patch rechecks every selected instance, pin and cell. Collapsing the saved modifications must recover the original graph byte for byte. The `repair.json` receipt records parent census, unchanged macro area, new logic area, added cells, graph identities and approved digest. Archive the stage and original graph with the receipt to reproduce the modified graph. STA runs the original screen verbatim with the same tool, views, macro bindings and I/O. Verify the managed output hashes before comparing recorded paths.

Compare unfiltered maximum and minimum slack, input and output checks, memory endpoints, electrical violations, pin counts, distinct drivers, and high and low excursions on the reported arcs. Inspect newly critical paths and residual setup or hold failures. A clean short list covers only the measured graph and sampled paths. Real routing, physical buffer placement and clock insertion remain outside this model.
