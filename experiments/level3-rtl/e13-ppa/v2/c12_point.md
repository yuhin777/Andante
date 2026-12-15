# Recheck a frozen C12 timing point

Use this diagnostic only with a retained matched C12 evidence pair and an electrically repaired graph release. The release supplies two arm records including rollback, plan, driver selection, audit, patch receipt and exact expanded graph hashes. The parent inventory must identify the original timing graph, the 3333 ps replay and the fixed 5000 ps AXI opportunity interval. Keep those inputs and all generated files in the local E13 results tree. The timing point preserves the original mapping. It does not qualify any other netlist or service profile.

## Steps

1. From a fresh results directory run `python3.11 -B "$v2/c12_point.py" stage "$prior" "$pair" "$arm" "$stage"`. Set `prior` to the archived repair directory and `pair` to the evidence inventory. Use `native` or `andante`.
2. Check reservations. Send the contents of the new stage to the managed 5080 job in the same pinned image. Run `python3 -B c12_point.py run` with the stage as the working directory and retain `reports`, supervisor state, metrics and logs. Each stage reconstructs a charged graph, checks the patch receipt and technology, and writes the actual STA script. Run the arms sequentially when memory is limited.
3. After successful completion and verified transfer, run the following from the local results directory. Set `reports` to the fetched reports directory. Pass the retained original files as inputs. A zero process status from the STA executable alone cannot establish acceptance.

```sh
python3.11 -B "$v2/c12_point_audit.py" "$prior" "$pair" "$stage" "$reports" "$arm" "$arm.json"
python3.11 -B "$v2/c12_point_test.py" "$prior" "$pair" "$stage" "$reports" "$arm"
```

This is a strict acceptance checker for this one graph family and OpenSTA report format. It checks the effective Tcl, waveform, warnings, setup and hold summaries, max/min paths by bank role, explicit zero-margin endpoint set, electrical and pulse reports, and both polarities of every DDR size receiver. Keep failures for diagnosis. A different endpoint set or an unexpected warning requires review. Inspect interpolation domains independently against the executed libraries.

## Scope

The scenario uses an ideal single clock with a fixed transition, boundary loads and min/max input and output delays. It covers the cluster boundary. The controller and physical interface still need a real source and sink contract. The scalar SRAM view lacks independent early, late, cycle and pulse characterization. Zero reported violations do not certify missing arcs. Complete a separate physical study with placed macros, routed interconnect, clock trees and corners before claiming an achieved frequency. A change to the charged graph invalidates the area, timing and activity bindings together.
