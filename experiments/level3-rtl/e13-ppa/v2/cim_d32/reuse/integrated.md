# Match the three-way D32 cuts in the single-key scorer

Use [the original scorer protocol](README.md) and its full 586-clock fragment. The baseline is the archived m1_local case with the masked factored term register. The controlled variable is the internal arithmetic implementation. The top has one local K bank and the original union mask, response, scale, ADD operand and writeback controls. Four instances of the same fused arithmetic replace the four D32 blocks. The staged source removes the duplicate 128-bit parent K register in each block. The scorer already owns K and holds it through final product capture. All three cases accept the same read and return results at +3 edges.

| Joint case | Top mode | Fused D32 mode | First registered arithmetic result |
|---|---:|---:|---|
| m1_quad | 0 | 26 | Eight signed four-product sums and activity |
| m1_direct | 1 | 27 | Two signed 16-product sums and activity |

The existing m1 vectors are reused byte for byte, followed by a separate directed four-key episode. The latter covers all raw code pairs, both zero signs, cancellation with active high and both extrema of a signed 16-lane sum. It is excluded from power. All mapped transitions in the original measurement window use the same generator as the baseline, without concatenating independent requests or cores.

## Reproduction

Use the original C12, D32, and reuse evidence under the main E13 results root. Run the following local commands from this directory. Use absolute paths for E13, R and S. R is a fresh local archive. S is the prior reuse archive.

~~~sh
M="$R/ob4-cim-joint-1215a"
A="$R/ob4-cim-joint-power-1215a"
python3 -B integrated.py stage "$E13" "$M"
python3 -B integrated_test.py "$S" "$M" "$R/verify"
~~~

Run `python3 -B stage.py run` in M on a reserved RTX 5080 ORFS job. Retain the verified reports as M with suffix `.reports`. Prepare the next bundle locally.

~~~sh
python3 -B integrated.py power "$E13" "$M" "$A"
~~~

Run `python3 -B power.py run` in A under the same reservation policy. Retain the verified reports as A with suffix `.reports`. Validate locally.

~~~sh
python3 -B integrated_audit.py "$E13" "$S" "$M" "$A" "$R/check"
~~~

The audit derives a local copy of the hash-checked reuse checker with only names and register populations specialized to these cuts. Its internal term, quad and partial labels refer to the first, second and third arithmetic register boundaries. It checks the stimulus histories, active and partial outputs, per-cell power, ownership, case area and timing against the source evidence. The comparison file reports pJ per useful D32. The detailed audit retains pJ per scorer cycle, primary load sums in fF, and per-owner costs.

`gate` includes driven output proxies and ideal clock source charge. `no_q_proxy` removes the read and enable proxy switching. `external_q` is the effective receiver pin charge, excluded from both gate values. `other_external` is also separate. Include each actual driver and receiver once at the chosen boundary. Keep the original 512-cycle standalone arithmetic results separate from this scorer window. No result here qualifies a physical Q array, control schedule or whole-chip implementation.
