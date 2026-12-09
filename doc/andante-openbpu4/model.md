# Reproducing the cycle estimates

Run the [Python 3 model](../../experiments/level3-rtl/e12-kernel-performance/openbpu4_cycles.py) from the repository root. It uses only the standard library and writes analytical predictions to standard output. No timing measurements are inputs.

```sh
python3 experiments/level3-rtl/e12-kernel-performance/openbpu4_cycles.py
```

The model checks the [FP schedule](analysis.md#scalar-service) against a separate issue-by-issue recurrence. It tracks each chain's next readable edge and each of eight tags' first free edge. It also checks direct append and the first cutoff batch in Top-512, equal consumer savings in both serialized arms and the absence of overlap for one job. These are formula checks. The [verification plan](verification.md) describes the RTL and kernel evidence needed to replace the assumptions.

## Reading the output

- `M` and `C` denote MSA and CSA. The next fields are core count (also native dot width), prefill `P` or decode `D`, and final context in Ki tokens. Times are integer core clocks.
- `B`, `S` and `X` give matched native, serialized IDX and overlapped IDX time. `F` replaces native indexing with its padded issue or independent cold-read floor, whichever is larger. It omits all native reduction and selection overhead. `fixed` keeps both clients at mixed service throughout a pair.
- `fill`, `mixed`, `a`, `t` and `ax` give isolated first scan, sum of mixed pairs, isolated last attention, jobs per core and mixed-rate attention. The model evaluates each core's causal sequence, charges the nominal contender count through the last job and returns a maximum for each column. CSA diagnostic maxima may come from different cores.
- `B/X`, `F/X` and `S/X` isolate the three [comparisons](analysis.md#6-fill-steady-state-and-drain). `0cdb125 B, X` uses the old one-outstanding RTL's single-warp issue gaps. `historical B, X` uses the former 18/38/12/8 per-instruction estimates. Both sensitivities keep the **same revised software**, including vectorized native selection.
- `width`, `variant`, `rows` and `long` correspond to the [sensitivity study](analysis.md#sensitivity). A narrower logical Indexer repacks lane indices and reduction routing and issues more chunks. Native dots and attention retain the physical width. Merely masking physical lanes would drop work. A single slot serializes Key refill and use. `slow=2` doubles request spacing.

## Scope and changes

`wave` prices one full-width homogeneous batch from first issue to the next usable execute slot. `predict` selects `fpga_wave` at `P=2`. The FPGA divider uses eight clocks per independent vector and writes at 42. A serial dependent issues at 44 on the two-clock grid. Every other class retains the full-width schedule. The model checks both against issue-by-issue recurrences. Historical and single-entry sensitivities retain their original physical widths. `software` groups independent chains and charges explicit drains between batches. `native` and `attention` use the same prices in every arm. `scan` retains the dedicated IDX rates. `predict` combines the stages using the [mixed-service rule](analysis.md#6-fill-steady-state-and-drain). Change issue cadence, completion gaps, buffering or workload grouping only with corresponding changes to the schedule and its checks. A smaller tag table may require splitting batches.

The study covers prepared E12-sized inputs and the 512 Ki sensitivity with full winner lists. Native CSA pads its last 128-Key panel for compute and selects only live ranks. The empty-scan branch describes publication only. Tiny jobs, the reduced E14 diagnostic, partial attention panels, extra CTA transitions and cache hits require separate event accounting.
