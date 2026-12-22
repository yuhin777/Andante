# Shared ports in the prepared grid replay

V8 is an opt-in revision of the [V7 service](grid-service.md). The architecture,
event dependencies, tile costs, resident layouts, measured whole-grid service,
two capacity constraints, ID reservation, joins and control charges are unchanged.
No new continuous coefficient is fitted. V7 and earlier records retain their
original interpretation.

## Traffic and timing

* Split each archived scan body into the local launch in wall cycles, a Q preload
  at the existing credit-limited solo duration and the remaining K walk. No
  duration is added to the body. Q is private and fully external. Charge
  `rows × (heads / 16) × 1152` bytes per tile. Each 16-key group, including scales
  and padding, reads 34 sectors at 32 bytes. The K fraction applies only to K.
  Every Q and K read consumes L2. Simultaneous Q launches must respect DRAM
  capacity before K becomes eligible.
* A tile owns its site until the final store acknowledgement. Export one
  32-bit ID every two cycles on average, reserve two bytes per writer on
  both links and charge exactly one request join at the last writer. The
  reader cannot start before the join. The last reader sets completion.
* One Main service includes mapping, IDs, repeated head passes, gather,
  scratch, copies and output. Keep the two physical byte estimates independent
  of the logical footprint. Avoid adding an ID read, wave tail or another
  isolated memory delay on top of the measured interval. Writebacks can cross
  a profiling boundary. Maintain a separate ledger for each link and client.
* The initial service is calibrated on the reference board. On a bandwidth
  perturbation, carry the same bytes through the new ports. A newly binding
  solo floor increases the duration once. Faster links remove contention or
  an excess floor but do not shorten measured compute. The fixed measured
  Native numerator is a reference, not a forecast of Native on another GPU.

## Source-count-weighted max-min

Let the remaining capacities after ID stores be L and D. Let the full offers
of client j be xⱼ L2 bytes and yⱼ DRAM bytes per wall cycle, and nⱼ its number
of active sources. Each progress fraction gⱼ is bounded by one. The constraints
are Σgⱼxⱼ ≤ L and Σgⱼyⱼ ≤ D.

V7 progressively fills equal normalized dominant shares, with weight
dⱼ = max(xⱼ/L, yⱼ/D). V8's alternative fills equal aggregate L2 bandwidth per
source, dⱼ = xⱼ/(L nⱼ). In either case gⱼ = min(1, z/dⱼ). Increase z until a link
binds or both clients are full. When one is full, give the residual capacity
to its peer. Zero demand progresses at unit rate. Two clients admit a direct
solution. Strict priorities override this rule. Each link is checked after every
grant. The event loop advances two service clocks independently until the next
launch, preload, body completion, writer transition, visibility, join or Main
completion. Fully blocked work resumes on released capacity.

The scanner count is the number of sites in Q or K service. Launch and writer
slots are excluded. All scanners share one progress fraction, so Q and K may
receive different bytes per site. Main uses the board SM count over the entire
grid, including its tail. This is a source-count hypothesis between two aggregate
clients. Dedicated DMA ports need not arbitrate like resident CUDA blocks.

With wall time Δ, granted fraction g and solo fraction s, the excess solo wait
is Δg(1/s − 1) and the additional joint wait is Δ(1 − g/s). These quantities
explain each client's progress. They overlap and cannot be added to batch time.
The scan slowdown compares first admission through last ID visibility to a
replay with the same refill policy and zero Main offer. Main slowdown compares
sum of active grid intervals with the sum of isolated durations, including any
counterfactual floor. A body's residency overlap includes launch.

## Evidence and limits

The [disjoint-SM experiment](../../experiments/level2-sm120/e4-operator/contention/README.md)
uses controlled synthetic pressure and planned staggered starts. This follows
the pressure-characterization motivation of [PCCS, MICRO 2021](https://doi.org/10.1145/3466752.3480101)
and the interval-based treatment of concurrent execution in
[HaX-CoNN, PPoPP 2024](https://doi.org/10.1145/3627535.3638502).
Neither paper supplies this GPU's coefficients or arbitration policy.

The model averages K demand across selector stops and Main demand across the
grid. It abstracts partition imbalance, eviction during overlap, outstanding
miss limits under load, boost and power. A port below saturation can still
suffer latency or locality loss. The model does not establish continuous issue
at increased physical latency. The separate Q event fixes an average-rate
problem at startup. It does not resolve individual 17-sector bursts.

Stage and run from the evaluation checkout with Python 3.11+ and a C++17
compiler. Use fresh output paths and an archived main checkout.

```sh
e5=experiments/level2-sm120/e5-projection
python3 -B "$e5/contention_sweep.py" stage "$MAIN/experiments/level2-sm120/e07-design-space/results" "$input"
python3 -B "$e5/contention_sweep.py" run "$input" "$out" --jobs 4 --per-source
```

Omit `--per-source` to select equal-client fairness for the sensitivity panel.
Both rules and V7 are explicit scenarios in either case. For every profile,
length and integer batch, compute ratios within an offset before taking the
median. The retrospective four-policy comparator exists only for matched
anchors. Results under a cold traffic stress represent fixed byte hypotheses.
They are not measurements of cache hit rates.
