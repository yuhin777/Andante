# Calibrating shared traffic without assigning aggregate misses to a client

This companion to the [V8 service](contention.md) distinguishes the physical experiment, its conditional predictor and finite-batch architectural replay. All three use byte and time units at the declared boundary. The [source](../../experiments/level2-sm120/e4-operator/cache/) and [sensitivity driver](../../experiments/level2-sm120/e5-projection/cache_sweep.py) keep measured results outside the repository.

## Interference and the measurement boundary

For each link and direction let $D_I$ and $D_A$ be solo byte counts from identical preconditioning. Let $D_{S,o}$ and $D_{C,\ell}$ denote one serialized pair in order $o$ and a pair with signed release lag $\ell$. Use one common denominator $U=D_I+D_A$ throughout a decomposition.

$$
\Delta D_{\rm history,o}=D_{S,o}-U,\qquad
\Delta D_{\rm overlap,o,\ell}=D_{C,\ell}-D_{S,o},\qquad
\frac{D_{C,\ell}}{U}-1=\frac{\Delta D_{\rm history,o}+\Delta D_{\rm overlap,o,\ell}}{U}.
$$

The two terms depend on order. A scan can displace a gather's initial lines without overlapping it. A concurrent gather can also protect lines by using them earlier. Writebacks may cross range boundaries. Scheduling, clocks, interleaving and outstanding requests can change in both contrasts. Report both orders and keep reads separate from writes. A zero reference leaves the percentage undefined. Whole-range changes cannot identify a per-client miss count. An isolated workload has static capacity ratio $\rho=W_{\rm unique}/C_{L2}$. Its reuse distance depends on visit order, concurrent active blocks and other data. The ratio alone supplies no transfer law.

The study follows the motivation for measuring processor-specific pressure in [PCCS](https://yuanchaoxu6.github.io/files/MICRO2021.pdf) and locating simultaneous service intervals in [HaX-CoNN](https://mehmet.belviranli.com/papers/ppopp24.pdf). [Nugteren et al.](https://cnugteren.github.io/downloads/Nugteren2014b.pdf) motivate testing ordering and active footprint separately. Their methods supply no cache or arbitration parameters here. NVIDIA describes the whole-range attribution and application re-execution of [Nsight Compute application range replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#application-range-replay). The ability to overlap launches still requires a timing and activity check in this experiment.

## Conditional prediction

For each client $j$ measure target solo duration $T_j$. Transfer only matched isolated source counts $L_j,D_j$ including writes. Use the separately measured target rates $B_L,B_D$. For equal normalized footprint in the synthetic probe only, scale both isolated counts by the design-size ratio. Release times are the planned offsets from unprofiled solo pilots.

$$
x_j=\min(1,L_j/(T_j B_L)),\qquad y_j=\min(1,D_j/(T_j B_D)).
$$

An offer above one is inconsistent with the chosen envelope. Record the uncapped rate and cap incidence. Capping is a conditional timing convention and loses a volume interpretation for that offer. This rule does not modify E5's physical ledger. M0 gives both services unit progress. M1 uses $d_j=\max(x_j,y_j)$, M2 uses $d_j=x_j/n_j$. On active services raise $z$ with $g_j=\min(1,z/d_j)$ until both are served or either $\sum_j x_jg_j$ or $\sum_j y_jg_j$ reaches one. A zero request is served in full. Advance by the first release or completion and subtract $g_j\Delta t$ from remaining solo work. A second progressive-filling calculation cross-checks this solution.

Use per-side median joint spans divided by their corresponding isolated medians. Estimate makespan separately as the median of last completion minus first start, including release staggering. Relative error is $100(\widehat y/y-1)$, and MAPE is the arithmetic mean of its absolute value. Report nearest-rank P95 and maximum of the same absolute errors. A high-contention stratum is defined by the observed slowdown, so it describes failures conditional on the outcome. Retain nonoverlaps, capped offers and stalls.

Only the arbitration rule is ablated on these pairs. The operator's paced scanner and Main graph share SM issue and scheduling resources. In particular a scanner queued behind a full Main grid can wait before admission. Its event span may exceed its active duration, and its eight CTAs can pack onto fewer SMs. No joint observation corrects the release, available bandwidth, activity fraction or source weight. The finite grid separately replays V7 and V8, including their different scan models.

## Event-local sensitivity for a finite batch

Keep the full [V8 resource, release, export and join rules](contention.md). In each event interval, $q$ and $k$ are the offered Q and K read rates and $w$ is the reserved ID write rate. Let $a$ be Main's offered L2 rate, $s$ the nominal external K fraction, $L_A$ the total Main L2 bytes for the isolated grid, $D_A$ the corresponding DRAM bytes, and $H=L_{A,r}-D_{A,r}$ its nonnegative read residual. $H$ provides a sensitivity budget. It is a difference of interface measurements subject to sector, compression and range effects.

For a hypothetical fraction $h\in[0,1]$ of this residual converted to external reads, let $e(t)$ be one while a Q or K read is active with Main. A separate persistent stress latches exposure at first positive overlapping progress in wall time until that Main grid retires, then clears it. No other grid inherits this state. At the current grant, enforce

$$
w+g_I(q+k)+g_A a\le B_L,\qquad
w+g_I(q+s k)+g_A a\,(D_A+e(t)hH)/L_A\le B_D .
$$

Recompute grants and service completion edges after every change. The extra traffic is

$$
D_{\rm extra}=\frac{hH}{L_A}\sum_t e(t)\,g_A(t)\,a(t)\,\Delta t,\qquad
0\le D_{\rm extra}\le B h H
$$

for $B$ repetitions of the request template. This charges only actual consumer progress on the exposed interval. The L2 ledger, isolated service, ID stores and base DRAM volume stay unchanged. It assumes a hypothetical extra miss on an already counted L2 read. It cannot estimate carry-in pollution from an earlier grid, extra scanner misses, changed L2 demand or writeback timing. Test baseline Main locality, K locality and port rates separately. Strict priority and the extra-read control are mutually exclusive. A queued offer with zero progress cannot justify eviction. M0 uses private copies of the two links with the original solo limits and writer reservation on the scanner ports. The alternate input format is a simulation control, without a new nominal model.

For a fixed measured comparator $N$ and modeled time $A$, the additive delay margin is $N-A$ and the relative margin is $N/A-1$. Both can be negative. Other thresholds are measured on a parameter grid with offsets paired first. Report adjacent samples bracketing parity, reversals and right-censored cases. The bytes tolerated at a crossing depend on event ordering and overlap. A single constant GB/s conversion cannot recover them.
