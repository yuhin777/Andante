# Absolute AXI service for V2 replay

[Driver](../../../openbpu4/sim/sim.cpp) · [Service model](../../../openbpu4/sim/absolute_service.h) · [Common experiment rules](../../../doc/openbpu4/folded/experiments.md#common-build) · [Standalone test](../../../openbpu4/test/kernel/check_absolute_service.cpp)

The V2 driver accepts `OB4_CORE_PS` at run time. The accepted values are `5000` (default), `3333`, `2500` and `2000`. Other strings, including an empty value, fail. Both arms in [run.sh](run.sh) inherit the same period. No rebuild is needed to change the clock on an existing executable that contains this driver. Keep each output directory distinct.

```sh
OB4_CORE_PS=2000 CSA_SCHEDULE=combined bash experiments/level3-rtl/e12-kernel-performance/run.sh "$NEW_DIRECTORY" csa24
```

The near-300 MHz scenario uses a literal 3333 ps core interval (about 300.03 MHz). The service phase follows that integer interval across all launches. Do not round the ratio to three core cycles per two external slots.

The reference clock preserves the original log records. A faster run writes a `SERVICE` record with the core period, external slot period and deadline in core ticks, and every paired run records both periods and the attention register widths on the final `HISTORY` line of `evidence/environment`. The run manifest hashes the service header through its existing `*.h` pattern. The deadline and simulation watchdog remain cycle budgets. A timeout invalidates the launch at the selected period. Use the same budget for both arms and check completion and drain.

## Clock and opportunities

The four reset edges precede measurement. Tick zero is the first configuration edge, as in the reference harness. One continuous tick counter covers AXI-Lite configuration, every IRAM preload, all launches, drain and final status reads in an arm. Launch-local counter resets have no effect on the external phase. AXI-Lite stays synchronous with the core.

For core period `P` in ps, tick `t` samples at `u = t × P`. Each 5,000 ps service epoch `s` gets exactly one opportunity at tick `ceil(s × 5000 / P)`. The equivalent driver test is `u % 5000 < P` with `s = floor(u / 5000)`. A missed opportunity expires. No opportunity is shifted by a stall. At 2,000 ps the edges occur at 0, 6, 10, 16, 20, 26 ns and so on. Keeping the phase anchored prevents a faster core from multiplying the 64-byte service rate.

| Channel | Permitted event on an opportunity |
| --- | --- |
| AR | One read address when `s % 5 != 0` |
| AW | One write address when `s % 7 != 1` |
| W | One 64-byte payload with a nonzero byte mask when `s % 3 != 2` |
| R | Present the first queued eligible read if the response pins are free |
| B | Present the first queued eligible write response if its pins are free |

- AR snapshots one aligned 64-byte line. Code must arrive at consecutive preload addresses. Data reads and writes must fit the allocated DDR aperture. A same-edge read sees the old bytes.
- AW and W have independent FIFO order. Pair their heads as soon as both are present. Apply the byte mask once on the pairing edge. The shared RTL ID limits and arbitration are unchanged.
- Earliest R eligibility is the actual AR handshake time plus `(3 + (7 × RID mod 11)) × 5000` ps. Earliest B eligibility is the later handshake of the matched AW/W pair plus `(5 + (11 × BID mod 23)) × 5000` ps. Evaluate both in integer ps. A younger eligible ID can pass an older ineligible ID. Among eligible entries the first queued wins.
- Presented R/B valid, payload, ID and response stay stable until the first handshake, including between opportunities. A blocked beat occupies the pins at the next opportunity. Even when it transfers there, a replacement waits for the following opportunity. Consumed valid is cleared only after the rising edge. Drain includes partially paired writes, queued replies and held responses.
- Malformed burst controls, invalid addresses, wrong preload order, short images, incomplete drain and launch errors retain their checks. Ordinary memory service returns successful responses. This clock option adds no synthetic error injection.

The sampling rule is conservative at a fractional clock ratio. An AR with RID 0 accepted at 6 ns is due at 21 ns. At the 2 ns core period the 20 ns opportunity is too early, and the next is 26 ns. The model therefore can add 5 ns of quantization to a response even with free pins. This is a discrete external interface model. It does not simulate physical clock-domain crossing or DDR controller internals.

## Reading a result

`TOTAL`, `JOIN`, wait times, activity lengths and PC events are still in core ticks. Convert elapsed time using `total_ticks × P` ps. Restrict existing ticks-only reports to pairs with the same core period. For different clocks compute each arm's time from its own replay with identical external service, data, work and endpoints. Record the period, service policy and quantization when reporting results. A configured period establishes neither timing closure nor energy.

## CPU check

From the checkout root, use a C++17 compiler. This test exercises the same pin-handling code as the Verilated driver.

```sh
tmp=$(mktemp -d)
c++ -std=c++17 -O2 -Wall -Wextra -Werror openbpu4/test/kernel/check_absolute_service.cpp -o "$tmp/check"
"$tmp/check"
```

The test generates opportunity ticks from the epoch index, checks saturation budgets across a complete phase pattern, and uses an independent queued-response oracle with bounded outstanding IDs. It covers code and data reads, byte strobes, concurrent accesses, either write half arriving first, stalled responses, fractional timing and invalid transfers. Require a paired end-to-end replay before using this model for performance claims.
