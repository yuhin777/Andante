# OpenBPU4 verification

Start with the [shared core tests](core/run.sh), [Folded arithmetic](folded/score/), [dual-image hierarchy check](folded/system/run.sh) and [kernel oracles](kernel/). See the [component suites](components.md) for Allegro and Vortex Blackwell. Run the CPU-only slice check with Icarus Verilog before fetching external sources.

```sh
python3.11 -B -m unittest discover -s openbpu4/test/folded
python3.11 -B openbpu4/test/folded/score/quad.py "$(mktemp -d)/quad"
```

## Processor checks

These tests exercise the [V2 contract](../../doc/openbpu4/README.md).
Run from the checkout root on a little-endian Linux host with Python 3.11,
Verilator, a C++17 compiler and Make. Tests that need the [Vortex FPU](../tools/README.md)
prepare it on demand. The processor tests share `build/openbpu4` by default.
Set `OB4_BUILD` to an absolute directory for an isolated run. Use separate
directories for concurrent jobs.

```sh
export JOBS=4 OB4_BUILD="$(mktemp -d)"
openbpu4/test/k32/run.sh
openbpu4/test/k32/native.sh "$OB4_BUILD/k32.txt"
openbpu4/test/direct/run.sh
openbpu4/test/tensor/run.sh
openbpu4/test/vector/run.sh --sweep
openbpu4/test/isa/run.sh all
openbpu4/test/lsu/run.sh
openbpu4/test/fp_profile/run.sh
openbpu4/test/cancel/run.sh
```

The second command requires a CUDA toolkit with `sm_120a` support and an
SM120 GPU. It checks primitive arithmetic and measures no performance.
Without a GPU the first command still checks the RTL against the independent
integer [dot oracle](dot/reference.py). The input file packs two little-endian
A rows, one B column, two C words and two reference words per line. Reuse it to
compare the same cases with hardware. The two A rows occupy opposite halves
of an m16n8k32 fragment. The checker tests all output registers, including NaN
bits. Cases include every E4M3 operand pair, feedback, signed zeros, gradual
underflow and cancellation across the K16 boundary.

To align against the full CSA operand distribution, run
`openbpu4/test/k32/align.sh` on the designated SM120 host with a fresh
`OB4_BUILD`. This runs the public vectors first, then regenerates the 88 Ki
CPU fixture. Check the printed input, map, ID, mass and Main hashes against
E6. [check_csa.py](k32/check_csa.py) reads the frozen token addresses,
scale bytes and masses. For every head pair, tile and scale group it rotates
the sampled value column and compares both K32 steps with the E6 feedback
stream. The C++ verifier and CUDA kernel consume those same transactions.
The register count includes lane replicas. No RTL build is required here.

### Shared L2 and FP4 regressions

Run the following from the checkout root. The two core suites exercise the lookup slot and cache forwarding with the Indexer disabled and enabled. The separate client test covers saved ownership, write retirement and abort. The [streaming suite](streaming/README.md) checks the active Indexer against the V10 model in the same checkout. The folded engine suite retains the C2 regression and its candidate SRAM checks.

```sh
for fold in 0 1; do
    ENABLE_FOLD=$fold openbpu4/test/core/run.sh lint
    ENABLE_FOLD=$fold openbpu4/test/core/run.sh unit
done
openbpu4/test/folded/control/run.sh all
openbpu4/test/folded/score/run.sh
openbpu4/test/streaming/run.sh all
openbpu4/test/folded/engine/run.sh all
openbpu4/test/folded/system/run.sh hierarchy
```

## Checks by layer

| Layer | Evidence and boundary |
| --- | --- |
| [Direct Fetch](direct/README.md) | Reconstruct each B stripe from a byte-addressed SMEM image. Check scales, both transposes, copies, generation changes, held requests and stale responses. |
| [Tensor](tensor/tb_v2_tensor.sv) | Drive the real issue engine, dot array and commit queue against a bank model. Exercise both A locations, all three N sizes, clear, accumulate, Direct Fetch, partial writes, credit exhaustion, queue wrap and an independent Indexer return. |
| [Vector](vector/README.md) | Check exact arithmetic, flags, ordered dependencies, partial bank grants, both slots and bounded synthetic contention. |
| [ISA](isa/README.md) | Check full instruction decode, descriptor legality, asynchronous status, hazard ordering, parked warps, error exits and simultaneous exception flag publication. |
| [Paired kernel](../../experiments/level3-rtl/e6-verilator/README.md) | Check common linked bytes, indices, physical visits, every Main feedback result, completion, masks, counters and activity at the XRT boundary. |

The tensor driver also accepts `free` or `contention` to run one pattern.
In the free case it fills the four records and holds a fifth request through
retirement of the first. Relative to the final accepted beat at e, the
contract requires K16 and K64 capture at e+5, last D grant at e+6, final ACK
and engine completion at e+9, retirement and covering commit at e+10, and
record reuse at e+11. Add one clock to each offset for K32. The contention
case permits delays and requires conservation of beats, slices and ACKs.
The vector contention sweep prices a bank reservation pattern independently
of the complete kernel replay.

## Limits of the timing checks

The integrated TMEM fabric gives D writes priority. With two positions per
beat a slice needs sixteen issue edges, longer than the three-edge write
ACK latency. The synthetic bank test checks progress under denial. It does
not establish a grant-after-ACK guarantee for overlapping clear writes
when an external test double can hold and then release two queued slices
on consecutive edges.

During a first fault, a pending peer commit can reach the local tracker
on the fault edge before its reset. The transient busy indication can be
visible until reset. Check recovery at the architectural boundary, including
no published arrival from that discarded snapshot, external drain and a
clean next launch. See the [cluster protocol](../../doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md).


## Pipeline regressions

The ISA suite includes the paired attention profile, rejected features,
the highest physical register bank, tagged consecutive issue, shared
FP cadence and held commands. The [profile differential](fp_profile/run.sh)
compares single-precision requests, responses, stalls, tags, masks, flags
and raw bits with the generic FPU, including subnormal promotion. Exercise both serializer settings in the baseline SIMT FP
suite, including saturation, writeback contention, retained status and
flag updates. Keep the [LSU oracle](lsu/run.sh) and
[shared SMEM cancellation test](cancel/run.sh) in the fast loop. The
first compares ordered lane diagnostics with early transfer predicates.
The second checks held intent through cancellation, g+1 returns and a
fresh launch with contending Direct, TMA and Folded clients.

Run `bash openbpu4/test/lsu/turn.sh attention` and repeat with
`generic`. The [progress test](lsu/tb_lsu_turn.sv) makes three warps
load five rows of one SMEM bank in a loop. It also checks four GMEM
contenders, independent service across apertures and preservation of
unissued waiters as accepted requests drain during a pause. GMEM uses a
port model. The SMEM case uses the fabric and banked RAM.

For paired runs also check the [linked image inventory](../../doc/openbpu4/workload-contract.md)
and [absolute external service](../../experiments/level3-rtl/e12-kernel-performance/absolute-service.md).
A static audit cannot replace an RTL workload replay.

Use `bash openbpu4/test/isa/run.sh compact` for the compact status encoder
and `attention` for the paired SIMT receiver. The `all` target also
checks the full-word peers. The tests cover valid and poisoned replies,
zero-extended rejection, delayed wake, x0, held status, writeback
contention and a generic status outside the paired code set.

[Compare scheduler configurations](isa/router_attention.sh) with the same router source. Check four and eight active inputs, cursor wrap, fences, blocked probes, abort and wakeups in both arms.

[tensor/run.sh](tensor/run.sh) checks cold contiguous operands and contended traffic. Check installation priority, cancellation and retry with the cache tests.
