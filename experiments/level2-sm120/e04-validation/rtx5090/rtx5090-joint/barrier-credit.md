# Reproduce an early mbarrier transaction completion

The production kernel initializes two shared barriers, each with one pending arrival. Two producer warps copy one 448-byte record per lane into a tile. One thread announces the entire tile with `mbarrier.arrive.expect_tx`. A copy from the other warp can complete before that announcement. PTX defines a signed transaction count. Phase completion requires both the pending arrival count and the transaction count to reach zero. Clamping a completion at zero discards the credit and can strand the consumer after every byte has returned. [PTX ISA 9.2, contents of the mbarrier object](https://docs.nvidia.com/cuda/archive/13.2.2/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-contents)

## Check both event orders

Build the [one-thread probe](barrier-tx-balance.cu) once with the native toolkit. Start each invocation in a fresh process. Use the native runtime on the RTX 5090, then the release immediately before the [transaction-count patch](../../../../../tools/flashgpu-sim/rtx5090/patches/artifact-mbarrier-tx-balance.patch), then the patched release. Use the full preset from the [release build instructions](release-forward.md) in each simulator directory. Record the binary hash, loaded library and process exit for each invocation.

```bash
nvcc -std=c++17 -O2 --cudart shared \
    -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]' \
    "$J/barrier-tx-balance.cu" -o "$OUT/balance"
sha256sum "$OUT/balance"
ldd "$OUT/balance"
for order in ordered early; do
    timeout -k 3 597 "$OUT/balance" "$order" > "$order.log" 2>&1
    echo "$?" > "$order.exit"
done
```

The test initializes one arrival and executes two phases. Each phase expects 32 bytes and completes 16 bytes twice. The ordered control announces the expectation before both completions. The early case completes 16 bytes before the announcement. Both should retire and write `phase0=c0de0000 phase1=c0de0001`. Under the clamping implementation, the early case waits on 16 bytes after the second completion.

## Inspect a production consumer

Source the selected simulator environment and use the frozen launcher, seed-713 capture and three-file sparse preset from the release replay. Build the [diagnostic interposer](trace-barrier-credit.cc) against that simulator. The command below follows the first tile of the lower head group of query row 80. Repeat it in a fresh directory with each runtime. The interposer calls the runtime method for every event. It requests a debugger snapshot either when a waiter encounters a byte deficit after all expected completions or when the consumer observes the completed phase. Use the standard retirement observer alone for timing.

```bash
g++ -std=c++17 -g -fPIC -shared -I"$SIM" "$J/trace-barrier-credit.cc" \
    -o "$OUT/credit.so" -ldl
export TRACE_CTA=160 TRACE_ADDR=0x17a80 TRACE_PHASE=0 TRACE_TRAP=1
export OMP_NUM_THREADS=4 OMP_PLACES=threads OMP_PROC_BIND=true
timeout -k 3 597 gdb -q -batch -ex "set environment LD_PRELOAD $OUT/credit.so" \
    -x "$J/barrier-credit.gdb" --args "$APP" "$CAP" 85 > snapshot.log 2>&1
```

The shared address is `smem_raw + 96896` in this binary. `CREDIT` records include the logical CTA, hardware CTA slot, CTA-relative warp, phase, pending arrivals, transaction count before and after the event, expected bytes and completed bytes. The `amount` field gives bytes for `expect` and `complete`, and requested parity for `wait` and `wait-ready`. The debugger records the SM, live and active lanes, next instruction, exit state, named barrier ID, scoreboard reservations, pending load register writes, outstanding stores and atomics, and memory-fence status for each warp. The trap occurs inside the manager call, before its caller updates the core wait mask for that instruction. [Debugger snapshot](barrier-credit.gdb)

## Separate query data from contention

The original launcher takes an explicit query count and allocates all per-query buffers at their full 1,024-row capacities. The device kernel uses logical `ctaid.x >> 1` for the row and `ctaid.x & 1` for the 32-head group. To isolate rows without relocating their inputs or changing the device image, launch through the end of the desired range and set the initial CTA cursor in the debugger. For row 57, use `"$APP" "$CAP" 58` with the GDB commands below. Use initial cursor 0 and count 1 for row 0. To exercise eight neighboring rows together, use initial cursor 104 and count 60.

```gdb
set breakpoint pending on
break shader_core_ctx::issue_block2core(kernel_info_t&)
commands
silent
if kernel.m_next_cta.x == 0
  set var kernel.m_next_cta.x = 114
end
printf "logical=%u physical=%u\n", kernel.m_next_cta.x, this->m_sid
continue
end
run
```

The launcher downloads the whole requested prefix before checking it. Skipped rows retain the output sentinel and the whole-prefix check reports an error. Check kernel retirement, issued IDs, and the selected rows in both downloaded arrays. Compare with the same slices from the registered native q85 reference. BF16 output and query input use 65,536 bytes per row, LSE uses 256 bytes, local IDs use 512 bytes, extra IDs use 2,048 bytes and each scalar length/count uses four bytes. The shared pools and sink vector have no query-row offset. [Launcher and allocation layout](../sparse/attention_row.cu) · [Registered reference hashes and numerical thresholds](score-release-q1.py)

Run this slice check in the diagnostic directory, using the registered native q85 directory as `NATIVE85`. The arguments 57 and 58 select a half-open query range.

```bash
python3 - "$J/score-release-q1.py" "$NATIVE85" 57 58 <<'PY'
import runpy
import sys
from pathlib import Path

score = runpy.run_path(sys.argv[1])
native = Path(sys.argv[2])
first, end = map(int, sys.argv[3:5])
assert 0 <= first < end <= 85
heads = (end - first) * 64
pairs = []
for (name, stride), digest in zip(
        [("bf16.bin", 65536), ("lse.bin", 256)], score["REFERENCE_HASHES"][85]):
    actual = Path(name).read_bytes()
    assert len(actual) == stride * end
    reference = score["verified_bytes"](native / name, digest)
    region = slice(first * stride, end * stride)
    pairs.append((actual[region], reference[region]))
unequal, outside, maximum, rms = score["bf16_stats"](*pairs[0], heads * 512)
got, expected = [score["decode_lse"](data, heads) for data in pairs[1]]
lse_error = max(abs(x - y) for x, y in zip(got, expected))
print("BF16 unequal, outside tolerance, maximum absolute, relative RMS",
      unequal, outside, maximum, rms, "LSE maximum absolute", lse_error)
assert outside == 0 and rms < 0.05 and lse_error <= 1e-5
PY
```

For a later state on the clamping runtime, omit `-batch` from the production debugger command. After the first trap, set a watchpoint on `*$credit_wait_mask` and stop when all twelve warp bits are set. The `credit-warps` command repeats the core snapshot. To inspect scoreboard drain, delete that watchpoint, watch `*$credit_cycle` and stop several hundred cycles later. These commands use debugger breakpoints without changing any modeled cycles.
