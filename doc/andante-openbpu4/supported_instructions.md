# Revision 2 submission and ownership

This is the proposed replacement for the [revision 1 command contract](revision-1.md). The [baseline ISA](../openbpu4/supported_instructions.md) needs no new native operation. The [software schedule](../openbpu4/sparse-attention.md) owns all five workload mappings. A scan is local to one core and one CTA.

## Capability and instruction

After loading the FPGA image, read host AXI4-Lite word `0x064` before selecting the kernel binary. Retain bit 31 (`ENABLE_IDX`). Allocate previously zero bit 30 to the revision 2 layout. Bits 31:30 are `00` for native, `10` for the existing revision 1 and `11` for revision 2. Treat `01` as invalid. A revision 2 implementation accepts only version 2. This avoids dual descriptor decoders. The [current wrapper](../../rtl/openbpu4/baseline/openbpu4_u250_wrapper.sv) cannot advertise revision 2.

<a id="submit"></a>

| Field | Contract |
| --- | --- |
| `IDX_SUBMIT rd, rs1, rs2` | R type, `.insn r 0x5b, 0, 3, rd, rs1, rs2`. Disabled or unknown opcode combinations fault before reaching the router. |
| `rs1` | Physical address `0x0800_ff80`, the last SMEM row |
| `rs2` | Slot in [3:0], destination in bit 4, expected old parity in bit 5. Bits 63:6 zero. |
| `rd` | All lanes receive zero on acceptance or zero-extended `UINT32_MAX` on rejection. `x0` suppresses the write only. |

Use the full active mask and uniform 64-bit operands. Preserve the two [router visits](rtl_specs/openbpu4_idx_top.md#enable-idx-delta). Static failures reject immediately. A legal request waits for an idle producer. Read the descriptor once, validate it and arbitrate again. Only the second win can transfer ownership, with valid snapshot, claimable slot and matching parity on that edge. A rejected probe has no effect beyond the local read and decision. No L2 request, destination write, arrival or waiter follows. Hold responses independently of execution. A delayed status must never restart a scan.

## Descriptor

Write the entire 128 B little-endian row. The producer consumes just a 32 B header, verifies zeros in the rest and never rereads the descriptor. This replaces the revision 1 mode, original position, compressed capacity and five plane pointers.

| Offset | Type | Field and validity |
| ---: | --- | --- |
| 0 | u16 | `version = 2` |
| 2 | u16 | `control` bit 0 selects k=2,048 over 512, bit 1 selects H=64 over 32. Other bits zero. |
| 4 | u32 | `V` in [0,524288], the software-computed exclusive bound |
| 8 | u32 | Zero |
| 12 | u32 | `cookie` for fault attribution. No lifetime or ordering function. |
| 16 | u64 | `Q_base` of this row |
| 24 | u64 | `K_base` of the contiguous index history for this request and layer |
| 32..127 | bytes | Zero |

Use [half-plane blocks](../openbpu4/sparse-attention.md#prepared-index-data). For `G=ceil(V/16)>0` require 64 B alignment, `Q_bytes=1152*(H/16)` and `K_bytes=1088*G`. Validate each `base ≥ 0x1_0000_0000` and `base+bytes ≤ 0x1_0000_0000+ddr_bytes` including the padded final block. Widen before rounding, multiplying or shifting and use 65-bit end checks. The final exclusive end may equal the aperture end. Reject wraparound. For `V=0` require both bases zero. Skip all setup, score and selection reads and fill the destination with k words of −1.

Software validates allocation sizes, aliases, profile, preprocessed inputs, page versions and all attention spans. It retains V and k separately for each live row. Inputs are immutable through publication. The scan needs no mapped address lookup, physical KV identifier, global output pointer or MMIO completion word.

## Local storage

Offsets are relative to `0x0800_0000`. All ranges are half open. Region i begins at SMEM row `64*i`. A six-bit line and three-bit region form the nine-bit row address.

| Offset | Rows | Owner |
| --- | ---: | --- |
| `[0x0000,0x2000)` | 0–63 | ID destination 0 |
| `[0x2000,0x4000)` | 64–127 | ID destination 1 |
| `[0x4000,0x6000)` | 128–191 | Retained ranks for the active scan |
| `[0x6000,0x8000)` | 192–255 | Incoming rank run 0 |
| `[0x8000,0xa000)` | 256–319 | Incoming rank run 1 |
| `[0xa000,0xff80)` | 320–510 | [Common attention](../openbpu4/sparse-attention.md#bounded-panel-schedule), 24,448 B |
| `[0xff80,0x10000)` | 511 | Submission descriptor |

At `0x2000*dest + 4*j` store signed little-endian i32 logical ID `ids[j]`. The first `min(V,k)` are strictly increasing. Pad through `k−1` with `0xffff_ffff`. Only 16 or 64 lines belong to this result. Leave the unused suffix of a short-budget slot untouched. During selection the active destination is scratch. No LSU reader, DXA transfer or MMA operand may alias its reservation. An already joined list in the other slot remains readable. In a native-only row the same five regions belong to software.

<a id="ordering"></a>

## Ordering and reuse

Use one owner warp. Initialize slots 14 and 15 with one arrival each, old phase zero. Use separate slots for attention DXA and commits. Every producer must be installed before its consumers wait. Equivalent multi-warp schedules must collect release from every reader and waiter before reuse.

```text
START_WARP(1)
initialize_slots()
phase[0..1] = 0
if jobs:
    submit_checked(jobs[0], 0)
for i in range(len(jobs)):
    p = i % 2
    require(PHASE_WAIT(14+p, phase[p]) == 1)
    phase[p] ^= 1
    if i+1 < len(jobs):
        submit_checked(jobs[i+1], 1-p)
    attend_all_heads(jobs[i], smem_offset=0x2000*p, count=min(V[i],k[i]))
    release_after_last_reader(p)
FENCE.GMEM()
END_WARP()
```

- `submit_checked(job,p)` sets `rs2=(14+p) | (p<<4) | (phase[p]<<5)`. It reserves the unowned destination and workspace, completes any prior local DDR writes with `FENCE.GMEM`, writes the descriptor, executes `FENCE.ASYNC.SMEM` and checks the submit status. Freeze the descriptor through that status. Only a successful submission creates a phase obligation. If a submit fails, take a uniform error path, drain accepted work and report failure. Never wait on the rejected request.
- Claim one [available phase](../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation). Exclude slot mutations through the final ID ACK. Reads and waits are legal while locked. Ignore earlier scratch ACKs. On final ACK at e deliver exactly one arrival, zero transaction bytes, flip parity, clear lock and release the writer. The next probe may start on e+1. A test on e sees old parity. A wait on e uses updated parity. A wake and the corresponding response can arrive in either order. Resume after both and writeback.
- Hold the old result and its metadata until the last consumer and waiter have finished. Otherwise a delayed waiter can miss two flips. The next job may update the shared rank planes after writer release. On independent input preparation acquire main Q, KV and page tables separately. `WAIT_MMA`, `WAIT_DXA` and custom fences never substitute for joining a scan.
- A numeric or access fault after admission [aborts the launch](proposal.md#drain-and-failure). Preserve revision 1 first-error arbitration, cookie and location. Code 8 names the offending group, lane and field. Invalidate even a previously published result from a failed launch. Retry only with validated inputs after full drain.

The serialized control delays the next submission until after the consumer returns. Both schedules have one job per original row and one producer per core. Neither may depend on an unlaunched CTA to release a slot.
