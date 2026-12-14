# V2 paged CSA kernel contract

[Architecture](README.md) · [Instructions](isa.md) · [Core execution](execution.md) · [Workload](../../workloads.md#compressed-kv)

## Work and launch boundaries

Take the independent requests, suffix length R, final length L and active Main head count from the [E12 protocol](../../andante-openbpu4/experiments.md). DeepSeek-V4-Flash CSA row r sees `n=L−R+r+1` original tokens. Rank `min(prepared_entries,floor(n/4))` compressed keys with 64 D128 Indexer heads. Preserve both MXFP4 K64 boundaries, the [ordered score, cutoff and ID order](../../workloads.md#ranking-and-output-format) and the full D512 computation for each active Main head. Each head consumes 128 local visits followed by 512 compressed visits in ten 64-entry tiles. Keep one running softmax per head across both pools.

Assign Main row r to core `r mod 2`. Native consumes its own fenced ID list. With [Folded](../../andante-openbpu4/supported_instructions.md#request-completion), join the whole producer launch before reloading the list. A mixed launch may consume joined A while warp 2 submits B. Use disjoint request storage, page maps and descriptors. Wait for **both** jobs at the join before consuming B. A local barrier or cache fence cannot publish a request across cores.

Run P complete cohorts per row, where P is the active Main head count divided by 16. The [diagnostic](../../andante-openbpu4/experiments.md#csa-diagnostic) runs the first cohort. [Full evaluation](../../andante-openbpu4/experiments.md#full-architecture-evaluation) runs all four. Cohort c processes batches b=0 and 1 with heads `16*c+8*b+lane`. The two M8 query panels and both numerator arrays stay resident across the ten tiles. For each tile gather once, execute both QK batches, then execute both PV batches before replacing any raw row. This yields `10*P` gathers and `20*P` M8 tile computations per row. Keep the original full-row strides even when only the first cohort runs. Preserve the common consumer code on both arms. Producer setup, list reload and independent submission belong outside that body.

## Local storage

All intervals are half-open. SMEM locations below are hexadecimal byte offsets. MMA, vector and TMA descriptors use offsets. LSU pointers add `0x08000000`. Folded submission takes the full address `0x0800ff80`. This map starts after producer scratch drains. It assumes a 512-entry list and excludes simultaneous legacy Indexer use.

| SMEM | Contents |
| --- | --- |
| `0000–4000` | Two 8 KiB BF16 queries in K16 order |
| `4000–e000` | 64 raw rows at 640 B pitch, including 64 B padding per row |
| `e000–e800` | 512 signed 32-bit IDs retained across cohorts |
| `e800–f800` | Free |
| `f800–fa00` | 64 payload and 64 footer offsets, each a u32 relative to its pool |
| `fa00–fc00` | 64 eight-byte footers in visit order |
| `fc00–ff00` | Two 384 B states. Each holds eight partials per lane (256 B) then 32 B each for running maximum, alpha, sigma and reciprocal |
| `ff00–ff80` | Saved row and shared control, with row word at `ff00` |
| `ff80–10000` | Reserved for the optional Folded submitter |

Pair scratch group 0 with numerator 1 for b=0 and scratch 3 with numerator 2 for b=1. The numerator spans columns [0,512) of its group. Initialize it to valid FP32 zeros, including on the first tile. Equal aligned column offsets in paired groups use complementary TMEM banks.

| Scratch columns | Contents |
| --- | --- |
| [0,64), [64,128), [128,192) | Logits before scaling, masses, weighted masses |
| [192,224), [224,256) | Two packed A slots. Each holds two K32 fragments or four K16 fragments |
| [256,320), [320,384) | Two ordinary PV result slots |
| [384,388), [388,512) | Maximum in column 384 only, alignment padding, then spare columns |

The retained sigma slots are shared by both batches. Only two groups may own them at once. A larger Top-k, a different head shape or an additional live tile needs an independently checked allocation. A 2,048-ID list at `e000` would overwrite live state.

## Gather and command addresses

Stage query batch b at `8192*b`. Read its 8 KiB from byte `65536*r+8192*(2*c+b)` relative to the request's Q base. For feature d and head lane l the offset within that batch is `256*floor(d/16)+32*l+2*(d mod 16)`. Wait for unbound query and ID transfers with `WAIT_TMA` before use.

Visit local positions [n−128,n) first. A compressed ID selects one vector. For each visit, validate the ID, select its pool and translate through that request's [page table](../../workloads.md#csa-page-layout). For position u, let `x=u mod 64` and `P=pool_base+37376*page[floor(u/64)]`. The payload starts at `P+576*x` and footer at `P+36864+8*x`. Translate only the current tile.

For row i let `R(i)=0x4000+640*i`. Bind the tile's TMA byte count to slot 14 before issuing transfers. Keep source pages immutable. The complete tile expects `64*(384+128)=32768` bytes.

| Source relative to payload | Destination | Transfer |
| --- | --- | --- |
| [0,384) | `R(i)` | Three 128 B lines in one TMA issue |
| [384,448) | `R(i)+384` | Eight 8 B LSU copies |
| [448,576) | `R(i)+512` | One TMA line from a 64 B aligned source |
| Separate footer | `0xfa00+8*i` | One 8 B LSU copy |

Leave [448,512) within each SMEM row unused. Wait for the byte phase and fence LSU stores before signaling tile readiness. Malformed IDs in a full tile fail the job. For a legal partial tile never translate padding. Bind only `512*valid_count` bytes, initialize absent rows with zero data and unity scales, exclude them from the maximum and force their masses to +0. A floor logit alone can yield mass one. Skip empty tiles in both warps by agreement or use a checked fallback.

Use `pitch=5` for every direct MMA. The following offsets refer to the [ISA descriptors](isa.md#mma-descriptors). The letter t means the first token in a panel, h=0 or 1 selects the 32-feature half, g is the output group, and `j=g mod 2`.

| Phase | A | B base and layout | D and feedback |
| --- | --- | --- | --- |
| QK, t in {0,16,32,48}, d=0…432 step 16 | SMEM `8192*b+16*d` | `R(t)+d`, layout 1, footer line `(0xfa00+8*t)/128`, byte `floor(d/64)` | Scratch t, N16. Clear only at d=0 |
| QK, same t, d=448…496 step 16 | Same formula | `R(t)+512+2*(d−448)`, layout 2 | Continue the same C |
| Ordinary PV, g=0…6, t in {0,32} | Scratch `192+32*j+t/4` | `R(t)+64*g+32*h`, layout 5 | Scratch `256+64*j+32*h`, N32. Accumulate only at t=32 |
| Rotary PV, g=7, t in {0,16,32,48} | Scratch `224+t/2` | `R(t)+512+64*h`, layout 4 | Numerator `448+32*h`, N32. Always accumulate |

Traverse QK in increasing d per t and PV in increasing t with both halves at each t. Each M8 tile requires `4*32=128` QK commands, `7*2*2=28` ordinary PV commands and `4*2=8` rotary commands. The last rotary row ends exactly at `0xe000`.

For example, the first ordinary group in scratch 0 uses the following register values for h=0. Each second half (h=1) adds `32<<24` to rs1 and 32 to rs2.

| First token | rs1 | rs2 | Action |
| --- | --- | --- | --- |
| 0 | `0x00028a01000000c0` | `0x00000000001e4000` | Read packed A at column 192 and clear C |
| 32 | `0x00028a01000000c8` | `0x00000000003e9000` | Read packed A at column 200 and accumulate D at column 256 |

## Two-warp protocol

Warp 0 owns gather, softmax, correction and output. Warp 1 issues all Main MMA and their commits. Allocate peers at CTA start. A nested `START_WARP` cannot create the issuer later. Use a private loop count or publish the control record with a store fence before the handoff. A Native CTA covers one row. A Folded consumer CTA covers all rows assigned to its core, in increasing order. Both warps must agree on `10*P` cohort tiles per Native CTA and, for even R, `10*P*(R/2)` per Folded consumer CTA. The issuer must neither exit early nor wait for a discarded cohort. Restart the online state for every new row and cohort.

| Slots | Producer and event | Consumer |
| --- | --- | --- |
| 0–2, 4–7, 12 | Reserved to the Native producer and its two helpers | Finish before Main reuses producer scratch |
| 8 | Owner publishes one gathered tile | Issuer |
| 9, 10 | Issuer commits QK for b=0, then b=1 | Owner |
| 11, 13 | Owner publishes packed operands for even, odd g | Issuer |
| 3, 15 | Issuer commits PV for even, odd g | Owner |
| 14 | Owner binds gather bytes | Owner |

Warp 0 initializes consumer slots once per CTA with one arrival each. Initialize slot 12 last.

- **Native** starts three warps and uses `BAR_INIT(12,2)`. Both helpers owe slot 12 one arrival after their final fences. Warp 2 exits and warp 1 stays for Main. Warp 0 joins both helpers, finishes selection and fences the list.
- **Folded consumption** starts two warps, or three for mixed. Use slot 12 as a count-one initialization marker with no arrivals.

Each helper polls `PHASE_TEST(12,0)`. During startup only, retry the uninitialized-slot status with known valid operands and proceed on zero. In Native the helper itself owes an arrival, so slot 12 cannot have flipped yet. In a standalone CTA the marker never flips. Polling slot 8 for zero could miss an early first tile.

Keep expected parity per slot starting at zero. For a software signal, check that `ARRIVE_EXPECT_TX(slot,0)` returns the expected **old parity**, then toggle the sender’s parity. A successful `PHASE_WAIT(slot,expected)` returns one. Only then toggle the receiver’s parity. For slot 14 the owner saves the old parity returned by `ARRIVE_EXPECT_TX(14,bytes)` for its own wait. Check every command and abort coherently on error. Never allow two flips before the receiver observes the first. Carry parity over tiles and rows in a multirow CTA. On a full tile, 8, 9, 10 and 14 flip once each. Each of 11, 13, 3 and 15 flips eight times.

1. **QK.** After slot 8 the issuer commits batch 0 to 9 and batch 1 to 10. The owner waits on 9, computes softmax 0, fences alpha and prepares ordinary group 0 while QK 1 can run. Wait on 10, finish softmax 1 and fence its alpha stores before releasing batch 0 group 0. Keep the two alpha mailboxes distinct.
2. **Issue.** On each ready signal, submit the group's four ordinary or eight rotary commands and commit to its done slot. After the snapshot the next ready ordinary group may enter free records. No operand request may precede admission. Completion still requires the done event.
3. **Ordinary groups.** After releasing 0, prepare and release 1. For g=1…5, start MULMAX and both dependent divides for g+1. Wait for done(g−1), then UPDATE(g−1). The second divide may still run during UPDATE. Wait for its actual result and for UPDATE completion before storing sigma and reciprocal, fencing, packing and releasing g+1. This releases the old parity's A, D and sigma before reuse.
4. **Rotary handoff.** After releasing 6, prescale the disjoint rotary numerator with UPDATE mode 1. Wait for done5, UPDATE5 and PACK rotary masses in the odd A slot. Observe **done6** before releasing 7. During rotary run UPDATE6. Only then may batch 1 prepare its first ordinary group using the freed even slot. Observe done7 before releasing that group. Repeat the PV sequence for batch 1 without a further preload.
5. **Finish.** Both batches must finish rotary, all updates and the last raw reads before another gather. Finish all ten tiles before normalizing the cohort. Fence output stores and preserve the request join. The issuer exits after its agreed final group, without waiting for a nonexistent next tile.

## Ordered arithmetic

Use [V2 arithmetic](isa.md#arithmetic-contract), binary32 RNE with gradual underflow for scalar operations, and explicit fused operations only where specified. Keep finite inputs, finite intermediates and footer codes 1–254 for the initial matched CSA qualification. Test code 0 and 255 separately against the target consumer before extending this claim. In particular, constructing a scale by shifting a byte into the FP32 exponent field gives zero at code 0, whereas the V2 UE8M0 rule gives `2^−127`.

- **QK.** Use scaled BF16 keys for the first 448 features and stored BF16 for the last 64. Retain all 32 ordered K16 feedback boundaries. Scale the final dot by the rounded product of `1/sqrt(512)` and `log2(e)`, each rounded to binary32 first.
- **Softmax.** Initialize the running maximum to `−1e30` and eight partial sums per head to zero. Update the maximum across valid logits and the old maximum. Form `alpha=exp2(old_max−new_max)` and `mass[i]=exp2(logit[i]−new_max)`. For each consecutive eight masses sum adjacent pairs, then adjacent pairs of sums, then the last pair. Add this to the separately rounded product of the matching old partial and alpha.
- **Ordinary PV.** For each g below seven use MULMAX on mass and footer byte g with floor `1e−10`. Read the per-head maximum, divide by 448 to obtain sigma, then divide one by sigma. Fence the sigma and reciprocal stores before every mode-0 PACK, including group 0. Use retained slot `g mod 2`. Feed the resulting E4M3 weights and **unscaled** E4M3 values through two K32 updates from +0. UPDATE the corresponding 64 numerator columns using alpha and retained sigma. Reusing the scaled K panel here would apply the footer twice.
- **Rotary PV.** Round the masses directly to BF16. Feed the rounded `old*alpha` as C to the first of four ordered K16 steps. Keep the running C in that sequence.
- **Output.** Sum the eight final partials in ascending order from +0 to obtain T. Let m be the running maximum and s the sink times `log2(e)`. With T positive, form `u=exp2(min(0,m−s))`, `v=exp2(min(0,s−m))` and `inv=u/fma32(T,u,v)`. Round each `numerator*inv` to BF16. With `a=m+log2(T)`, write binary32 `max(a,s)+log2(1+exp2(−abs(a−s)))` as LSE. The sink enters only the denominator. For T zero return all zeros and LSE s, including when the sink lies below the floor.

Preserve the ordered software approximations in both arms. For nonpositive exp2 input clamp at −150, choose the nearest even integer n and set `y=(x−n)*ln(2)` after clamping x. Use Horner FMAs starting at `1/7!` with coefficients `1/i!` for i=6 down to 0 and scale the polynomial value by `2^n` with one final rounding. Forming `2^−150` as a binary32 factor first would lose nonzero subnormal results. For log2 write `x=u*2^k` with `1<=u<2`, set `y=(u−1)/(u+1)` and evaluate p in `y*y` from `1/15` through `1/13,1/11,…,1` with FMAs. Return `fma32((y+y)*p,log2(e),k)`. Round each constant and individual operation. Validate these approximations separately from fragment agreement.

For head H and feature d, write the output at byte `65536*r+8192*floor(H/8)+32*floor(d/2)+4*(H mod 8)+2*(d mod 2)` from the output base. LSE is at `256*r+4*H` from its own base. Both buffers remain disjoint from all live inputs and the other request.
