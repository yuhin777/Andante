#if CSA_SMEM_SCORES && (!CSA_TOPK_12K || HISTORY != 24576 || LOCAL_SCORE_OFFSET != 0x4000)
#error "Local scores need the 24 Ki CSA resident layout"
#endif
#if CSA_HIST4 && !CSA_SMEM_SCORES
#error "Unrolled histogram needs disjoint local scores"
#endif
// Exact Top-512 or Top-2048 for one full OpenBPU4 warp. The caller fences global stores
// before entry. a0 points to finite binary32 scores (128 B aligned and
// allocated up to a whole TMA line), a1 = J, a2 = lane, a3 = SMEM ID list.
// Clobbers all GPRs except ra and x0. No stack or constant pool is used.
// Build with -DCSA_TOPK_COMPACT=0 for the same radix search with full scans.
#ifndef CSA_K
#define CSA_K 512
#endif
#if CSA_K != 512 && (CSA_K != 2048 || CSA_TOPK_12K)
#error Top-2048 requires the tiled selector with space for its compaction planes
#endif
#ifndef CSA_TOPK_COMPACT
#define CSA_TOPK_COMPACT 1
#endif

// The short four-query replay has at most 12,288 keys and puts its
// result list at 0xe000. A 256-bin histogram leaves 48 KiB for ranks.
// Switch back to the original tiled path for longer histories.
#if CSA_TOPK_12K
    .equ FirstShift, 24
    .equ FirstMask, 255
    .equ TileWords, 12288
    .equ Histogram, 0x0800c000
    .equ CompactHistogram, 0x08002000
    .equ CandidateBase, 0x08000000
    .equ IdDelta, 0xc000
    .equ MaxExcess, 1536
#else
    .equ FirstShift, 23
    .equ FirstMask, 511
    .equ TileWords, 8192
    .equ Histogram, 0x08008000
    .equ CompactHistogram, 0x08000000
    .equ CandidateBase, 0x08008000
    .equ IdDelta, 0x3000
    .equ MaxExcess, 3072 - CSA_K
#endif

    .section .text
    .balign 4
    .globl csa_topk
    .type csa_topk, @function
    .option push
    .option norvc
    .option norelax

// Signed raw bits f map to 0x80000000 +/- abs_bits(f), including both
// zeros. The sign-extended 32-bit keys still sort correctly under SLTU.
    .macro key_from_raw
    sraiw t1, t0, 31
    or    t2, t1, a4
    xor   t0, t0, t2
    subw  t0, t0, t1
    .endm

#if CSA_HIST4
// Unroll only a resident histogram. Four source vectors are independent,
// but successive keys of one lane may select the very same bin. Do all
// histogram reads and writes in their original order. While reading a bin,
// convert the next key using only registers. s8 is dead until .Lfound.
    .macro count_ready key, next, off, first
    .if \first
    sw    \key, \off(s9)
    srliw t1, \key, FirstShift
    .else
    and   t1, \key, s7
    .endif
    slli  t1, t1, 5
    add   t1, t1, s1
    lw    t3, 0(t1)
    .if \first
    .ifnb \next
    sraiw t2, \next, 31
    or    \key, t2, a4
    xor   \next, \next, \key
    subw  \next, \next, t2
    .endif
    addi  t3, t3, 1
    .else
    sltu  t2, s7, \key
    xori  t2, t2, 1
    .ifnb \next
    xor   \next, \next, s5
    srlw  \next, \next, s4
    .endif
    add   t3, t3, t2
    .endif
    sw    t3, 0(t1)
    .endm

    .macro count_four first
    // s10 includes the same lane offset as s9. Leave 0..3 full vectors
    // to the original code, including the masked final compacted vector.
    addi  t6, s10, -96
    bgeu  s9, t6, .Ltail\@
.Lfour\@:
    lw    t0, 0(s9)
    lw    t4, 32(s9)
    lw    t5, 64(s9)
    lw    s8, 96(s9)
    .if \first
    key_from_raw
    .else
    xor   t0, t0, s5
    srlw  t0, t0, s4
    .endif
    count_ready t0, t4,  0, \first
    count_ready t4, t5, 32, \first
    count_ready t5, s8, 64, \first
    count_ready s8,   , 96, \first
    addi  s9, s9, 128
    bltu  s9, t6, .Lfour\@
    bgeu  s9, s10, .Lcutoff
.Ltail\@:
    .endm
#endif

// Histogram layout is bin-major, with a private word per lane. Different
// lanes always address different banks, even for an all-equal vector.
    .macro first_digit save
    lw    t0, 0(s9)
    addi  s9, s9, 32
    key_from_raw
    .if \save
    sw    t0, -32(s9)
    .endif
    srliw t1, t0, FirstShift
    slli  t1, t1, 5
    add   t1, t1, s1
    lw    t2, 0(t1)
    addi  t2, t2, 1
    sw    t2, 0(t1)
    .endm

// XOR cancels the chosen high bits. Any other high prefix leaves a
// digit greater than s7. Its increment is zero, even after masking.
    .macro refine_digit raw
    lw    t0, 0(s9)
    addi  s9, s9, 32
    .if \raw
    key_from_raw
    .endif
    xor   t1, t0, s5
    srlw  t1, t1, s4
    sltu  t2, s7, t1
    and   t1, t1, s7
    slli  t1, t1, 5
    add   t1, t1, s1
    lw    t3, 0(t1)
    xori  t2, t2, 1
    add   t3, t3, t2
    sw    t3, 0(t1)
    .endm

// Inclusive scan of t1. SHFL.UP falls back to self below each distance.
// sp/gp/tp exclude these contributions. t2 receives the warp total.
    .macro inclusive
    li    t2, 449
    .insn r 0x5b, 0, 2, t3, t1, t2
    and   t3, t3, sp
    add   t1, t1, t3
    li    t2, 450
    .insn r 0x5b, 0, 2, t3, t1, t2
    and   t3, t3, gp
    add   t1, t1, t3
    li    t2, 452
    .insn r 0x5b, 0, 2, t3, t1, t2
    and   t3, t3, tp
    add   t1, t1, t3
    li    t2, 455
    .insn r 0x5b, 3, 2, t2, t1, t2
    .endm

csa_topk:
#if CSA_TOPK_12K
    // The in-place compactor cannot coexist with a second input refill.
#if CSA_SMEM_SCORES
    li    t0, INDEX_KEYS(HISTORY)
#else
    li    t0, TileWords
#endif
    bltu  t0, a1, .Lreject
#endif
    slli  a5, a2, 2
    li    t0, CSA_K
    bltu  t0, a1, .Lsearch
    // Small rows have no cutoff and issue no score reads.
    add   a3, a3, a5
    mv    t1, a2
.Lappend:
    sltu  t2, t1, a1
    addi  t2, t2, -1
    or    t2, t2, t1
    sw    t2, 0(a3)
    addi  a3, a3, 32
    addi  t1, t1, 8
    bltu  t1, t0, .Lappend
    ret

.Lsearch:
    lui   a4, 0x80000
    li    a6, 16
    sll   a6, a6, a2
    addi  a6, a6, 1
    sltiu sp, a2, 1
    addi  sp, sp, -1
    sltiu gp, a2, 2
    addi  gp, gp, -1
    sltiu tp, a2, 4
    addi  tp, tp, -1
    // s11 = 0 for raw DDR tiles, 1 for a cached row, 2 for compacted
    // keys and IDs. Digits run MSB first, either 9/8/8/7 or 8/8/8/8.
    li    s11, 0
#if CSA_SMEM_SCORES
    // Joined Native helpers stored raw scores in one local row. The first
    // histogram converts them in place. Compaction still writes at offset 0.
    mv    s0, a0
#else
    li    s0, 0x08000000
#endif
    add   s0, s0, a5
    li    s4, FirstShift
    li    s5, 0
    li    s6, CSA_K
    li    s7, FirstMask
.Lhistogram:
    li    s1, Histogram
    li    t0, 2
    bne   s11, t0, .Lclear
    li    s1, CompactHistogram
.Lclear:
    add   s1, s1, a5
    mv    t0, s1
    addi  t1, s7, 1
    slli  t1, t1, 5
    add   t1, t1, s1
.Lzero:
    .irp off,0,32,64,96,128,160,192,224
    sw    zero, \off(t0)
    .endr
    addi  t0, t0, 256
    bne   t0, t1, .Lzero

    li    s2, 0
.Lcount_tile:
    jal   a7, .Ltile
    li    t0, FirstShift
    bne   s4, t0, .Lrefine
    li    t0, TileWords
    bltu  t0, a1, .Lstream_first
    // A row fitting in one tile pays for conversion only once.
    li    s11, 1
#if CSA_HIST4
    count_four 1
#endif
.Lcache_first:
    first_digit 1
    bltu  s9, s10, .Lcache_first
    j     .Lcutoff
.Lstream_first:
    first_digit 0
    bltu  s9, s10, .Lstream_first
    j     .Lcount_next
.Lrefine:
    beqz  s11, .Lstream_refine
#if CSA_HIST4
    count_four 0
#endif
.Lcached_refine:
    refine_digit 0
    bltu  s9, s10, .Lcached_refine
    j     .Lcutoff
.Lstream_refine:
    refine_digit 1
    bltu  s9, s10, .Lstream_refine
.Lcount_next:
    bltu  s2, a1, .Lcount_tile

.Lcutoff:
    slli  t0, s7, 5
    add   t0, t0, s1
    li    t3, 449
    li    t4, 450
    li    t5, 452
.Lbin:
    lw    t1, 0(t0)
    addi  t0, t0, -32
    .insn r 0x5b, 2, 2, t2, t1, t3
    add   t1, t1, t2
    .insn r 0x5b, 2, 2, t2, t1, t4
    add   t1, t1, t2
    .insn r 0x5b, 2, 2, t2, t1, t5
    add   t1, t1, t2
    bgeu  t1, s6, .Lfound
    sub   s6, s6, t1
    addi  s7, s7, -1
    j     .Lbin
.Lfound:
    sllw  t0, s7, s4
    or    s5, s5, t0
    sub   s8, t1, s6
    // Exactly k keys at or above this prefix ends the search early.
    beqz  s8, .Lpublish
    beqz  s4, .Lpublish
#if CSA_TOPK_COMPACT
    // There are k + surplus qualifying keys. Compact once, retaining
    // both the known winners and unresolved ties in ascending ID order.
    li    t0, 2
    beq   s11, t0, .Lnext_digit
    li    t0, MaxExcess
    bltu  t0, s8, .Lnext_digit
    // Avoid copying a dense prefix when another scan is cheaper.
    slli  t0, s8, 1
#if CSA_K == 512
    addi  t0, t0, 1024
#else
    li    t1, 2*CSA_K
    add   t0, t0, t1
#endif
    bltu  a1, t0, .Lnext_digit
    li    s7, CandidateBase
    li    s8, 0
    j     .Lemit
#endif
.Lnext_digit:
    addi  s4, s4, -8
    li    s7, 255
    bgez  s4, .Lhistogram
    li    s4, 0
    li    s7, 127
    j     .Lhistogram

.Lpublish:
    mv    s7, a3
.Lemit:
    addi  s1, s7, -4
    li    s2, 0
.Lemit_tile:
    jal   a7, .Ltile
.Lemit_vec:
    lw    t0, 0(s9)
    bnez  s11, .Lkey_ready
    key_from_raw
.Lkey_ready:
    sltu  t4, t0, s5
    beqz  s8, .Lpack
    // Consume the earliest surplus cutoff equals across whole vectors.
    // Once the budget is exhausted, all later equal IDs qualify.
    xor   t1, t0, s5
    seqz  t1, t1
    mv    t5, t1
    inclusive
    sltu  t3, s8, t1
    xori  t3, t3, 1
    and   t5, t5, t3
    or    t4, t4, t5
    sub   s8, s8, t2
    bgez  s8, .Lpack
    li    s8, 0
.Lpack:
    // Pack a lane bit above a four-bit count. One scan produces both the
    // write mask and the destination offsets. t4 is zero for winners.
    addi  t1, t4, -1
    and   t1, t1, a6
    inclusive
    beqz  t2, .Ladvance
    andi  t1, t1, 15
    slli  t1, t1, 2
    add   t1, t1, s1
    andi  t3, t2, 15
    slli  t3, t3, 2
    add   s1, s1, t3
    srli  t2, t2, 4
    li    t3, 255
    li    t4, 2
    bne   s11, t4, .Llinear
    li    t5, IdDelta
    add   t5, t5, s9
    lw    t5, 0(t5)
    j     .Lstore_id
.Llinear:
    mv    t5, s3
    beq   s7, a3, .Lstore_id
    // For 12K, the whole vector is in registers before the masked copy.
    // Destination never passes source. Up to 2,048 IDs replace the old
    // histogram at 0xc000. The next histogram starts after kept ranks.
    // The tiled variant uses two disjoint 3,072-word candidate planes.
    li    t6, IdDelta
    add   t6, t6, t1
    csrw  0x00a, t2
    sw    t0, 0(t1)
    sw    t5, 0(t6)
    csrw  0x00a, t3
    j     .Ladvance
.Lstore_id:
    csrw  0x00a, t2
    sw    t5, 0(t1)
    csrw  0x00a, t3
.Ladvance:
    addi  s9, s9, 32
    addi  s3, s3, 8
    bltu  s9, s10, .Lemit_vec
    bltu  s2, a1, .Lemit_tile
    beq   s7, a3, .Ldone
    // Mask just the invalid lanes in the last compacted vector. A zero
    // key is strictly below all finite ranks and the first chosen prefix.
    addi  s1, s1, 4
    sub   a1, s1, s7
    srli  a1, a1, 2
    add   s0, s7, a5
    li    s11, 2
    andi  t0, a1, 7
    beqz  t0, .Lnext_digit
    li    t1, 255
    sll   t2, t1, t0
    andi  s1, s1, -32
    add   s1, s1, a5
    csrw  0x00a, t2
    sw    zero, 0(s1)
    csrw  0x00a, t1
    j     .Lnext_digit
.Ldone:
    ret

// Stage at most TileWords raw scores at offset zero. A resident array takes
// the same path through s9..s10 without issuing TMA. s2 advances by the
// live count. s3 starts at the original ID of each lane in the new tile.
.Ltile:
    mv    s9, s0
    add   s3, s2, a2
    sub   t0, a1, s2
    li    t1, TileWords
    bgeu  t1, t0, .Lextent
    mv    t0, t1
.Lextent:
    addi  s10, t0, 7
    andi  s10, s10, -8
    slli  s10, s10, 2
    add   s10, s10, s9
    slli  t1, s2, 2
    add   s2, s2, t0
    bnez  s11, .Ltile_done
#if !CSA_SMEM_SCORES
    add   t1, t1, a0
    addi  t2, t0, 31
    srli  t2, t2, 5
    slli  t3, t2, 17
    slli  t2, t2, 6
    or    t2, t2, t3
    .insn r 0x5b, 4, 0, t6, t1, t2
    bnez  t6, .Lreject
    .insn r 0x5b, 5, 0, t6, zero, zero
    bnez  t6, .Lreject
    .insn r 0x5b, 5, 1, t6, zero, zero
    bnez  t6, .Lreject
#endif
    andi  t0, t0, 7
    beqz  t0, .Ltile_done
    // Raw all-ones maps to rank 1. Ignore arbitrary bytes in TMA padding.
    li    t1, -1
    sll   t2, t1, t0
    csrw  0x00a, t2
    sw    t1, -32(s10)
    csrw  0x00a, t1
.Ltile_done:
    jr    a7
.Lreject:
    .word 0
    .size csa_topk, .-csa_topk
    .option pop
