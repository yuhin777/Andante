// Dual-warp native MiniMax MSA (mode=0) producer + reducer for R in 1..32, b in 0..128.
// Compiled with -DROWS=<R> (W_GROUPS = (ROWS + 7) / 8 in 1..4).
//
// Warp 0 (msa_producer): a0 = DDR descriptor pointer (job j), a1 = BLOCKS (b),
// a2 = lane (0..7), a3 = ROWS (R). Preserves ra; clobbers temporaries and s0..s11.
// Warp 1 (msa_reducer): a1 = BLOCKS (b), a2 = lane (0..7), a3 = ROWS (R).
// Runs concurrent LD16 + 8-way fmax.s reduction across blocks 0..b-1, writes
// canonical unsigned ranks into SMEM [0x7000, 0xb000), and fences SMEM before
// signaling Warp 0 on barrier 8. Warp 0 selects, sorts, and exports at
// 0x0800e000 + 64*row. Both warps stay in the CTA for the hart's job stream.
    .section .text.msa_producer,"ax",@progbits
    .option norvc
    .globl msa_producer, msa_mma_block, msa_topk, msa_selected
    .globl msa_reducer, msa_reduce_block, msa_rank_store, msa_reduce_done
    .type msa_producer, @function
    .type msa_reducer, @function

    .equ KEY_BUF0, 0x2000
    .equ KEY_BUF1, 0x4800
    .equ KEY_BYTES, 0x2200        // 8192 B kval + 512 B kscale
    .equ Q_SCALE_COL, 256
    .equ KEY_SCALE0, 272
    .equ KEY_SCALE1, 304
    .equ RANK_SMEM, 0x7000
    .equ SEL_SMEM, 0xB000
    .equ EXP_SMEM, 0x0800e000
    .equ BIND, (1 << 23)
    .equ W_GROUPS, ((ROWS + 7) / 8)
    .equ WG_STRIDE, (32 * W_GROUPS)

    .macro checked f3, f7, lhs, rhs
    .insn r 0x5b, \f3, \f7, t6, \lhs, \rhs
    bnez t6, .Lreject
    .endm

    .macro expect slot, bytes
    .insn r 0x5b, 2, 1, t6, \slot, \bytes
    srli t6, t6, 1
    bnez t6, .Lreject
    .endm

    .macro wait_phase slot, parity
    .insn r 0x5b, 4, 1, t6, \slot, \parity
    addi t6, t6, -1
    bnez t6, .Lreject
    .endm

    .macro init_bar slot, count
    li t0, \slot
    li t1, \count
    checked 0, 1, t0, t1
    .endm

    // t0 = block index (clobbers t1..t4, t6; preserves a0..a7, s0..s11).
    .macro fetch_keys
    andi t1, t0, 1
    li t2, KEY_BYTES
    expect t1, t2
    neg t3, t1
    li t4, (KEY_BUF1 - KEY_BUF0)
    and t3, t3, t4
    li t4, KEY_BUF0
    add t3, t3, t4
    slli t1, t1, 19
    add t3, t3, t1
    li t4, (BIND | (1 << 16))
    or t3, t3, t4
    slli t4, t0, 13
    checked 5, 0, t3, t4
    li t4, ((1 << 16) + 8192)
    add t3, t3, t4
    slli t4, t0, 9
    checked 5, 0, t3, t4
    .endm

    .macro load_scale_pair i, low, high
    lw t0, (32*\i)(t1)
    fmv.w.x \low, t0
    srliw t0, t0, 16
    fmv.w.x \high, t0
    .endm

    // Stage 128 kscale pairs from SMEM (s4 + 8192) into TMEM cols s5..s5+31.
    .macro stage_kscales
    add t1, s2, s4
    li t2, 8192
    add t1, t1, t2
    load_scale_pair 0,  f0,  f8
    load_scale_pair 1,  f1,  f9
    load_scale_pair 2,  f2,  f10
    load_scale_pair 3,  f3,  f11
    load_scale_pair 4,  f4,  f12
    load_scale_pair 5,  f5,  f13
    load_scale_pair 6,  f6,  f14
    load_scale_pair 7,  f7,  f15
    checked 7, 0, s5, zero
    load_scale_pair 8,  f0,  f8
    load_scale_pair 9,  f1,  f9
    load_scale_pair 10, f2,  f10
    load_scale_pair 11, f3,  f11
    load_scale_pair 12, f4,  f12
    load_scale_pair 13, f5,  f13
    load_scale_pair 14, f6,  f14
    load_scale_pair 15, f7,  f15
    addi t2, s5, 16
    checked 7, 0, t2, zero
    .endm

    // Issue 8 M8N32K64 MMAs (4 Key tiles x 2 K64 halves) for warpgroup wg in 1..3.
    // Reads qval at 512*wg, qscale at 256+2*wg, kval at s4, kscale at s5.
    // Writes D at d_rg = 2*p + (wg&1), d_col = 128*(wg>>1) + 32*tile.
    .macro mma_warpgroup wg
    slli t0, s3, 1
    addi t0, t0, (\wg & 1)         // d_rg = 2*p + (wg & 1)
    slli t0, t0, 33
    li t1, (128 * (\wg >> 1))
    slli t1, t1, 24
    or t0, t0, t1                  // base d_rg/d_col
    li t1, ((Q_SCALE_COL + 2 * \wg) << 40)
    or t0, t0, t1
    li t1, (512 * \wg)
    or a0, t0, t1                  // a0 for tile=0, z=0

    slli a3, s5, 40                // base sb_col = s5
    li t1, ((2 << 18) | (2 << 16))
    or a3, a3, t1
    or a3, a3, s4                  // a3 for tile=0, z=0

    li t2, ((1 << 40) + 256)       // delta sa_col +1, a_addr +256 (z=0 -> z=1)
    li t3, ((8 << 40) + (1 << 21) + 1024) // delta sb_col +8, accum=1, b_offset +1024
    add a1, a0, t2
    add a4, a3, t3
    checked 0, 0, a0, a3           // tile 0, z=0
    checked 0, 0, a1, a4           // tile 0, z=1

    li t4, (32 << 24)              // d_col +32
    li t5, ((4 << 40) + 2048)      // sb_col +4, b_offset +2048 (tile 0 -> 1)
    add a0, a0, t4
    add a1, a1, t4
    add a3, a3, t5
    add a4, a4, t5
    checked 0, 0, a0, a3           // tile 1, z=0
    checked 0, 0, a1, a4           // tile 1, z=1

    add a0, a0, t4
    add a1, a1, t4
    li t5, ((12 << 40) + 2048)     // sb_col +12 (tile 1 -> 2)
    add a3, a3, t5
    add a4, a4, t5
    checked 0, 0, a0, a3           // tile 2, z=0
    checked 0, 0, a1, a4           // tile 2, z=1

    add a0, a0, t4
    add a1, a1, t4
    li t5, ((4 << 40) + 2048)      // sb_col +4 (tile 2 -> 3)
    add a3, a3, t5
    add a4, a4, t5
    checked 0, 0, a0, a3           // tile 3, z=0
    checked 0, 0, a1, a4           // tile 3, z=1
    .endm

    // Branchless Top-15 scan update for step offset (off) and block index (id_reg).
    .macro scan_step off, id_reg
    lwu t0, (\off)(a2)
    sltu t1, a0, t0                // strict >: smaller blk wins ties
    neg t1, t1
    xor t2, a0, t0
    and t2, t2, t1
    xor a0, a0, t2
    xor t2, a1, \id_reg
    and t2, t2, t1
    xor a1, a1, t2
    .endm

    // Branchless unsigned compare-and-swap (rx <= ry). Clobbers t0, t1.
    .macro cmp_swap rx, ry
    sltu t0, \ry, \rx
    neg t0, t0
    xor t1, \rx, \ry
    and t1, t1, t0
    xor \rx, \rx, t1
    xor \ry, \ry, t1
    .endm

msa_producer:
    mv s7, ra
    mv s1, a1                      // b (0..128)
    slli s2, a2, 2
    li t0, 0x08000000
    add s2, s2, t0                 // SMEM_BASE + 4*lane
    mv s8, a3                      // ROWS (1..32)
    addi t0, a3, 7
    srli s6, t0, 3                 // W_GROUPS = (ROWS + 7) >> 3
    beqz s1, msa_topk

    init_bar 0, 1
    init_bar 1, 1
    init_bar 2, 1
    init_bar 4, 1
    init_bar 5, 1
    init_bar 6, 1
    init_bar 7, 1
    // Slot 8 starts at parity 0 once per CTA. After each job's panel slots
    // are ready, flip 0 -> 1 to release Warp 1. Its completion flips 1 -> 0.
    li t0, 8
    expect t0, zero

    // Configure DXA descriptors 0 (qval), 1 (kval), 2 (kscale) and start qval + blk 0 keys
    // before loading Q scales from DDR so DXA transfers overlap LSU + ST16 staging.
    ld t0, 16(a0)                  // qval DDR base
    slli t1, s6, 19                // total_bursts = 8 * W_GROUPS
    slli t2, s6, 8                 // tile_lines = 4 * W_GROUPS, shifted by 6
    or t1, t1, t2                  // desc slot = 0
    checked 4, 0, t0, t1
    slli t2, s6, 9                 // 512 * W_GROUPS bytes
    li t0, 2
    expect t0, t2
    li t3, (BIND | (2 << 19))      // bar 2, desc 0, SMEM 0x0000
    checked 5, 0, t3, zero

    ld t0, 40(a0)                  // kval DDR base
    slli t1, s1, 23                // total_bursts = 128 * b
    li t2, ((64 << 6) | 1)         // tile_lines = 64, slot 1
    or t1, t1, t2
    checked 4, 0, t0, t1
    ld t0, 48(a0)                  // kscale DDR base
    slli t1, s1, 19                // total_bursts = 8 * b
    ori t1, t1, ((4 << 6) | 2)     // tile_lines = 4, slot 2
    checked 4, 0, t0, t1

    li t0, 0
    fetch_keys

    // Load Q scales from DDR (LSU, 64B-128B) into TMEM rg=0, cols 256..263.
    li t0, 0x7f7f
    .irp fr,f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13,f14,f15
    fmv.w.x \fr, t0
    .endr
    ld t1, 24(a0)
    slli t2, a2, 2
    add t1, t1, t2
    lw t0, 0(t1)
    fmv.w.x f0, t0
    srliw t0, t0, 16
    fmv.w.x f1, t0
    li t3, 1
    beq s6, t3, .Lqscale_done
    lw t0, 32(t1)
    fmv.w.x f2, t0
    srliw t0, t0, 16
    fmv.w.x f3, t0
    li t3, 2
    beq s6, t3, .Lqscale_done
    lw t0, 64(t1)
    fmv.w.x f4, t0
    srliw t0, t0, 16
    fmv.w.x f5, t0
    li t3, 3
    beq s6, t3, .Lqscale_done
    lw t0, 96(t1)
    fmv.w.x f6, t0
    srliw t0, t0, 16
    fmv.w.x f7, t0
.Lqscale_done:
    li t0, Q_SCALE_COL
    checked 7, 0, t0, zero

    li t0, 2
    wait_phase t0, zero            // qval ready in SMEM 0x0000
    li s0, 0

msa_mma_block:
    andi s3, s0, 1                 // p = blk & 1
    srli t2, s0, 1
    andi t2, t2, 1                 // par = (blk >> 1) & 1
    wait_phase s3, t2              // Key panel p ready in SMEM

    li t0, 2
    bltu s0, t0, .Lbank_free
    addi t1, s3, 6
    xori t2, t2, 1                 // ((blk - 2) >> 1) & 1
    wait_phase t1, t2              // TMEM D bank p and kscale(p) freed by Warp 1
.Lbank_free:
    neg t0, s3
    li t1, (KEY_BUF1 - KEY_BUF0)
    and s4, t0, t1
    li t1, KEY_BUF0
    add s4, s4, t1                 // s4 = KEY_BUF(p)
    slli s5, s3, 5
    addi s5, s5, KEY_SCALE0        // s5 = 272 + 32*p
    stage_kscales

    // Issue wg=0 tile 0 first to occupy the MMA queue while prefetching blk+1.
    slli t0, s3, 34                // d_rg = 2*p, d_col = 0
    li t1, (Q_SCALE_COL << 40)
    or a0, t0, t1
    slli a3, s5, 40
    li t1, ((2 << 18) | (2 << 16))
    or a3, a3, t1
    or a3, a3, s4
    li t2, ((1 << 40) + 256)
    li t3, ((8 << 40) + (1 << 21) + 1024)
    add a1, a0, t2
    add a4, a3, t3
    checked 0, 0, a0, a3           // wg 0, tile 0, z=0
    checked 0, 0, a1, a4           // wg 0, tile 0, z=1

    addi t0, s0, 1
    bgeu t0, s1, .Lwg0_rest
    beqz s0, .Lfetch_next
    xori t1, s3, 1
    addi t1, t1, 4                 // bar 4 + (p^1)
    addi t2, s0, -1
    srli t2, t2, 1
    andi t2, t2, 1
    wait_phase t1, t2              // blk-1 MMAs finished; KEY_BUF(p^1) is safe to overwrite
    addi t0, s0, 1
.Lfetch_next:
    fetch_keys
.Lwg0_rest:
    li t4, (32 << 24)
    li t5, ((4 << 40) + 2048)
    add a0, a0, t4
    add a1, a1, t4
    add a3, a3, t5
    add a4, a4, t5
    checked 0, 0, a0, a3           // wg 0, tile 1, z=0
    checked 0, 0, a1, a4           // wg 0, tile 1, z=1

    add a0, a0, t4
    add a1, a1, t4
    li t5, ((12 << 40) + 2048)
    add a3, a3, t5
    add a4, a4, t5
    checked 0, 0, a0, a3           // wg 0, tile 2, z=0
    checked 0, 0, a1, a4           // wg 0, tile 2, z=1

    add a0, a0, t4
    add a1, a1, t4
    li t5, ((4 << 40) + 2048)
    add a3, a3, t5
    add a4, a4, t5
    checked 0, 0, a0, a3           // wg 0, tile 3, z=0
    checked 0, 0, a1, a4           // wg 0, tile 3, z=1

    li t3, 1
    beq s6, t3, .Lmma_commit
    mma_warpgroup 1
    li t3, 2
    beq s6, t3, .Lmma_commit
    mma_warpgroup 2
    li t3, 3
    beq s6, t3, .Lmma_commit
    mma_warpgroup 3
.Lmma_commit:
    addi t1, s3, 4
    checked 1, 0, t1, zero         // MMA_COMMIT(4 + p)
    addi s0, s0, 1
    bne s0, s1, msa_mma_block

    checked 2, 0, zero, zero       // WAIT_MMA: drain final commits
    li t0, 8
    li t1, 1
    wait_phase t0, t1              // join Warp 1 after all b block ranks are fenced in SMEM

msa_topk:
    li t0, 15
    bleu s1, t0, .Lsmall_b

    // Exact 15-pass Top-15 selection per warpgroup from SMEM ranks [0x7000, 0xb000).
    slli gp, s6, 5                 // 32 * w
    andi t0, s2, 31                // 4 * lane
    li t1, (0x08000000 + SEL_SMEM)
    add tp, t1, t0                 // SEL_SMEM + 4*lane
    li t1, RANK_SMEM
    add sp, s2, t1                 // RANK_SMEM + 4*lane + 32*wg
    li s11, 0                      // wg = 0..s6-1
.Ltopk_wg:
    andi s3, s1, -4                // floor(b / 4) * 4 (>= 16)
    li s0, 0                       // pass k = 0..14
    mv a4, tp
.Ltopk_pass:
    li a0, 0                       // best_rank = 0 (strictly < every finite rank)
    li a1, 0                       // best_id = 0
    mv a2, sp                      // rank_ptr
    li a3, 0                       // blk = 0
.Lscan4:
    scan_step (0 * WG_STRIDE), a3
    addi t3, a3, 1
    scan_step (1 * WG_STRIDE), t3
    addi t3, a3, 2
    scan_step (2 * WG_STRIDE), t3
    addi t3, a3, 3
    scan_step (3 * WG_STRIDE), t3
    addi a2, a2, (4 * WG_STRIDE)
    addi a3, a3, 4
    bltu a3, s3, .Lscan4

    beq a3, s1, .Lscan_done
.Lscan1:
    scan_step 0, a3
    add a2, a2, gp
    addi a3, a3, 1
    bltu a3, s1, .Lscan1
.Lscan_done:
    sw a1, 0(a4)                   // sel[k] = best_id
    addi a4, a4, 32
    mul t0, a1, gp
    add t0, sp, t0
    sw zero, 0(t0)                 // clear rank[best_id] so it is not picked again
    addi s0, s0, 1
    li t0, 15
    bltu s0, t0, .Ltopk_pass

    // Load sel[0..14] into 15 registers, sort ascending via 59-comparator Batcher network,
    // and export sel[0..14] + forced_block (b) to EXP_SMEM + 512*wg + 64*lane.
    lwu a0,  (32 * 0)(tp)
    lwu a1,  (32 * 1)(tp)
    lwu a2,  (32 * 2)(tp)
    lwu a3,  (32 * 3)(tp)
    lwu a4,  (32 * 4)(tp)
    lwu a5,  (32 * 5)(tp)
    lwu a6,  (32 * 6)(tp)
    lwu a7,  (32 * 7)(tp)
    lwu s0,  (32 * 8)(tp)
    lwu s3,  (32 * 9)(tp)
    lwu s4,  (32 * 10)(tp)
    lwu s5,  (32 * 11)(tp)
    lwu s8,  (32 * 12)(tp)
    lwu s9,  (32 * 13)(tp)
    lwu s10, (32 * 14)(tp)

    cmp_swap a0, a1
    cmp_swap a2, a3
    cmp_swap a4, a5
    cmp_swap a6, a7
    cmp_swap s0, s3
    cmp_swap s4, s5
    cmp_swap s8, s9
    cmp_swap a0, a2
    cmp_swap a1, a3
    cmp_swap a4, a6
    cmp_swap a5, a7
    cmp_swap s0, s4
    cmp_swap s3, s5
    cmp_swap s8, s10
    cmp_swap a1, a2
    cmp_swap a5, a6
    cmp_swap s3, s4
    cmp_swap s9, s10
    cmp_swap a0, a4
    cmp_swap a1, a5
    cmp_swap a2, a6
    cmp_swap a3, a7
    cmp_swap s0, s8
    cmp_swap s3, s9
    cmp_swap s4, s10
    cmp_swap a2, a4
    cmp_swap a3, a5
    cmp_swap s4, s8
    cmp_swap s5, s9
    cmp_swap a1, a2
    cmp_swap a3, a4
    cmp_swap a5, a6
    cmp_swap s3, s4
    cmp_swap s5, s8
    cmp_swap s9, s10
    cmp_swap a0, s0
    cmp_swap a1, s3
    cmp_swap a2, s4
    cmp_swap a3, s5
    cmp_swap a4, s8
    cmp_swap a5, s9
    cmp_swap a6, s10
    cmp_swap a4, s0
    cmp_swap a5, s3
    cmp_swap a6, s4
    cmp_swap a7, s5
    cmp_swap a2, a4
    cmp_swap a3, a5
    cmp_swap a6, s0
    cmp_swap a7, s3
    cmp_swap s4, s8
    cmp_swap s5, s9
    cmp_swap a1, a2
    cmp_swap a3, a4
    cmp_swap a5, a6
    cmp_swap a7, s0
    cmp_swap s3, s4
    cmp_swap s5, s8
    cmp_swap s9, s10

    andi t0, s2, 31                // 4 * lane
    slli t0, t0, 4                 // 64 * lane
    slli t1, s11, 9                // 512 * wg
    add t0, t0, t1
    li t1, EXP_SMEM
    add t2, t1, t0
#if ROWS % 8
    // Each lane owns one output row. Only the final group can be partial.
    li t0, (W_GROUPS - 1)
    bne s11, t0, .Lstore_winners
    li t0, ((1 << (ROWS % 8)) - 1)
    csrw 0x00a, t0
.Lstore_winners:
#endif
    sw a0,   0(t2)
    sw a1,   4(t2)
    sw a2,   8(t2)
    sw a3,  12(t2)
    sw a4,  16(t2)
    sw a5,  20(t2)
    sw a6,  24(t2)
    sw a7,  28(t2)
    sw s0,  32(t2)
    sw s3,  36(t2)
    sw s4,  40(t2)
    sw s5,  44(t2)
    sw s8,  48(t2)
    sw s9,  52(t2)
    sw s10, 56(t2)
    sw s1,  60(t2)
#if ROWS % 8
    li t0, 255
    csrw 0x00a, t0
#endif

    addi sp, sp, 32
    addi s11, s11, 1
    bltu s11, s6, .Ltopk_wg
    j .Lfinish_ids

.Lsmall_b:
    // For b <= 15 the output is 0..b, then -1. Each lane writes columns
    // lane and lane+8 of the same live row, including the forced ID at b.
    andi t0, s2, 31                // 4 * lane
    li t1, EXP_SMEM
    add t2, t1, t0
    srli a0, t0, 2
    addi a1, a0, 8
    sltu t0, s1, a0
    neg t0, t0
    or a0, a0, t0
    sltu t0, s1, a1
    neg t0, t0
    or a1, a1, t0
    li t3, ROWS
.Lsmall_row:
    sw a0, 0(t2)
    sw a1, 32(t2)
    addi t2, t2, 64
    addi t3, t3, -1
    bnez t3, .Lsmall_row

.Lfinish_ids:
#if ROWS % 2
    andi t0, s2, 31
    slli t0, t0, 1                 // 8 * lane
    li t1, (EXP_SMEM + 64 * ROWS)
    add t0, t1, t0
    li t1, -1
    sd t1, 0(t0)                   // unused 64 B half of the final 128 B packet
#endif
    checked 6, 1, zero, zero       // FENCE.ASYNC.SMEM
msa_selected:
    mv ra, s7
    ret

// Warp 1 reducer: consumes TMEM D bank p for blk = 0..b-1, signals bar 6+p immediately
// after the final LD16 of blk, reduces 8-way maxima -> canonical unsigned rank (> 0),
// stores to SMEM 0x7000 + 32*(w*blk + wg) + 4*lane, fences SMEM, and signals bar 8.
msa_reducer:
    li t0, 8
.Lred_bar_valid:
    .insn r 0x5b, 3, 1, t1, t0, zero
    srliw t1, t1, 1                // PHASE_TEST returns UINT32_MAX until first BAR_INIT
    bnez t1, .Lred_bar_valid

    mv s1, a1                      // b (1..128)
    addi t0, a3, 7
    srli s6, t0, 3                 // W_GROUPS = (ROWS + 7) >> 3
    lui s7, 0x80000                // 0xffff_ffff_8000_0000 for key_from_raw
#if JOBS > CORES
    csrr s8, mhartid
#endif
.Lreduce_job:
    li t0, 8
    wait_phase t0, zero            // Warp 0 initialized this job's panel slots
    slli s2, a2, 2
    li t0, (0x08000000 + RANK_SMEM)
    add s2, s2, t0                 // running rank_ptr = 0x08007000 + 4*lane
    li s0, 0                       // blk = 0..b-1

msa_reduce_block:
    andi s3, s0, 1                 // p = blk & 1
    srli t2, s0, 1
    andi t2, t2, 1                 // par = (blk >> 1) & 1
    addi t0, s3, 4
    wait_phase t0, t2              // TMEM D bank p ready

    li a6, 0                       // wg = 0..s6-1
.Lred_wg:
    slli t0, s3, 1
    andi t1, a6, 1
    add t0, t0, t1                 // d_rg = 2*p + (wg & 1)
    slli t0, t0, 16
    srli t1, a6, 1
    slli t1, t1, 7                 // d_col_base = 128 * (wg >> 1)
    or a0, t0, t1

    checked 6, 0, a0, zero         // LD16 window 0 into f0..f15
    fmax.s f16, f0, f8
    fmax.s f17, f1, f9
    fmax.s f18, f2, f10
    fmax.s f19, f3, f11
    fmax.s f20, f4, f12
    fmax.s f21, f5, f13
    fmax.s f22, f6, f14
    fmax.s f23, f7, f15

    li a1, 7                       // windows 1..7
.Lred_win:
    addi a0, a0, 16
    checked 6, 0, a0, zero         // LD16 into f0..f15 (bnez t6 stalls until LD_DONE)
    li t0, 1
    bne a1, t0, .Lred_fold
    addi t1, a6, 1
    bne t1, s6, .Lred_fold
    addi t0, s3, 6
    expect t0, zero                // ARRIVE_EXPECT_TX(6+p, 0) right after last LD16 of blk
.Lred_fold:
    fmax.s f16, f16, f0
    fmax.s f17, f17, f1
    fmax.s f18, f18, f2
    fmax.s f19, f19, f3
    fmax.s f20, f20, f4
    fmax.s f21, f21, f5
    fmax.s f22, f22, f6
    fmax.s f23, f23, f7
    fmax.s f16, f16, f8
    fmax.s f17, f17, f9
    fmax.s f18, f18, f10
    fmax.s f19, f19, f11
    fmax.s f20, f20, f12
    fmax.s f21, f21, f13
    fmax.s f22, f22, f14
    fmax.s f23, f23, f15
    addi a1, a1, -1
    bnez a1, .Lred_win

    fmax.s f16, f16, f20
    fmax.s f17, f17, f21
    fmax.s f18, f18, f22
    fmax.s f19, f19, f23
    addi a6, a6, 1
    mv t5, s2
    addi s2, s2, 32
    fmax.s f16, f16, f18
    fmax.s f17, f17, f19
    fmax.s f16, f16, f17

    // Canonicalize -0.0 -> +0.0 and convert to monotonic unsigned rank (> 0).
    fmv.x.w t0, f16
    sraiw t1, t0, 31
    or t2, t1, s7
    xor t0, t0, t2
    subw t0, t0, t1
msa_rank_store:
    sw t0, 0(t5)
    bltu a6, s6, .Lred_wg

    addi s0, s0, 1
    bne s0, s1, msa_reduce_block

    checked 6, 1, zero, zero       // FENCE.ASYNC.SMEM before signaling bar 8
    li t0, 8
    expect t0, zero                // ARRIVE_EXPECT_TX(8, 0)
msa_reduce_done:
#if JOBS > CORES
    addi s8, s8, CORES
    li t0, JOBS
    bltu s8, t0, .Lreduce_job
#endif
    .word 0x00e0007b               // END_WARP

.Lreject:
    .word 0
    .size msa_producer, .-msa_producer
    .size msa_reducer, .-msa_reducer
