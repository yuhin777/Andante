// Warp 0 native MiniMax MSA (mode=0) producer for R in 1..32, b in 0..128.
// a0 = DDR descriptor pointer (job j), a1 = BLOCKS (b), a2 = lane (0..7), a3 = ROWS (R).
// Preserves ra; clobbers temporaries and s0..s11. Writes ascending Top-15 + forced block b
// to SMEM 0x0800e000 + 64*v (16 words per row).
    .section .text.msa_producer,"ax",@progbits
    .option norvc
    .globl msa_producer, msa_mma_block, msa_selected
    .type msa_producer, @function

    .equ KEY_BUF0, 0x2000
    .equ KEY_BUF1, 0x4800
    .equ KEY_BYTES, 0x2200        // 8192 B kval + 512 B kscale
    .equ Q_SCALE_COL, 256
    .equ KEY_SCALE0, 272
    .equ KEY_SCALE1, 304
    .equ RANK_SMEM, 0x7000
    .equ ID_SMEM, 0x7800
    .equ EXP_SMEM, 0x0800e000
    .equ BIND, (1 << 23)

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

    // Issue 8 M8N32K64 MMAs (4 Key tiles x 2 K64 halves) for warpgroup wg in 0..3.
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
    li t5, ((12 << 40) + 2048)     // sb_col +12 (276->288 or 308->320), b_offset +2048 (tile 1 -> 2)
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

msa_producer:
    mv s7, ra
    mv s1, a1                      // b (0..128)
    slli s2, a2, 2
    li t0, 0x08000000
    add s2, s2, t0                 // SMEM_BASE + 4*lane
    mv s8, a3                      // ROWS (1..32)
    addi t0, a3, 7
    srli s6, t0, 3                 // W_GROUPS = (ROWS + 7) >> 3
    beqz s1, .Lexport

    init_bar 0, 1
    init_bar 1, 1
    init_bar 2, 1
    init_bar 4, 1
    init_bar 5, 1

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

    // Start DXA of qval (slot 0 -> SMEM 0x0000, bar 2) and blk 0 keys (bar 0 -> SMEM 0x2000).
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
    li t0, 2
    wait_phase t0, zero            // qval ready in SMEM 0x0000
    li s0, 0

msa_mma_block:
    andi s3, s0, 1                 // p = blk & 1
    srli t2, s0, 1
    andi t2, t2, 1                 // par = (blk >> 1) & 1
    wait_phase s3, t2

    neg t0, s3
    li t1, (KEY_BUF1 - KEY_BUF0)
    and s4, t0, t1
    li t1, KEY_BUF0
    add s4, s4, t1                 // s4 = KEY_BUF(p)
    slli s5, s3, 5
    addi s5, s5, KEY_SCALE0        // s5 = 272 + 32*p
    stage_kscales

    // Issue all MMAs for block s0 into d_rg = 2*p + (wg&1), commit on bar 4+p.
    mma_warpgroup 0
    li t3, 1
    beq s6, t3, .Lmmad_done
    mma_warpgroup 1
    li t3, 2
    beq s6, t3, .Lmmad_done
    mma_warpgroup 2
    li t3, 3
    beq s6, t3, .Lmmad_done
    mma_warpgroup 3
.Lmmad_done:
    addi t1, s3, 4
    checked 1, 0, t1, zero

    bnez s0, .Loverlap_prev
    li t0, 1
    bgeu t0, s1, .Lloop_advance
    fetch_keys
    j .Lloop_advance

.Loverlap_prev:
    addi t0, s0, -1
    xori t1, s3, 1
    addi t1, t1, 4
    srli t2, t0, 1
    andi t2, t2, 1
    wait_phase t1, t2              // block s0-1 MMA finished; KEY_BUF(1-p) and D(s0-1) free!
    addi t0, s0, 1
    bgeu t0, s1, .Lreduce_only
    fetch_keys
.Lreduce_only:
    addi a4, s0, -1
    xori t0, s3, 1
    slli a5, t0, 1
    jal s9, .Lreduce_and_topk
.Lloop_advance:
    addi s0, s0, 1
    bne s0, s1, msa_mma_block

    // Drain final block (s1 - 1) and maintain Top-15.
    addi a4, s1, -1
    andi t0, a4, 1
    addi t1, t0, 4
    srli t2, a4, 1
    andi t2, t2, 1
    wait_phase t1, t2
    slli a5, t0, 1
    jal s9, .Lreduce_and_topk
    checked 2, 0, zero, zero

.Lexport:
    // Export min(15, b) ascending historical IDs + forced block b + 0xffffffff fill.
    li t3, 15
    bltu s1, t3, 1f
    mv s0, t3
    j 2f
1:  mv s0, s1                      // s0 = len = min(15, b)
2:  andi t0, s2, 31                // 4 * lane
    slli t0, t0, 4                 // 64 * lane
    li t1, EXP_SMEM
    add t6, t1, t0                 // exp_base + 64*lane
    li t2, ID_SMEM
    add t2, s2, t2                 // 0x08007800 + 4*lane
    li t4, -1
    li a6, 0                       // wg = 0
.Lexp_wg:
    mv a0, t6
    mv a1, t2
    li t5, 0                       // k = 0..15
.Lexp_word:
    bltu t5, s0, .Lexp_hist
    beq t5, s0, .Lexp_forced
    sw t4, 0(a0)
    j .Lexp_next_w
.Lexp_hist:
    lwu a3, 0(a1)
    sw a3, 0(a0)
    addi a1, a1, 32
    j .Lexp_next_w
.Lexp_forced:
    sw s1, 0(a0)
.Lexp_next_w:
    addi a0, a0, 4
    addi t5, t5, 1
    li t0, 16
    bne t5, t0, .Lexp_word
    addi t6, t6, 512
    addi t2, t2, 512
    addi a6, a6, 1
    bltu a6, s6, .Lexp_wg

    checked 6, 1, zero, zero       // FENCE.ASYNC.SMEM
msa_selected:
    mv ra, s7
    ret

// Reduce D(d_rg_base = a5, d_rg + (wg&1), cols 128*(wg>>1)..+127) via LD16 + fmax.s
// and update SMEM Top-15 [0x7000, 0x8000) for blk_id = a4. Preserves s0..s9, s1.
.Lreduce_and_topk:
    li a6, 0                       // wg = 0..s6-1
.Lwg_topk:
    slli t0, a6, 9                 // 512 * wg
    add s10, s2, t0
    li t1, RANK_SMEM
    add s10, s10, t1               // rank_ptr
    li t1, ID_SMEM
    add t1, t1, t0
    add s11, s2, t1                // id_ptr

    andi t0, a6, 1
    add t0, a5, t0                 // d_rg
    slli t0, t0, 16
    srli t1, a6, 1
    slli t1, t1, 7                 // d_col_base = 128 * (wg >> 1)
    or a0, t0, t1                  // LD16 start (rg<<16 | d_col_base)

    li t0, 0xff800000
    fmv.w.x f20, t0
    li a1, 8
.Lwin_max:
    checked 6, 0, a0, zero         // LD16 into f0..f15
    fmax.s f0,  f0,  f8
    fmax.s f1,  f1,  f9
    fmax.s f2,  f2,  f10
    fmax.s f3,  f3,  f11
    fmax.s f4,  f4,  f12
    fmax.s f5,  f5,  f13
    fmax.s f6,  f6,  f14
    fmax.s f7,  f7,  f15
    fmax.s f0,  f0,  f4
    fmax.s f1,  f1,  f5
    fmax.s f2,  f2,  f6
    fmax.s f3,  f3,  f7
    fmax.s f0,  f0,  f2
    fmax.s f1,  f1,  f3
    fmax.s f0,  f0,  f1
    fmax.s f20, f20, f0
    addi a0, a0, 16
    addi a1, a1, -1
    bnez a1, .Lwin_max

    // Canonicalize -0.0 -> +0.0 and convert to unsigned 32-bit monotonic rank in t0.
    fmv.x.w t0, f20
    slli t2, t0, 32
    srli t2, t2, 32
    li t1, 1
    slli t1, t1, 31                // 0x0000000080000000
    xor t3, t2, t1
    seqz t3, t3
    addi t3, t3, -1                // 0 if -0.0f, -1 otherwise
    and t0, t0, t3                 // sign-extended canon
    srai t4, t0, 63                // 0 if >=0, -1 if <0
    or t5, t1, t4
    xor t0, t0, t5                 // unsigned 32-bit rank

    li t1, 15
    bgeu a4, t1, .Ltopk_full
    slli t1, a4, 5
    add t2, s10, t1
    sw t0, 0(t2)
    add t2, s11, t1
    sw a4, 0(t2)
    j .Ltopk_next_wg

.Ltopk_full:
    // Scan k=0..14 with take_worst = (rank[k] <= worst_rank) -> largest tied ID dropped.
    lwu t3, 0(s10)                 // worst_rank
    li a7, 0                       // worst_idx
    .irp k,1,2,3,4,5,6,7,8,9,10,11,12,13,14
    lwu t1, (32*\k)(s10)
    sltu t2, t3, t1                // 1 iff worst_rank < rank[k]
    xori t2, t2, 1                 // 1 iff rank[k] <= worst_rank
    neg t4, t2
    and t5, t1, t4
    not t6, t4
    and t3, t3, t6
    or t3, t3, t5
    li t5, \k
    and t5, t5, t4
    and a7, a7, t6
    or a7, a7, t5
    .endr

    // Strict >: accept iff worst_rank < new_rank (smaller block ID wins ties).
    sltu t5, t3, t0                // accept (0 or 1)
    li t1, 15
    neg t2, t5                     // -1 if accept, 0 if reject
    and a7, a7, t2
    not t6, t2
    and t1, t1, t6
    or a7, a7, t1                  // eff_worst = accept ? worst_idx : 15

    lwu t4, 0(s10)
    lwu a1, 0(s11)
    .irp k,0,1,2,3,4,5,6,7,8,9,10,11,12,13
    lwu t5, (32*(\k+1))(s10)
    lwu a2, (32*(\k+1))(s11)
    li t1, \k
    sltu t1, t1, a7                // 1 if keep (k < eff_worst)
    addi t1, t1, -1                // -1 if shift (k >= eff_worst), 0 if keep
    and t3, t5, t1
    not t6, t1
    and a3, t4, t6
    or t3, t3, a3
    sw t3, (32*\k)(s10)
    and t3, a2, t1
    and a3, a1, t6
    or t3, t3, a3
    sw t3, (32*\k)(s11)
    mv t4, t5
    mv a1, a2
    .endr
    // t2 is -1 if accept, 0 if reject.
    not t6, t2
    and t3, t0, t2
    and a3, t4, t6
    or t3, t3, a3
    sw t3, (32*14)(s10)
    and t3, a4, t2
    and a3, a1, t6
    or t3, t3, a3
    sw t3, (32*14)(s11)

.Ltopk_next_wg:
    addi a6, a6, 1
    bltu a6, s6, .Lwg_topk
    jr s9

.Lreject:
    .word 0
    .size msa_producer, .-msa_producer
