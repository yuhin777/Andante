    .section .text
    .globl _start

    // One 64-byte line per observation, one 64-bit word per lane.
    .macro record field, reg
    sd \reg, (64 * \field)(s6)
    .endm

    .macro command field, f7, f3, lhs=x0, rhs=x0
    .insn r 0x5b, \f3, \f7, t6, \lhs, \rhs
    record \field, t6
    .endm

    .macro identify
    csrr s0, mhartid
    .insn r 0x33, 0, 0x60, s1, x0, x0
    csrr s2, 0x00e
    li s3, 0x100000000
    addi s4, s0, 1
    slli s4, s4, 16
    add s4, s4, s3               // Core-private 64 KiB output region.
    slli s5, s1, 3
    add s5, s5, s4               // This lane's word in line zero.
    .endm

_start:
    li t0, 8
    .insn i 0x7b, 0, x0, t0, 12  // START_WARP(8)
    identify
    slli s6, s2, 8               // 2 KiB per warp.
    add s6, s6, s5
    csrr t0, 0x00a
    record 0, t0
    record 1, s0
    record 2, s1
    record 3, s2

    // Use a negative word to distinguish zero extension from sign extension.
    li s7, -2048
    add s7, s7, s2
    add s7, s7, s1
    li t0, (4 << 12) | (7 << 6) | 1
    .insn r 0x5b, 0, 2, t1, s7, t0     // UP in groups of four.
    record 4, t1
    .insn r 0x5b, 1, 2, t1, s7, t0     // DOWN in groups of four.
    record 5, t1
    li t0, (7 << 6) | 7
    mv t1, s7
    .insn r 0x5b, 2, 2, t1, t1, t0     // In-place BFLY.
    record 6, t1
    xor t0, t0, s1
    .insn r 0x5b, 3, 2, t1, s7, t0     // Per-lane IDX.
    record 7, t1

    li t0, 0x5b
    li t1, -1
    li t2, (7 << 6) | 1
    li t3, 3
    li t4, 1
    li s8, 255
    csrw 0x00a, t0
    .insn r 0x5b, 2, 2, t1, s7, t2     // Some active sources are masked.
    record 8, s7
    .insn r 0x5b, 0, 1, t5, t3, t4     // Rejected BAR_INIT.
    csrw 0x00a, s8
    record 9, t1
    record 10, t5
    command 11, 1, 4, t3                 // Slot 3 must still be invalid.

    addi t0, s1, 1
    li t1, -101
    div t2, t1, t0
    record 12, t2
    li t1, 2
    fcvt.d.w f0, t0
    fcvt.d.w f1, t1
    fdiv.d f2, f0, f1
    fcvt.s.w f3, t0
    fcvt.s.w f4, t1
    fmadd.s f5, f3, f4, f4
    csrw 0x00a, x0
    addi t0, t0, 32
    fadd.d f2, f2, f1
    .insn r 0x5b, 3, 2, t0, s7, t1
    record 13, s7
    .insn r 0x5b, 2, 0, t2, x0, x0    // Rejected WAIT_MMA, even with mask zero.
    csrw 0x00a, s8
    record 14, t0
    fsd f2, (64 * 15)(s6)
    fsd f5, (64 * 16)(s6)
    record 17, t2
    command 18, 1, 0, s1, t1             // Nonuniform BAR_INIT.

    // A peer can reach this slot before initialization. Only a rejected
    // arrival may retry. An accepted arrival always observes phase zero.
    li t0, 2
    bnez s2, arrive
    li t1, 8
    command 19, 1, 0, t0, t1
arrive:
    .insn r 0x5b, 2, 1, t1, t0, x0
    bnez t1, arrive
    record 20, t1
    command 21, 1, 4, t0
    bnez s2, finish

    li s6, 0x4000
    add s6, s6, s5
    li t0, 0x5800
    add t0, t0, s4
    addi t1, s1, 1
    amoadd.d t2, t1, (t0)
    record 0, t2

    // Transfer A rows and B columns into SMEM [0,512) through slot 0.
    slli t0, s0, 9
    add t0, t0, s3
    li t1, (8 << 16) | (4 << 6) | (1 << 3)
    command 1, 0, 4, t0, t1
    li t0, 1
    command 2, 1, 0, x0, t0
    command 3, 1, 0, t0, t0
    li t1, 512
    command 4, 1, 2, x0, t1
    li t1, (1 << 23)
    .insn r 0x5b, 5, 0, a0, t1, x0
    .insn r 0x5b, 4, 1, a1, x0, x0
    record 5, a0
    record 6, a1
    command 7, 1, 5

    // Swap the first packed A pair so a missing SMEM store changes D.
    slli t1, s1, 5
    li t2, 0x08000000
    add t1, t1, t2
    lwu t2, 0(t1)
    record 8, t2
    srli t3, t2, 16
    slli t4, t2, 16
    or t3, t3, t4
    sw t3, 0(t1)
    command 9, 1, 6
    li t1, 256
    .insn r 0x5b, 0, 0, a0, x0, t1     // BF16 M8N8K16, overwrite.
    .insn r 0x5b, 1, 0, a1, t0, x0     // Commit to slot 1.
    .insn r 0x5b, 4, 1, a2, t0, x0
    record 10, a0
    record 11, a1
    record 12, a2
    command 13, 0, 2
    .irp col,0,1,2,3,4,5,6,7
    li t1, \col
    command (14+\col), 0, 3, t1
    .endr

    // Load eight results and eight invalid cells. Copy the whole window to
    // a different row group at an unaligned base, then read it back.
    li s6, 0x4800
    add s6, s6, s5
    li t0, 0x30001
    .insn r 0x5b, 6, 0, a0, x0, x0
    .insn r 0x5b, 7, 0, a1, t0, x0
    .irp col,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fsd f\col, (64 * \col)(s6)
    .endr
    record 16, a0
    record 17, a1
    .irp col,0,1,2,3,4,5,6,7
    addi t1, t0, \col
    command (18+\col), 0, 3, t1
    .endr
finish:
    .insn r 0x5b, 7, 1, x0, x0, x0     // FENCE.GMEM
    .insn i 0x7b, 0, x0, x0, 14         // END_WARP

    li t0, 1
    csrw 0x00a, t0
    .insn i 0x7b, 0, x0, t0, 12         // START_WARP(1) restores all lanes.
    identify
    li s6, 0x5000
    add s6, s6, s5
    csrr t0, 0x00a
    record 0, t0
    record 1, s2
    command 2, 0, 3                      // TMEM must be invalid.
    command 3, 1, 4                      // Barrier 0 must be invalid.
    command 4, 0, 5                      // Descriptor 0 must be invalid.
    li t0, 1
    command 5, 1, 0, x0, t0
    command 6, 1, 2
    command 7, 1, 4
    .insn r 0x5b, 7, 1, x0, x0, x0
    .insn i 0x7b, 0, x0, x0, 14
    j done
    .org 0x4000
done:
    j done
