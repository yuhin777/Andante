// One issuer per hart. Even the idle hart participates in the launch join.
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start
_start:
    .word 0x00c0007b                  // START_WARP, one warp
    csrr s0, mhartid
    .insn r 0x33, 0, 0x60, s1, zero, zero
    slli s1, s1, 3
    li s2, 0x0800ff80
    li s3, TILES
    li s4, 1
.Lnext:
    bgeu s0, s3, .Lend
    li t0, 0x100000000
    slli t1, s0, 7
    add t0, t0, t1
    add t0, t0, s1
    ld t1, 0(t0)
    ld t2, 64(t0)
    add t0, s2, s1
    sd t1, 0(t0)
    sd t2, 64(t0)
    .insn r 0x5b, 6, 1, t6, zero, zero // FENCE.ASYNC.SMEM
    bnez t6, .Lend
.Ltry:
    .insn r 0x5b, 1, 3, t6, s2, s0     // AIDX_TRY_SUBMIT
    beq t6, s4, .Ltry
    bnez t6, .Lend                    // missing ordinal must fault at join
    addi s0, s0, 2
    j .Lnext
.Lend:
    .word 0x00e0007b                  // END_WARP
    j done
.section .text.done,"ax",@progbits
.globl done
done:
    j done
