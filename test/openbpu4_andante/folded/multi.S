// Stress admission across two CTAs per hart. Empty tiles still export real
// padding. The first active writer per core must drain before exclusive AMO.
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start
_start:
    csrr s0, mhartid
    .insn r 0x33, 0, 0x60, s1, zero, zero
    slli s1, s1, 3
    li s2, 0x0800ff80
    li s3, 256
    li s4, 1
.Lcta:
    .word 0x00c0007b
    add t0, s2, s1
    sd zero, 0(t0)
    sd zero, 64(t0)
    li t1, 0xa00000000
    li t2, 1
    csrw 0x00a, t2
    sd t1, 24(s2)                   // two rows, H64
    li t2, 255
    csrw 0x00a, t2
.Ltile:
    slli t0, s0, 12
    li t1, 0x100140000
    add t1, t1, t0
    li t2, 1
    csrw 0x00a, t2
    sd t1, 16(s2)
    li t2, 255
    csrw 0x00a, t2
    .insn r 0x5b, 6, 1, t6, zero, zero
    bnez t6, .Lfail
    li t0, 2
    bgeu s0, t0, .Ltry
    // No native global stores before submitting the first tile. Each
    // hart uses its own line, disjoint from all ID and AMO addresses.
    slli s6, s0, 6
    li t1, 0x100800080
    add s6, s6, t1
    add s6, s6, s1
    lr.d s7, (s6)
.Ltry:
    .insn r 0x5b, 1, 3, t6, s2, s0
    beq t6, s4, .Ltry
    bnez t6, .Lfail
    li t0, 2
    bgeu s0, t0, .Lnext
    // Global SC waits for the active writers. Their accepted ID stores
    // conservatively invalidate all global reservations on both cores.
    sc.d t1, s4, (s6)
    bne t1, s4, .Lfail
    li t0, 0x100800000
    add t0, t0, s1
    amoadd.d t1, s4, (t0)
.Lnext:
    addi s0, s0, 2
    bltu s0, s3, .Ltile
    li t0, 512
    bne s3, t0, .Lclose
    // Sentinel and wrapped ordinal must both reject.
    .insn r 0x5b, 1, 3, t6, s2, s0
    addiw t6, t6, 1
    bnez t6, .Lfail
    .insn r 0x5b, 1, 3, t6, s2, zero
    addiw t6, t6, 1
    bnez t6, .Lfail
.Lclose:
    .word 0x00e0007b
    addi s3, s3, 256
    li t0, 512
    bleu s3, t0, .Lcta
    j done
.Lfail:
    .word 0
.section .text.done,"ax",@progbits
.globl done
done:
    j done
