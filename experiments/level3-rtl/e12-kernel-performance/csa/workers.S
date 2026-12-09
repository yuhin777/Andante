// Reader and reduction workers share two 16 KiB rings. Phase zero means
// "wait for the first completion". Reuse requires the preceding generation.
#if REDUCE_WARPS != 1 && REDUCE_WARPS != 2 && REDUCE_WARPS != 4
#error REDUCE_WARPS must divide four 16-Key packets
#endif
.option norvc
.option norelax
.section .text.workers,"ax",@progbits

.macro wait_slot base, phase
    addi t0, s1, \base
    .insn r 0x5b, 4, 1, t6, t0, \phase
    addi t6, t6, -1
    bnez t6, .Lerror
.endm
.macro arrive base
    addi t0, s1, \base
    .insn r 0x5b, 2, 1, t6, t0, zero
    srli t6, t6, 1
    bnez t6, .Lerror
.endm
.macro block
    andi s1, s0, 1
    srli s2, s0, 1
    andi s2, s2, 1
    slli s3, s1, 14
    add s3, s3, s4
.endm
#if !DIRECT
.globl csa_reader, csa_read_block, csa_reader_done
csa_reader:
    li s0, 0
    li s4, 0x08004000
    slli t0, a2, 2
    add s4, s4, t0
.Lread_next:
    block
    wait_slot 4, s2
#if !SERIAL_PIPE
    li t1, 2
    bltu s0, t1, csa_read_block
    xori t1, s2, 1
    wait_slot 10, t1
#endif
csa_read_block:
    slli a3, s1, 7
    li s5, 0
.Lread_group:
    andi t2, s5, 3
    slli t2, t2, 16
    andi t3, s5, 4
    slli t3, t3, 4
    or t2, t2, t3
    or t2, t2, a3
    li t4, 4
.Lwindow:
    .insn r 0x5b, 6, 0, t6, t2, zero
    bnez t6, .Lerror
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fsw f\i, (32*\i)(s3)
    .endr
    addi s3, s3, 512
    addi t2, t2, 16
    addi t4, t4, -1
    bnez t4, .Lwindow
    addi s5, s5, 1
    li t1, 8
    bne s5, t1, .Lread_group
    .insn r 0x5b, 6, 1, t6, zero, zero
    bnez t6, .Lerror
    arrive 8
#if SERIAL_PIPE
    wait_slot 10, s2
#endif
    arrive 6
    addi s0, s0, 1
    bne s0, a1, .Lread_next
csa_reader_done:
    j .Lexit

// Each half warp computes four fused pairs for one Key. Eight independent
// vectors cover sixteen Keys before advancing to the next packet.
.macro fold delta
    .irp i,0,1,2,3,4,5,6,7
    fmv.x.w t0, f\i
    .insn r 0x5b, 2, 2, t0, t0, \delta
    fmv.w.x f1\i, t0
    .endr
    .irp i,0,1,2,3,4,5,6,7
    fadd.s f\i, f\i, f1\i, rne
    .endr
.endm
.globl csa_reduce, csa_reduce_block, csa_reduce_done
csa_reduce:
    li s0, 0
    li s4, 0x08004000
    li t0, (64/REDUCE_WARPS)
    mul t0, a3, t0
    srli t1, a2, 2
    add t0, t0, t1
    slli t1, t0, 2
    add a0, a0, t1
    slli t1, t0, 5
    add s4, s4, t1
    andi t1, a2, 3
    slli t1, t1, 3
    add s4, s4, t1
    li s5, 0x08001100
    add s5, s5, t1
    li s6, 0x40c1
    li s7, 0x40c2
    li s8, 17
    li s9, 255
    li s10, 2048
    fmv.w.x f31, zero
.Lreduce_next:
    block
    wait_slot 8, s2
csa_reduce_block:
    li a4, (4/REDUCE_WARPS)
    mv a5, a0
.Lpacket:
    mv t1, s3
    mv t2, s5
    li t3, 8
    .irp i,0,1,2,3,4,5,6,7
    fmv.w.x f\i, zero
    .endr
.Lgroup:
    flw f28, 0(t2)
    flw f29, 4(t2)
    .irp i,0,1,2,3,4,5,6,7
    flw f2\i, (64*\i+4)(t1)
    flw f1\i, (64*\i)(t1)
    .endr
    .irp i,0,1,2,3,4,5,6,7
    fmax.s f2\i, f2\i, f31
    .endr
    .irp i,0,1,2,3,4,5,6,7
    fmax.s f1\i, f1\i, f31
    .endr
    .irp i,0,1,2,3,4,5,6,7
    fmul.s f2\i, f2\i, f29, rne
    .endr
    .irp i,0,1,2,3,4,5,6,7
    fmadd.s f1\i, f1\i, f28, f2\i, rne
    .endr
    add t1, t1, s10
    addi t2, t2, 32
    .irp i,0,1,2,3,4,5,6,7
    fadd.s f\i, f\i, f1\i, rne
    .endr
    addi t3, t3, -1
    bnez t3, .Lgroup
    fold s6
    fold s7
    csrw 0x00a, s8
    .irp i,0,1,2,3,4,5,6,7
    fsw f\i, (8*\i)(a5)
    .endr
    csrw 0x00a, s9
    addi a5, a5, 64
    addi s3, s3, 512
    addi a4, a4, -1
    bnez a4, .Lpacket
    arrive 10
    addi a0, a0, 256
    addi s0, s0, 1
    bne s0, a1, .Lreduce_next
#else
#include "direct.S"
#endif
csa_reduce_done:
    .insn r 0x5b, 7, 1, t6, zero, zero
    bnez t6, .Lerror
.Lexit:
    li s1, 0
    arrive 12
    .word 0x00e0007b
.Lerror:
    .word 0
