// Two cores, alternating two-row tiles. Requires the proposed 01 capability.
// IMAGE_BASE points to this request's 128-byte descriptors in DDR.
#ifndef SCAN_ROWS
#define SCAN_ROWS 4
#endif
#ifndef IMAGE_BASE
#error Define IMAGE_BASE from the chosen request in plan.json
#endif
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start
_start:
    .word 0x00c0007b                    // START_WARP, one warp
    csrr t0, mhartid                    // uniform tile ordinal
.Ldescriptor:
    .insn r 0x33, 0, 0x60, t1, zero, zero
    slli t1, t1, 3                     // lane byte offset
    li t2, IMAGE_BASE
    slli t3, t0, 7
    add t2, t2, t3
    add t2, t2, t1
    ld t4, 0(t2)
    ld t5, 64(t2)
    li t3, 0x0800ff80
    add t2, t3, t1
    sd t4, 0(t2)
    sd t5, 64(t2)
    .insn r 0x5b, 6, 1, t6, zero, zero // FENCE.ASYNC.SMEM
    bnez t6, .Lclose
    li t1, 1
.globl submit
submit:
    .insn r 0x5b, 1, 3, t6, t3, t0     // AIDX_TRY_SUBMIT
    beq t6, t1, submit                 // retry BUSY without rewriting the row
#if SCAN_ROWS > 4
    bnez t6, .Lclose
    addi t0, t0, 2
    li t1, (SCAN_ROWS/2)
    bltu t0, t1, .Ldescriptor
#endif
.Lclose:
    // On rejection the missing tile must fail the cluster join.
    .word 0x00e0007b                    // END_WARP
    j done

.section .text.done,"ax",@progbits
.globl done
done:
    j done
