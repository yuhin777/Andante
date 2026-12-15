// Warp 0 owns every other row. In the mixed launch warp 1 independently
// submits B to the private scorer while warp 0 consumes the joined A.
#include "layout.h"
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start
.equ row_word, 0x0800ff00
.equ ddr, (DDR_BASE + REQUEST*REQUEST_BYTES)
.macro lane reg
    .insn r 0x33, 0, 0x60, \reg, zero, zero
.endm
.macro init slot, count
    li t0, \slot
    li t1, \count
    .insn r 0x5b, 0, 1, t6, t0, t1
    bnez t6, .Lreject
.endm
.macro checked fn3, fn7, x, y
    .insn r 0x5b, \fn3, \fn7, t6, \x, \y
    bnez t6, .Lreject
.endm
.macro save_row
    li t0, row_word
    li t1, 1
    csrw 0x00a, t1
    sw s11, 0(t0)
    li t1, 255
    csrw 0x00a, t1
.endm
.macro row_args
    li t0, row_word
    lw s11, 0(t0)
#ifdef PROFILE_ERNIE
    li a1, (HISTORY - SUFFIX_ROWS + 1 - 128)
#else
    li a1, (HISTORY - SUFFIX_ROWS + 1)
#endif
    add a1, a1, s11
#if INDEX_TOPK == 512
    srli a1, a1, 2
#endif
    lane a2
    slli t0, s11, SCORE_LOG2
    li a0, (ddr + SCORES)
    add a0, a0, t0
.endm
_start:
    csrr s11, mhartid
#if NATIVE
.Lnext:
    li t0, (WORKERS + 1)
    .word 0x00c2807b
#if WORKERS
    csrr s10, 0x00e
    bnez s10, .Lhelper
#endif
.globl csa_native
csa_native:
    save_row
    checked 6, 1, zero, zero
    init 0, 1
    init 1, 1
    init 2, 1
    init 4, 1
    init 5, 1
#if WORKERS
    init 6, WORKERS
    init 7, WORKERS
    init 12, WORKERS
#endif
    row_args
    call csa_producer
.globl csa_producer_done
csa_producer_done:
#if WORKERS
    li t0, 12
    .insn r 0x5b, 4, 1, t6, t0, zero
    addi t6, t6, -1
    bnez t6, .Lreject
#endif
.globl csa_scores_ready
csa_scores_ready:
    row_args
    li a3, LIST
#if INDEX_TOPK == 2048
    // The full 8 KiB ID list overwrites row_word. Top-k uses no FPRs.
    fmv.w.x f31, s11
#endif
    call csa_topk
    checked 6, 1, zero, zero
.globl csa_selected
csa_selected:
#if INDEX_TOPK == 2048
    fmv.x.w s11, f31
#else
    li t0, row_word
    lw s11, 0(t0)
#endif
#else
#if MIXED
    li t0, 2
    .word 0x00c2807b
    csrr t1, 0x00e
    bnez t1, .Lissuer
#else
    .word 0x00c0007b
#endif
.Lnext:
.globl csa_reload
csa_reload:
    save_row
    li t0, (ddr + INDEX_IDS)
    li t1, ((SUFFIX_ROWS*32 << 16) | (16 << 6) | 6)
    checked 4, 0, t0, t1
    li t0, ((6 << 16) | 0xe000)
    slli t1, s11, 11
    checked 5, 0, t0, t1
    checked 5, 1, zero, zero
#endif
#if !INDEX_ONLY
#if HEAD_BATCHES > 1
    li a4, 0
.Lbatch:
#endif
    li a0, LIST
    mv a1, s11
    lane a2
    li a3, ddr
    call csa_attention
    bnez a0, .Lreject
#if HEAD_BATCHES > 1
    // csa_attention returns the next batch in a4. Keep the same ID list.
    li t0, HEAD_BATCHES
    li t1, row_word
    lw s11, 0(t1)
    bltu a4, t0, .Lbatch
#endif
#endif
.globl csa_row_done
csa_row_done:
#if INDEX_TOPK == 512
    li t0, row_word
    lw s11, 0(t0)
#endif
    addi s11, s11, 2
    li t0, SUFFIX_ROWS
#if NATIVE
    .word 0x00e0007b
#endif
    bltu s11, t0, .Lnext
#if !NATIVE
    .word 0x00e0007b
#endif
    j done
#if WORKERS
.Lhelper:
    // Slot 12 is initialized last and has no arrivals at this point.
    li t0, 12
.Lpoll:
    .insn r 0x5b, 3, 1, t1, t0, zero
    bnez t1, .Lpoll
    row_args
    srli a3, s10, 3
    addi a3, a3, -1
    j csa_worker
#endif
#if MIXED
.Lissuer:
    csrr t0, mhartid
.Ldescriptor:
    lane t1
    slli t1, t1, 3
    li t2, (DDR_BASE + REQUEST_BYTES)
    slli t3, t0, 7
    add t2, t2, t3
    add t2, t2, t1
    ld t4, 0(t2)
    ld t5, 64(t2)
    li t3, 0x0800ff80
    add t2, t3, t1
    sd t4, 0(t2)
    sd t5, 64(t2)
    checked 6, 1, zero, zero
    li t1, 1
.globl submit
submit:
    .insn r 0x5b, 1, 3, t6, t3, t0
    beq t6, t1, submit
    bnez t6, .Lreject
#if SUFFIX_ROWS > 4
    addi t0, t0, 2
    li t1, (SUFFIX_ROWS/2)
    bltu t0, t1, .Ldescriptor
#endif
    .word 0x00e0007b
    j done
#endif
.Lreject:
    .word 0
.section .text.done,"ax",@progbits
.globl done
done:
    j done
