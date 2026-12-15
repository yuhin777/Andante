// Two work warps per core after the Native worker join or Folded launch.
// The third warp in a mixed launch submits B while the others consume A.
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start, done, csa_row_done, v2_issuer_entry
.equ row_word, 0x0800ff00
.equ ddr, (DDR_BASE + REQUEST*REQUEST_BYTES)

.macro lane reg
    .insn r 0x33, 0, 0x60, \reg, zero, zero
.endm
.macro checked f3, f7, x, y
    .insn r 0x5b, \f3, \f7, t6, \x, \y
    bnez t6, .Lreject
.endm
.macro init slot, count
    li t0, \slot
    li t1, \count
    checked 0, 1, t0, t1
.endm
.macro row_args
    li t0, row_word
    lw s11, 0(t0)
    li a1, (HISTORY - SUFFIX_ROWS + 1)
    add a1, a1, s11
    lane a2
    slli t0, s11, SCORE_LOG2
    li a0, (ddr + SCORES)
    add a0, a0, t0
.endm

_start:
    csrr s11, mhartid
#if NATIVE
.Lnext:
#endif
    li t0, (2 + NATIVE + MIXED)
    .word 0x00c2807b
    csrr s10, 0x00e
    bnez s10, .Lhelper
#if NATIVE
.globl csa_native, csa_producer_done, csa_scores_ready, csa_selected
csa_native:
    li t0, row_word
    li t1, 1
    csrw 0x00a, t1
    sw s11, 0(t0)
    li t1, 255
    csrw 0x00a, t1
    checked 6, 1, zero, zero
    .irp slot,0,1,2,4,5
    init \slot, 1
    .endr
    init 6, WORKERS
    init 7, WORKERS
#endif
    .irp slot,3,8,9,11,14
    init \slot, 1
    .endr
#if NATIVE
    init 12, WORKERS
    row_args
    call csa_producer
csa_producer_done:
    li t0, 12
    .insn r 0x5b, 4, 1, t6, t0, zero
    addi t6, t6, -1
    bnez t6, .Lreject
csa_scores_ready:
    row_args
    // The selector overwrites row_word. It does not touch the FPRs.
    fmv.w.x f31, s11
    li a3, LIST
    call csa_topk
    checked 6, 1, zero, zero
csa_selected:
    fmv.x.w s11, f31
    // Move the overlapping 8 KiB list down by 2 KiB in ascending order.
    // Keep the Native probe at the fenced original destination.
    lane t0
    slli t0, t0, 3
    li t1, LIST
    add t1, t1, t0
    li t2, 128
.Lmove:
    ld t3, 0(t1)
    sd t3, -2048(t1)
    addi t1, t1, 64
    addi t2, t2, -1
    bnez t2, .Lmove
    checked 6, 1, zero, zero
#else
    init 12, 1
    li t0, (ddr + INDEX_IDS)
    li t1, ((SUFFIX_ROWS*128 << 16) | (64 << 6) | 6)
    checked 4, 0, t0, t1
.globl csa_reload
.Lnext:
csa_reload:
    li t0, ((6 << 16) | (LIVE_LIST & 65535))
    slli t1, s11, 13
    checked 5, 0, t0, t1
    checked 5, 1, zero, zero
#endif
    li a0, ddr
    mv a1, s11
    lane a2
    call csa_attention
csa_row_done:
    addi s11, s1, 2
    li t0, SUFFIX_ROWS
#if NATIVE
    .word 0x00e0007b
#endif
    bltu s11, t0, .Lnext
#if !NATIVE
    .word 0x00e0007b
#endif
    j done

.Lhelper:
    li t0, 12
    li t2, 0xffffffff
.Lpoll:
    .insn r 0x5b, 3, 1, t1, t0, zero
    beq t1, t2, .Lpoll
    bnez t1, .Lreject
#if NATIVE
    row_args
    srli a3, s10, 3
    addi a3, a3, -1
    j csa_worker
.globl csa_worker_ready
csa_worker_ready:
    csrr t0, 0x00e
    li t1, 8
    bne t0, t1, .Lexit
v2_issuer_entry:
    li a0, (INDEX_TOPK/32)
#else
#if MIXED
    li t0, 16
    beq s10, t0, .Lsubmit
#endif
v2_issuer_entry:
    li a0, ((INDEX_TOPK/32) * (SUFFIX_ROWS/2))
#endif
    j csa_issuer
#if MIXED
.Lsubmit:
    csrr t0, mhartid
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
#endif
.Lexit:
    .word 0x00e0007b
.Lreject:
    .word 0
.section .text.done,"ax",@progbits
done:
    j done
