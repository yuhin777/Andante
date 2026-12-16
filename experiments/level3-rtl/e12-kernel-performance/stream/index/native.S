// Index only. Probe the fenced local list, then publish it to the same DDR
// output region as the Folded engine and drain every response.
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start, done, csa_native, csa_producer_done, csa_scores_ready
.globl csa_selected, csa_worker_ready
.equ row_word, 0x0800ff00
.equ ddr, (DDR_BASE + REQUEST*REQUEST_BYTES)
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
#if INDEX_TOPK == 512
    srli a1, a1, 2
#elif REMOTE_ONLY
    addi a1, a1, -128
#endif
    .insn r 0x33, 0, 0x60, a2, zero, zero
#if CSA_SMEM_SCORES
    li a0, (0x08000000 + LOCAL_SCORE_OFFSET)
#else
    slli t0, s11, SCORE_LOG2
    li a0, (ddr + SCORES)
    add a0, a0, t0
#endif
.endm

_start:
    csrr s11, mhartid
.Lnext:
    li t0, (1 + WORKERS)
    .word 0x00c2807b
    csrr s10, 0x00e
    bnez s10, .Lhelper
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
    // The Top-2048 list covers row_word. The selector uses only GPRs.
    fmv.w.x f31, s11
    li a3, LIST
    call csa_topk
    checked 6, 1, zero, zero
csa_selected:
    fmv.x.w s11, f31
    li s0, LIST
    li s1, (ddr + INDEX_IDS)
#if INDEX_TOPK == 512
    slli t1, s11, 11
#else
    slli t1, s11, 13
#endif
    add s1, s1, t1
    .insn r 0x33, 0, 0x60, a2, zero, zero
    slli a2, a2, 3
    add s0, s0, a2
    add s1, s1, a2
    li s2, (INDEX_TOPK/512)
.Lstore:
    // One aligned full DDR line per eight-lane store.
    .irp off,0,512,1024,1536
    ld a0, (\off + 0)(s0)
    ld a1, (\off + 64)(s0)
    ld a2, (\off + 128)(s0)
    ld a3, (\off + 192)(s0)
    ld a4, (\off + 256)(s0)
    ld a5, (\off + 320)(s0)
    ld a6, (\off + 384)(s0)
    ld a7, (\off + 448)(s0)
    sd a0, (\off + 0)(s1)
    sd a1, (\off + 64)(s1)
    sd a2, (\off + 128)(s1)
    sd a3, (\off + 192)(s1)
    sd a4, (\off + 256)(s1)
    sd a5, (\off + 320)(s1)
    sd a6, (\off + 384)(s1)
    sd a7, (\off + 448)(s1)
    .endr
#if INDEX_TOPK == 2048
    li t0, 2048
    add s0, s0, t0
    add s1, s1, t0
    addi s2, s2, -1
    bnez s2, .Lstore
#endif
    checked 7, 1, zero, zero
    addi s11, s11, 2
    li t0, SUFFIX_ROWS
    .word 0x00e0007b
    bltu s11, t0, .Lnext
    j done
.Lhelper:
    li t0, 12
    li t2, 0xffffffff
.Lpoll:
    .insn r 0x5b, 3, 1, t1, t0, zero
    beq t1, t2, .Lpoll
    bnez t1, .Lreject
    row_args
    srli a3, s10, 3
    addi a3, a3, -1
    j csa_worker
csa_worker_ready:
    .word 0x00e0007b
.Lreject:
    .word 0

.section .text.done,"ax",@progbits
done:
    j done
