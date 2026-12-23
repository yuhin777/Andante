// Single-launch FP8 shell. Each warp sets its own base after START_WARP.
// The unrolled shells contain only dispatch, calls and the CTA boundaries.
#if SUFFIX_ROWS != 4 || REQUEST_COUNT < 1 || REQUEST_COUNT > 26 || WORKERS != 2
#error "Expected two Native workers, four rows and 1..26 requests"
#endif
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start, done, csa_row_done, v2_issuer_entry
.equ row_word, 0x0800ff00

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
#if !MIXED
#include "../join.S"
#endif

_start:
    .set req, 0
    .rept REQUEST_COUNT
#if NATIVE
    // Two private rows h and h+2. Keep the selected IDs in SMEM.
    .irp delta,0,2
    li t0, 3
    .word 0x00c2807b
    li a7, (DDR_BASE + req*REQUEST_BYTES)
    csrr s11, mhartid
    addi s11, s11, \delta
    jal ra, .Ldispatch
    jal ra, csa_producer
    jal ra, csa_producer_done
    jal ra, csa_topk
    jal ra, .Lhandoff
    li a0, (DDR_BASE + req*REQUEST_BYTES)
    jal ra, csa_attention
    jal ra, csa_row_done
    .word 0x00e0007b
    .endr
#else
    .if !MIXED || req == 0
    .word 0x00c0007b
    li s0, (DDR_BASE + req*REQUEST_BYTES)
    li s2, (2*req)
    jal ra, .Ldescriptor
    .word 0x00e0007b
    .endif
    .if MIXED && req+1 < REQUEST_COUNT
    li t0, 3
    .else
    li t0, 2
    .endif
    .word 0x00c2807b
    li s0, (DDR_BASE + req*REQUEST_BYTES)
#if MIXED
    li s2, (2*(req+1))
#endif
    jal ra, .Ldispatch
    jal ra, csa_attention
    jal ra, csa_row_done
    jal ra, csa_attention
    jal ra, csa_row_done
    .word 0x00e0007b
#endif
#if !MIXED
    .if req+1 < REQUEST_COUNT
    one_join req
    .endif
#endif
    .set req, req+1
    .endr
    j done

#if NATIVE
.macro row_args
    li t0, row_word
    lw s11, 0(t0)
    li a1, (HISTORY - SUFFIX_ROWS + 1)
    add a1, a1, s11
#if GLM
    srli a1, a1, 2
#endif
    lane a2
#if CSA_SMEM_SCORES
    li a0, (0x08000000 + LOCAL_SCORE_OFFSET)
#else
    slli t0, s11, SCORE_LOG2
    li a0, SCORES
    add a0, a0, a7
    add a0, a0, t0
#endif
.endm
#endif

.Ldispatch:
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
    ret
csa_producer_done:
    li t0, 12
    .insn r 0x5b, 4, 1, t6, t0, zero
    addi t6, t6, -1
    bnez t6, .Lreject
csa_scores_ready:
    row_args
    fmv.w.x f31, s11
    li a3, LIST
    ret
.Lhandoff:
    checked 6, 1, zero, zero
csa_selected:
    // As in the frozen image, move the overlapping list in ascending order.
    fmv.x.w a1, f31
    lane a2
    slli t0, a2, 3
    li t1, LIST
    add t1, t1, t0
    li t2, (INDEX_TOPK/16)
.Lmove:
    ld t3, 0(t1)
    sd t3, -2048(t1)
    addi t1, t1, 64
    addi t2, t2, -1
    bnez t2, .Lmove
    checked 6, 1, zero, zero
    ret
csa_row_done:
    ret
#else
    // Reload only the pair produced by this hart. The preceding close
    // drains this hart's DDR writes before either row can issue its TMA.
    init 12, 1
    li t0, INDEX_IDS
    add t0, t0, s0
    li t1, ((SUFFIX_ROWS*INDEX_TOPK/16 << 16) | (INDEX_TOPK/32 << 6) | 6)
    checked 4, 0, t0, t1
    csrr s11, mhartid
    slli s11, s11, 1
.globl csa_reload
csa_reload:
    li t0, ((6 << 16) | (LIVE_LIST & 65535))
    slli t1, s11, LIST_SHIFT
    checked 5, 0, t0, t1
    checked 5, 1, zero, zero
    mv a0, s0
    mv a1, s11
    lane a2
    ret
csa_row_done:
    andi t0, s1, 1
    bnez t0, .Lfinished
    addi s11, s1, 1
    j csa_reload
.Lfinished:
    ret
#endif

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
    li a0, (TILES*HEAD_BATCHES)
#else
#if MIXED
    li t0, 16
    beq s10, t0, .Lnext_index
#endif
v2_issuer_entry:
    li a0, (TILES*HEAD_BATCHES*2)
#endif
    j csa_issuer
#if MIXED
.Lnext_index:
    li t0, REQUEST_BYTES
    add s0, s0, t0
    jal ra, .Ldescriptor
#endif
.Lexit:
    .word 0x00e0007b
.Lreject:
    .word 0

#if !NATIVE
.Ldescriptor:
    csrr t0, mhartid
    lane t1
    slli t1, t1, 3
    slli t3, t0, 7
    add t2, s0, t3
    add t2, t2, t1
    ld t4, 0(t2)
    ld t5, 64(t2)
    li t3, 0x0800ff80
    add t2, t3, t1
    sd t4, 0(t2)
    sd t5, 64(t2)
    checked 6, 1, zero, zero
    add t0, t0, s2
.globl submit
submit:
    checked 1, 3, t3, t0
    ret
#endif

.section .text.done,"ax",@progbits
done:
    j done
