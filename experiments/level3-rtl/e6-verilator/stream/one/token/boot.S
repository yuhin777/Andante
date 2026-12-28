// One command per BF16 batch. Only the CTA shells are unrolled. START_WARP
// shares the entry PC but does not copy the owner's register file to helpers.
#if SUFFIX_ROWS != 4 || INDEX_TOPK != 2048 || LIVE_LIST != 0x0800d800 || LIST != 0x0800e000
#error "Expected four token rows with a local 8 KiB ID list"
#endif
#if REQUEST_COUNT < 1 || REQUEST_COUNT > 26 || REQUEST_COUNT * REQUEST_BYTES > 0x100000000
#error "Invalid token batch or DDR aperture"
#endif
#if WORKERS != 2 || VISITS % 64 != 0 || (NATIVE && MIXED)
#error "Unsupported worker count, issuer phase or schedule"
#endif
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start, done, csa_row_done, v2_issuer_entry
#if !MIXED
#include "../join.S"
#endif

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

#if NATIVE
.equ row_word, 0x0800ff00
.macro row_args
    li t0, row_word
    lw s11, 0(t0)
    li a1, (INDEX_KEYS(HISTORY) - SUFFIX_ROWS + 1)
    add a1, a1, s11
    lane a2
#if CSA_SMEM_SCORES
    li a0, (0x08000000 + LOCAL_SCORE_OFFSET)
#else
    slli t0, s11, SCORE_LOG2
    li a0, SCORES
    add a0, a0, gp
    add a0, a0, t0
#endif
.endm
#else
.macro scan j
    .word 0x00c0007b
    li s0, (DDR_BASE + (\j)*REQUEST_BYTES)
    li s2, (2*(\j))
    jal ra, .Ldescriptor
    .word 0x00e0007b
.endm
#endif

_start:
#if MIXED
    scan 0
#endif
    .set req, 0
    .rept REQUEST_COUNT
#if NATIVE
    // Preserve the original h, h+2 order. One local-list CTA per row.
    csrr s11, mhartid
1:
    li t0, 3
    .word 0x00c2807b
    li gp, (DDR_BASE + req*REQUEST_BYTES)
    jal ra, .Ldispatch
    jal ra, csa_producer_done
    jal ra, .Lmove_list
    // TopK clobbers all GPRs except ra. Recreate the full 64-bit address.
    li a0, (DDR_BASE + req*REQUEST_BYTES)
    jal ra, csa_attention
    jal ra, csa_row_done
    .word 0x00e0007b
    bltu s11, t0, 1b
#else
#if !MIXED
    scan req
#endif
    .if MIXED && (req+1 < REQUEST_COUNT)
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
    j csa_producer
csa_producer_done:
    li t0, 12
    .insn r 0x5b, 4, 1, t6, t0, zero
    addi t6, t6, -1
    bnez t6, .Lreject
csa_scores_ready:
    row_args
    fmv.w.x f31, s11
    li a3, LIST
    j csa_topk
.Lmove_list:
    checked 6, 1, zero, zero
csa_selected:
    fmv.x.w s11, f31
    // Fenced Native selection probe at LIST, then the original overlapping
    // copy towards lower addresses. No off-core transfer of candidate IDs.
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
    mv a1, s11
    lane a2
    ret
csa_row_done:
    addi s11, s1, 2
    li t0, SUFFIX_ROWS
    ret
#else
    init 12, 1
    li t0, INDEX_IDS
    add t0, t0, s0
    li t1, ((SUFFIX_ROWS*128 << 16) | (64 << 6) | 6)
    checked 4, 0, t0, t1
    csrr s11, mhartid
    slli s11, s11, 1
    j csa_reload

// Each hart consumes only its own previous scan (rows 2*h, 2*h+1).
// Main returns the request base in s0 and the completed row in s1.
csa_row_done:
    andi t0, s1, 1
    bnez t0, .Lfinished
    addi s11, s1, 1
.globl csa_reload
csa_reload:
    li t0, ((6 << 16) | (LIVE_LIST & 65535))
    slli t1, s11, 13
    checked 5, 0, t0, t1
    checked 5, 1, zero, zero
    mv a0, s0
    mv a1, s11
    lane a2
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
    li a0, (VISITS/32 * HEAD_BATCHES)
#else
#if MIXED
    li t0, 16
    beq s10, t0, .Lnext_index
#endif
v2_issuer_entry:
    li a0, (VISITS/32 * HEAD_BATCHES * 2)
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
    // DDR descriptors and candidate destinations are unchanged. The local
    // staging region is above the live list and Main's scalar scratch.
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
    // Exactly one submission per scan-bearing CTA.
    checked 1, 3, t3, t0
    ret
#endif

.section .text.done,"ax",@progbits
done:
    j done
