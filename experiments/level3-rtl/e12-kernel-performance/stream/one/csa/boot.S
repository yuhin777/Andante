// One command per prepared batch. Each START_WARP broadcasts the next PC.
// Every warp constructs its own arguments from immediates and its hart ID.
#if SUFFIX_ROWS != 4 || INDEX_TOPK != 512 || INDEX_HEADS != 64 || LIST != 0x0800e000
#error "Expected CSA R4, H64 Indexer and K512"
#endif
#if REQUEST_COUNT < 1 || REQUEST_COUNT > 26 || REQUEST_COUNT * REQUEST_BYTES > 0x100000000
#error "Invalid request count or DDR aperture"
#endif
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start, done, csa_row_done, v2_issuer_entry
#include "../join.S"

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
// TopK clobbers all integer registers except ra/x0. Keep control flow in
// the shell and reconstruct the Main arguments after each selection.
.macro produce offset
    li t0, 3
    .word 0x00c2807b
    li a7, (DDR_BASE + req*REQUEST_BYTES)
    li s11, \offset
    jal ra, .Ldispatch
    li s11, \offset
    jal ra, csa_producer_done
    jal ra, .Lfence_list
.endm
.macro consume offset
    li a0, (DDR_BASE + req*REQUEST_BYTES)
    li a1, \offset
    jal ra, .Lmain
    jal ra, csa_row_done
.endm
#else
.macro scan
    .word 0x00c0007b
    li s0, (DDR_BASE + req*REQUEST_BYTES)
    li s2, 2*req
    jal ra, .Ldescriptor
    .word 0x00e0007b
.endm
#endif

_start:
    .set req, 0
#if MIXED
    scan
#endif
    .rept REQUEST_COUNT
#if NATIVE
    produce 0
#ifdef STREAM_RB
    li s11, 2
    jal ra, .Lselect
    jal ra, .Lfence_list
    consume 0
#else
    consume 0
    .word 0x00e0007b
    produce 2
#endif
    consume 2
#else
#if !MIXED
    scan
#endif
    .if MIXED && (req+1 < REQUEST_COUNT)
    li t0, 3
    .else
    li t0, 2
    .endif
    .word 0x00c2807b
    li s0, (DDR_BASE + req*REQUEST_BYTES)
    li s2, (2*(req+1))
    jal ra, .Ldispatch
    jal ra, csa_attention
    jal ra, csa_row_done
    jal ra, csa_attention
    jal ra, csa_row_done
#endif
    .word 0x00e0007b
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
    .irp slot,0,1,2,4,5
    init \slot, 1
    .endr
    init 6, WORKERS
    init 7, WORKERS
#endif
    .irp slot,3,8,9,10,11,13,14,15
    init \slot, 1
    .endr
#if NATIVE
    init 12, WORKERS
    jal t5, .Lrow_args
    j csa_producer
csa_producer_done:
    li t0, 12
    .insn r 0x5b, 4, 1, t6, t0, zero
    addi t6, t6, -1
    bnez t6, .Lreject
csa_scores_ready:
#ifdef STREAM_RB
    li s11, 0
#endif
.Lselect:
    jal t5, .Lrow_args
    li a3, LIST
#ifdef STREAM_RB
    srli t1, s11, 1
    slli t1, t1, 11
    add a3, a3, t1
#endif
    j csa_topk
.Lfence_list:
    checked 6, 1, zero, zero
csa_selected:
    ret

.Lrow_args:
    csrr t0, mhartid
    add s11, s11, t0
    li a1, (HISTORY-SUFFIX_ROWS+1)
    add a1, a1, s11
    srli a1, a1, 2
    lane a2
#ifdef STREAM_RB
    li a0, 0x08000000
    li t0, 2
    bltu s11, t0, .Largs_done
    li a0, 0x08006000
.Largs_done:
#elif CSA_SMEM_SCORES
    li a0, (0x08000000 + LOCAL_SCORE_OFFSET)
#else
    slli t0, s11, SCORE_LOG2
    li a0, SCORES
    add a0, a0, a7
    add a0, a0, t0
#endif
    jr t5
.Lmain:
    csrr t0, mhartid
    add a1, a1, t0
    lane a2
    j csa_attention
csa_row_done:
#ifdef STREAM_RB
    li t0, 2
    bgeu s1, t0, .Lreturn
.globl csa_handoff
csa_handoff:
    // Use the original R-B transfer after the first row has returned.
    li s0, (LIST+2048)
    li s1, LIST
    lane a2
    slli a2, a2, 3
    add s0, s0, a2
    add s1, s1, a2
    .irp off,0,512,1024,1536
    .irp n,0,1,2,3,4,5,6,7
    ld a\n, (\off + 64*\n)(s0)
    .endr
    .irp n,0,1,2,3,4,5,6,7
    sd a\n, (\off + 64*\n)(s1)
    .endr
    .endr
    checked 6, 1, zero, zero
.Lreturn:
#endif
    ret
#else
    init 12, 1
    li t0, INDEX_IDS
    add t0, t0, s0
    li t1, ((SUFFIX_ROWS*32 << 16) | (16 << 6) | 6)
    checked 4, 0, t0, t1
    csrr s11, mhartid
    slli s11, s11, 1
    j csa_reload
.globl csa_reload
csa_row_done:
    andi t0, s1, 1
    bnez t0, .Lreturn
    addi s11, s1, 1
csa_reload:
    // The previous local CTA drained all Folded B responses for this pair.
    li t0, ((6 << 16) | (LIST & 65535))
    slli t1, s11, 11
    checked 5, 0, t0, t1
    checked 5, 1, zero, zero
    mv a0, s0
    mv a1, s11
    lane a2
.Lreturn:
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
    jal t5, .Lrow_args
    srli a3, s10, 3
    addi a3, a3, -1
    j csa_worker
.globl csa_worker_ready
csa_worker_ready:
    csrr t0, 0x00e
    li t1, 8
    bne t0, t1, .Lexit
#elif MIXED
    li t0, 16
    beq s10, t0, .Lnext_index
#endif
v2_issuer_entry:
#if NATIVE && !defined(STREAM_RB)
    li a0, (5*HEAD_BATCHES)
#else
    li a0, (10*HEAD_BATCHES)
#endif
    j csa_issuer
#if !NATIVE
#if MIXED
.Lnext_index:
    li t0, REQUEST_BYTES
    add s0, s0, t0
    jal ra, .Ldescriptor
    j .Lexit
#endif
.globl submit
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
submit:
    checked 1, 3, t3, t0
    ret
#endif
.Lexit:
    .word 0x00e0007b
.Lreject:
    .word 0
.section .text.done,"ax",@progbits
done:
    j done
