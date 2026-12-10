// One stream, consecutive original positions interleaved across harts.
// Native uses one CTA per row. IDX can submit its successor before consuming
// the current list. All calls are private, stackless and clobber temporaries.
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start
.equ row_word, 0x0800fff8
.equ ddr, 0x100000000

.macro lane reg
    .insn r 0x33, 0, 0x60, \reg, zero, zero
.endm
.macro init slot, count
    li t0, \slot
    li t1, \count
    .insn r 0x5b, 0, 1, t6, t0, t1
    bnez t6, .Lreject
.endm
.macro phase slot, parity
    .insn r 0x5b, 4, 1, t6, \slot, \parity
    addi t6, t6, -1
    bnez t6, .Lreject
.endm
.macro score_ptr dst
    csrr \dst, mhartid
    slli \dst, \dst, 17
    li t5, (ddr + 0x500000)
    add \dst, \dst, t5
.endm
.macro save_row reg
    li t0, row_word
    li t1, 1
    csrw 0x00a, t1
    sw \reg, 0(t0)
    li t1, 255
    csrw 0x00a, t1
.endm
.macro row_args
    li t0, row_word
    lw s11, 0(t0)
    li a1, (HISTORY - ROWS + 1)
    add a1, a1, s11
    srli a1, a1, 2
    lane a2
.endm

_start:
    csrr s11, mhartid
#if ROWS == 1 && CORES > 1
    beqz s11, .Lactive
    // The cluster checks an equal CTA count. Empty harts issue no memory traffic.
    .word 0x00c0007b
    .word 0x00e0007b
    j done
.Lactive:
#endif
#if USE_IDX
    .word 0x00c0007b
    init 14, 1
    init 15, 1
    mv a0, s11
    call .Lsubmit
.Lidx_row:
    srli s0, s11, CORE_LOG
    andi s1, s0, 1
    addi t0, s1, 14
    srli t1, s0, 1
    andi t1, t1, 1
    phase t0, t1
.globl csa_published
csa_published:
    addi s2, s11, CORES
    li t0, ROWS
#if PREFETCH_IDX
    bgeu s2, t0, .Ltail
    mv a0, s2
    call .Lsubmit
.Ltail:
#endif
    // SUBMIT has retired. The descriptor snapshot owns its private copy.
    save_row s11
    slli s1, s1, 11
    li a0, 0x0800e000
    add a0, a0, s1
#else
.Lnative_row:
#if DIRECT
    li t0, (REDUCE_WARPS + 1)
#else
    li t0, (REDUCE_WARPS + 2)
#endif
    .word 0x00c2807b
    csrr s10, 0x00e
    bnez s10, .Lhelper
.globl csa_native
csa_native:
    save_row s11
    .insn r 0x5b, 6, 1, t6, zero, zero
    bnez t6, .Lreject
    init 4, 1
    init 5, 1
#if DIRECT
    init 6, REDUCE_WARPS
    init 7, REDUCE_WARPS
    init 12, REDUCE_WARPS
#else
    init 6, 1
    init 7, 1
    init 8, 1
    init 9, 1
    init 10, REDUCE_WARPS
    init 11, REDUCE_WARPS
    init 12, (REDUCE_WARPS + 1)
#endif
    row_args
    slli a0, s11, 7
    li t0, ddr
    add a0, a0, t0
    addi a1, a1, 63
    srli a1, a1, 6
    call csa_producer
.globl csa_producer_done
csa_producer_done:
    li t0, 12
    // Each scorer fences its own stores before arriving on slot 12.
    phase t0, zero
.globl csa_scores_ready
csa_scores_ready:
    row_args
    score_ptr a0
    li a3, 0x0800e000
    call csa_topk
.globl csa_selected
csa_selected:
    li a0, 0x0800e000
#endif
.globl csa_export
csa_export:
    // Identical observable ID copy for validation on both paths.
    row_args
    slli t0, a2, 3
    add t1, a0, t0
    slli t2, s11, 11
    add t2, t2, t0
    li t0, (ddr + 0x600000)
    add t2, t2, t0
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    ld t3, (64*\i)(t1)
    sd t3, (64*\i)(t2)
    .endr
.globl csa_export_done
csa_export_done:
#if FULL
    mv a4, a1
    mv a1, s11
    li a3, ddr
    call csa_attention
    bnez a0, .Lreject
#endif
.globl csa_row_done
csa_row_done:
    li t0, row_word
    lw s11, 0(t0)
    addi s11, s11, CORES
    li t0, ROWS
#if USE_IDX
    bgeu s11, t0, .Lfinish
#if !PREFETCH_IDX
    mv a0, s11
    call .Lsubmit
#endif
    j .Lidx_row
.Lfinish:
    .word 0x00e0007b
#else
    .word 0x00e0007b
    bltu s11, t0, .Lnative_row
#endif
    j done

#if USE_IDX
.Lsubmit:
    lane t0
    slli t0, t0, 3
    li t1, ddr
    add t1, t1, t0
    slli t2, a0, 7
    add t1, t1, t2
    li t3, 0x0800ff80
    add t0, t0, t3
    ld t4, 0(t1)
    ld t5, 64(t1)
    sd t4, 0(t0)
    sd t5, 64(t0)
    srli t1, a0, CORE_LOG
    andi t2, t1, 1
    addi t4, t2, 14
    andi t1, t1, 3
    slli t1, t1, 4
    or t4, t4, t1
    .insn r 0x5b, 6, 1, t6, zero, zero
    bnez t6, .Lreject
.globl csa_submit
csa_submit:
    .insn r 0x5b, 0, 3, t6, t3, t4
    bnez t6, .Lreject
    ret
#else
.Lhelper:
    // Slot 12 is initialized last. PHASE_TEST rejects on an invalid slot,
    // so startup needs neither timing assumptions nor a stale SMEM sentinel.
    li t0, 12
.Lstart_wait:
    .insn r 0x5b, 3, 1, t1, t0, zero
    bnez t1, .Lstart_wait
    row_args
    addi a1, a1, 63
    srli a1, a1, 6
    srli a3, s10, 3
#if DIRECT
    addi a3, a3, -1
#else
    addi a3, a3, -2
    bltz a3, csa_reader
#endif
    score_ptr a0
    j csa_reduce
#endif
.Lreject:
    .word 0
.section .text.done,"ax",@progbits
.globl done
done:
    j done
