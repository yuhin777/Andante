// R-B paired Native. One CTA per hart per request, two local rows and the common H16 Main.
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start, done, csa_row_done
.equ row_word, 0x0800ff00
.equ ddr, (DDR_BASE + REQUEST*REQUEST_BYTES)
.equ tiles_per_row, (10 * HEAD_BATCHES / 2)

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
    csrr s11, mhartid
    li a0, 0x08000000
    lane a2
.endm

_start:
    csrr s11, mhartid
    li t0, (2 + NATIVE + MIXED)
    .word 0x00c2807b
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
#if NATIVE
    .irp slot,3,8,9,10,11,13,14,15
    init \slot, 1
    .endr
    init 12, WORKERS
    row_args
    call csa_producer
csa_producer_done:
    li t0, 12
    .insn r 0x5b, 4, 1, t6, t0, zero
    addi t6, t6, -1
    bnez t6, .Lreject
csa_scores_ready:
    csrr s11, mhartid
.Lselect:
    li t0, row_word
    li t1, 1
    csrw 0x00a, t1
    sw s11, 0(t0)
    li t1, 255
    csrw 0x00a, t1
    checked 6, 1, zero, zero
    li a1, (HISTORY - SUFFIX_ROWS + 1)
    add a1, a1, s11
    srli a1, a1, 2
    lane a2
    li a0, 0x08000000
    srli t1, s11, 1
    beqz t1, .Lscore
    li a0, 0x08006000
.Lscore:
    li a3, LIST
    // Use a distinct 2 KiB list for each row on the same hart.
    srli t1, s11, 1
    slli t1, t1, 11
    add a3, a3, t1
    call csa_topk
    checked 6, 1, zero, zero
csa_selected:
    // csa_topk clobbers all GPRs except ra/x0.
    li t0, row_word
    lw s11, 0(t0)
    addi s11, s11, 2
    li t0, SUFFIX_ROWS
    bltu s11, t0, .Lselect
    csrr s11, mhartid
.Lmain:
    li a0, ddr
    mv a1, s11
    lane a2
    call csa_attention
csa_row_done:
    addi s11, s1, 2
    li t0, SUFFIX_ROWS
    bgeu s11, t0, .Lexit_owner
.globl csa_handoff
csa_handoff:
    li s0, (LIST+2048)
    li s1, LIST
    lane a2
    slli a2, a2, 3
    add s0, s0, a2
    add s1, s1, a2
    // The previous Main has retired. Move the other local list into its ABI slot.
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
    checked 6, 1, zero, zero
    j .Lmain
.Lexit_owner:
    .word 0x00e0007b
    j done
#else
#error "This wrapper requires Native"
#endif

.Lhelper:
    // A missing slot returns UINT32_MAX. Retry only this startup case.
    // A Native helper owes its own arrival so cannot miss a phase change.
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
.globl v2_issuer_entry
v2_issuer_entry:
    li a0, (tiles_per_row * (SUFFIX_ROWS / 2))
    j csa_issuer
.Lexit:
    .word 0x00e0007b
#endif
.Lreject:
    .word 0
.section .text.done,"ax",@progbits
done:
    j done
