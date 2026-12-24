// One contiguous query, four rows per tile. Warp 0 retains the current
// tile base in s0 on CTA close. Helpers have separate register files.
#if REQUEST_BYTES != 0x200000 || SUFFIX_ROWS != 4 || DDR_BASE != 0x100000000
#error "Unexpected Q1K layout"
#endif
#if REQUEST_COUNT < 1 || REQUEST_COUNT > 256 || Q_ROWS != 4*REQUEST_COUNT
#error "Invalid tile count"
#endif
#if Q1K_CSA
#define LOAD_LIST LIST
#define RELOAD_SHIFT 11
#define SLABS (10*HEAD_BATCHES)
#elif Q1K_FP8
#define LOAD_LIST LIVE_LIST
#define RELOAD_SHIFT LIST_SHIFT
#define SLABS (TILES*HEAD_BATCHES*2)
#else
#define LOAD_LIST LIVE_LIST
#define RELOAD_SHIFT 13
#define SLABS (VISITS/32*HEAD_BATCHES*2)
#endif
.option norvc
.option norelax
.section .text.boot,"ax",@progbits
.globl _start, done, csa_row_done, v2_issuer_entry, csa_reload, submit
.globl q1k_scan, q1k_main, q1k_complete
#if !MIXED
#include "join.S"
#endif
.macro lane reg
    .insn r 0x33, 0, 0x60, \reg, zero, zero
.endm
.macro checked f3, f7, x, y
    .insn r 0x5b, \f3, \f7, t6, \x, \y
    bnez t6, .Lreject
.endm
.macro init slot
    li t0, \slot
    li t1, 1
    checked 0, 1, t0, t1
.endm

_start:
    li s0, DDR_BASE
q1k_scan:
    .word 0x00c0007b
    jal ra, .Ldescriptor
    .word 0x00e0007b
q1k_main:
    li t0, 2
#if MIXED
    li t1, (DDR_BASE + (REQUEST_COUNT-1)*REQUEST_BYTES)
    beq s0, t1, .Llaunch
    li t0, 3
#endif
.Llaunch:
    .word 0x00c2807b
    csrr s10, 0x00e
    bnez s10, .Lhelper
#if MIXED
    // Publish one 32-bit tile displacement between Main scratch (through
    // 0xfeff) and the descriptor (from 0xff80) before releasing warp 2.
    li t0, 0x0800ff00
    li t1, 1
    csrw 0x00a, t1
    sw s0, 0(t0)
    li t1, 255
    csrw 0x00a, t1
    checked 6, 1, zero, zero
#endif
#if Q1K_CSA
    .irp slot,3,8,9,10,11,13,14,15
#else
    .irp slot,3,8,9,11,14
#endif
    init \slot
    .endr
    init 12
    li t0, INDEX_IDS
    add t0, t0, s0
    li t1, ((SUFFIX_ROWS*INDEX_TOPK/16 << 16) | (INDEX_TOPK/32 << 6) | 6)
    checked 4, 0, t0, t1
    csrr s11, mhartid
    slli s11, s11, 1
csa_reload:
    li t0, ((6 << 16) | (LOAD_LIST & 65535))
    slli t1, s11, RELOAD_SHIFT
    checked 5, 0, t0, t1
    checked 5, 1, zero, zero
    mv a0, s0
    mv a1, s11
    lane a2
    jal ra, csa_attention
csa_row_done:
    andi t0, s1, 1
    addi s11, s1, 1
    beqz t0, csa_reload
    .word 0x00e0007b
q1k_complete:
    li t0, (DDR_BASE + (REQUEST_COUNT-1)*REQUEST_BYTES)
    bne s0, t0, .Lmore
    j done
.Lmore:
#if !MIXED
    one_join 0
#endif
    li t0, REQUEST_BYTES
    add s0, s0, t0
#if MIXED
    j q1k_main
#else
    j q1k_scan
#endif

.Lhelper:
    li t0, 12
    li t2, 0xffffffff
.Lpoll:
    .insn r 0x5b, 3, 1, t1, t0, zero
    beq t1, t2, .Lpoll
    bnez t1, .Lreject
#if MIXED
    li t0, 16
    beq s10, t0, .Lnext_index
#endif
v2_issuer_entry:
    li a0, SLABS
    j csa_issuer
#if MIXED
.Lnext_index:
    li t0, 0x0800ff00
    lwu s0, 0(t0)
    li t1, (DDR_BASE + REQUEST_BYTES)
    add s0, s0, t1
    jal ra, .Ldescriptor
    .word 0x00e0007b
#endif
.Lreject:
    .word 0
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
    li t1, DDR_BASE
    sub s2, s0, t1
    srli s2, s2, 20
    add t0, t0, s2
submit:
    checked 1, 3, t3, t0
    ret
.section .text.done,"ax",@progbits
done:
    j done
