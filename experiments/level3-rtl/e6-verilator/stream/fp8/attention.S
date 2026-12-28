// Paired OpenBPU4 FP8-KV consumer. All scales and payloads are gathered
// from the compact per-request cache inside the launch. No transpose image.
// SMEM: Q [0,2400), payload [2400,c400), FP32 scales [c400,c800),
// offsets [c800,c900), unit footer [c900,c980), state [ca00,cb00),
// list [d800,f800), submission [ff80,10000).
.section .text.attention,"ax",@progbits
.option norvc
.option norelax
.macro require_equal x, y
    beq \x, \y, .Lok\@
    .word 0
.Lok\@:
.endm
.macro op fn, sub, x, y
    .insn r 0x5b, \sub, \fn, t6, \x, \y
    require_equal t6, zero
.endm
.macro phase slot, parity
    li t0, \slot
    .insn r 0x5b, 4, 1, t6, t0, \parity
    addi t6, t6, -1
    require_equal t6, zero
.endm
.macro signal slot, parity
    li t0, \slot
    .insn r 0x5b, 2, 1, t6, t0, zero
    require_equal t6, \parity
.endm
.macro flit dst, value
    li t6, \value
    fmv.w.x \dst, t6
.endm
.macro bounds index, limit
    sltu t1, \index, \limit
    .irp step,449,450,452
    li t2, \step
    .insn r 0x5b, 2, 2, t3, t1, t2
    and t1, t1, t3
    .endr
    bnez t1, .Lin_bounds\@
    .word 0
.Lin_bounds\@:
.endm
#include "common.inc"

.globl csa_attention, csa_gather, csa_tile_ready, csa_attention_done
.globl csa_softmax, csa_pack, csa_update, csa_output, csa_release
csa_attention:
    mv s0, a0
    mv s1, a1
    slli tp, a2, 2
    li gp, 0
    li sp, 0x0800ca00
    add sp, sp, tp
    li t0, 0x0800c900
    slli t1, tp, 1
    add t0, t0, t1
    li t1, 0x7f7f7f7f7f7f7f7f
    sd t1, 0(t0)
    sd t1, 64(t0)
    li t0, QUERY
    add t0, t0, s0
    li t1, ((SUFFIX_ROWS*QUERY_STRIDE/64 << 16) | ((QUERY_WIDTH/8) << 6) | 4)
    op 0, 4, t0, t1
.Lbatch:
    li t0, (4<<16)
    slli t1, s1, 16
    slli t2, gp, 13
    add t1, t1, t2
#if !GLM
    slli t2, s1, 13
    add t1, t1, t2
    slli t2, gp, 10
    add t1, t1, t2
#endif
    op 0, 5, t0, t1
    li t0, 0xff800000
    sw t0, 0(sp)
    sw zero, 32(sp)
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmv.w.x f\i, zero
    .endr
    li t0, 0x10000
    li t1, 0x10200
.Lzero:
    op 0, 7, t0, zero
    addi t0, t0, 16
    bne t0, t1, .Lzero
    op 1, 5, zero, zero
    li s2, 0
    li s3, 0
    li s11, LIVE_LIST
#if GLM
    srli t0, tp, 2
    andi t0, t0, 4
    add s11, s11, t0
#else
    add s11, s11, tp
#endif

csa_gather:
    li s4, (HISTORY-SUFFIX_ROWS+1)
    add s4, s4, s1
    li s5, GLOBAL_MAP
    add s5, s5, s0
    li s6, GLOBAL_KV
    add s6, s6, s0
    li s7, 64                      // live slots in the current slab
    li s8, 8
    li s9, 0x0800c800
    add s9, s9, tp
    li a5, 0x0800c400
    add a5, a5, tp
    li a6, HISTORY
#if GLM
    li t0, 32
    bltu s2, t0, .Lvisit
    li s8, 0
    li s7, 0
    bne s2, t0, .Lcopy_begin
    andi s7, s4, 3
    beqz s7, .Lcopy_begin
    andi t4, s4, -4
    srli t0, tp, 2
    add t4, t4, t0
    li t0, 1
    sll t0, t0, s7
    addi t0, t0, -1
    li s8, 1
    csrw 0x00a, t0
    j .Ltranslate
#endif
.Lvisit:
    lwu t4, 0(s11)
#if GLM
    addi s11, s11, 8
    slli t4, t4, 2
    srli t0, tp, 2
    andi t0, t0, 3
    add t4, t4, t0
#else
    addi s11, s11, 32
#endif
    bounds t4, s4
.Ltranslate:
    slli t4, t4, 2
    add t4, t4, s5
    lwu t4, 0(t4)
#if GLM
    // Only the short tail masks lanes. Check physical addresses after
    // restoring a uniform mask, with zero substituted for inactive lanes.
    li t0, 32
    bne s2, t0, .Lfull
    li t0, 255
    csrw 0x00a, t0
    srli t0, tp, 2
    sltu t0, t0, s7
    neg t0, t0
    and t4, t4, t0
.Lfull:
#endif
    bounds t4, a6
    slli t0, t4, 9
#if !GLM
    slli t1, t4, 7
    add t0, t0, t1
#endif
    slli t4, t4, 4
    add t4, t4, t0
    sw t4, 0(s9)
    add t4, t4, s6
#if GLM
    li t0, 32
    bne s2, t0, .Lread
    li t0, 1
    sll t0, t0, s7
    addi t0, t0, -1
    csrw 0x00a, t0
.Lread:
#endif
    ld t0, 512(t4)
    ld t1, 520(t4)
    srli t2, t0, 32
    srli t3, t1, 32
    sw t0, 0(a5)
    sw t2, 256(a5)
    sw t1, 512(a5)
    sw t3, 768(a5)
#if GLM
    li t0, 255
    csrw 0x00a, t0
#endif
    addi s9, s9, 32
    addi a5, a5, 32
    addi s8, s8, -1
    bnez s8, .Lvisit
.Lcopy_begin:
    op 1, 6, zero, zero
    li s4, 0x0800c800
    li s5, 0x08002400
    slli t0, tp, 1
    add s5, s5, t0
    add s6, s6, t0
    li s8, 0
    beqz s7, .Lpadding
.Lcopy:
    lwu t0, 0(s4)
    add t0, t0, s6
    .irp d,0,64,128,192,256,320,384,448
    ld t1, \d(t0)
    sd t1, \d(s5)
    .endr
#if !GLM
    ld t1, 528(t0)
    ld t2, 592(t0)
    sd t1, 512(s5)
    sd t2, 576(s5)
#endif
    addi s4, s4, 4
    addi s5, s5, 640
    addi s8, s8, 1
    bne s8, s7, .Lcopy
.Lpadding:
#if GLM
    li s9, 64
    beq s7, s9, .Lfilled
    // Keep masked columns numerically inert. The last two slabs of the
    // 2,176-entry GLM format have at most three real tokens in total.
    li s4, 0x0800c400
    slli t0, s7, 2
    add s4, s4, t0
.Lpad:
    .irp d,0,64,128,192,256,320,384,448
    sd zero, \d(s5)
    .endr
    li t0, 1
    csrw 0x00a, t0
    .irp d,0,256,512,768
    sw zero, \d(s4)
    .endr
    li t0, 255
    csrw 0x00a, t0
    addi s4, s4, 4
    addi s5, s5, 640
    addi s8, s8, 1
    bne s8, s9, .Lpad
.Lfilled:
#endif
    op 1, 6, zero, zero
csa_tile_ready:
    signal 8, s3
    phase 9, s3

    // TMEM group 0 contains four 64-column partials, each accumulated
    // from zero. Apply its own exact FP32 scale to every token partial.
    li s4, 0
.Lcombine:
    li s5, 0x0800c400
    slli t0, s4, 2
    add s5, s5, t0
    .irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    fmv.w.x f\i, zero
    .endr
    addi s6, s4, 128
    li s8, 4
.Lscale:
    op 0, 6, s6, zero
    fmv.x.w t5, f31
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    flw f31, (4*\i)(s5)
    fmul.s f\i, f\i, f31, rne
    .endr
    fmv.w.x f31, t5
    fadd.s f16, f16, f0, rne
    fadd.s f17, f17, f1, rne
    fadd.s f18, f18, f2, rne
    fadd.s f19, f19, f3, rne
    fadd.s f20, f20, f4, rne
    fadd.s f21, f21, f5, rne
    fadd.s f22, f22, f6, rne
    fadd.s f23, f23, f7, rne
    fadd.s f24, f24, f8, rne
    fadd.s f25, f25, f9, rne
    fadd.s f26, f26, f10, rne
    fadd.s f27, f27, f11, rne
    fadd.s f28, f28, f12, rne
    fadd.s f29, f29, f13, rne
    fadd.s f30, f30, f14, rne
    fadd.s f31, f31, f15, rne
    addi s6, s6, 64
    addi s5, s5, 256
    addi s8, s8, -1
    bnez s8, .Lscale
#if !GLM
    op 0, 6, s6, zero
    fadd.s f0, f16, f0, rne
    fadd.s f1, f17, f1, rne
    fadd.s f2, f18, f2, rne
    fadd.s f3, f19, f3, rne
    fadd.s f4, f20, f4, rne
    fadd.s f5, f21, f5, rne
    fadd.s f6, f22, f6, rne
    fadd.s f7, f23, f7, rne
    fadd.s f8, f24, f8, rne
    fadd.s f9, f25, f9, rne
    fadd.s f10, f26, f10, rne
    fadd.s f11, f27, f11, rne
    fadd.s f12, f28, f12, rne
    fadd.s f13, f29, f13, rne
    fadd.s f14, f30, f14, rne
    fadd.s f15, f31, f15, rne
#else
    fmax.s f0, f16, f16
    fmax.s f1, f17, f17
    fmax.s f2, f18, f18
    fmax.s f3, f19, f19
    fmax.s f4, f20, f20
    fmax.s f5, f21, f21
    fmax.s f6, f22, f22
    fmax.s f7, f23, f23
    fmax.s f8, f24, f24
    fmax.s f9, f25, f25
    fmax.s f10, f26, f26
    fmax.s f11, f27, f27
    fmax.s f12, f28, f28
    fmax.s f13, f29, f29
    fmax.s f14, f30, f30
    fmax.s f15, f31, f31
    li t0, 64
    beq s7, t0, .Lvalid_logits
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    addi t0, s4, \i
    bltu t0, s7, 1f
    flit f\i, 0xff800000
1:
    .endr
.Lvalid_logits:
#endif
    op 0, 7, s4, zero
    addi s4, s4, 16
    li t0, 64
    bne s4, t0, .Lcombine

#include "softmax.inc"
    // Maximum mass and maximum V scale are reduced separately. The two
    // halves of each group require two PACK/UPDATE pairs with equal sigma.
    li s4, 0
.Lvalue_group:
    li s5, 0x0800c400
    slli t0, s4, 8
    add s5, s5, t0
    li s6, 64
    li s7, 0x30000
    fmv.w.x f20, zero
    fmv.w.x f21, zero
.Lweighted:
    op 0, 6, s6, zero
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    flw f22, (4*\i)(s5)
    fmax.s f20, f20, f\i
    fmax.s f21, f21, f22
    fmul.s f\i, f\i, f22, rne
    .endr
    op 0, 7, s7, zero
    addi s5, s5, 64
    addi s6, s6, 16
    addi s7, s7, 16
    li t0, 128
    bne s6, t0, .Lweighted
    fmul.s f20, f20, f21, rne
    flit f21, 0x2edbe6ff
    fmax.s f20, f20, f21
    flit f21, 0x43e00000
    flit f22, 0x3b124925
    fdiv.s f21, f21, f20, rne
    fmul.s f22, f22, f20, rne
    fsw f22, 128(sp)
    fsw f21, 160(sp)
    op 1, 6, zero, zero
    li s8, 0
csa_pack:
    li t0, (1536 | (1664<<11))
    li t1, 0xca80
    op 3, 3, t0, t1
csa_release:
    signal 11, s8
    phase 3, s8
csa_update:
    slli t0, s4, 7
    slli t1, s8, 6
    add t0, t0, t1
    li t1, (512 | (1024<<11))
    or t0, t0, t1
    li t1, 0xca40
    op 3, 4, t0, t1
    xori s8, s8, 1
    bnez s8, csa_pack
    addi s4, s4, 1
    li t0, 4
    bne s4, t0, .Lvalue_group
    addi s2, s2, 1
    xori s3, s3, 1
    li t0, TILES
    bne s2, t0, csa_gather

#include "output.inc"
    addi gp, gp, 1
    li t0, HEAD_BATCHES
    bne gp, t0, .Lbatch
    op 1, 7, zero, zero
csa_attention_done:
    ret

// Warp 1 issues all MMAs. Layout 1 reads one constant UE8M0 unit
// footer. Scale data is carried by the explicit per-128 scalar step.
.globl csa_issuer, csa_qk, csa_qk_done, csa_pv, csa_issuer_done
csa_issuer:
    mv s0, a0
    li s3, 0
.Ltile:
    phase 8, s3
csa_qk:
    li s4, ((((1<<7) | (5<<1) | 1)<<40) | (128<<24))
    li s5, ((((402-256)<<3)<<40) | (1<<16) | 0x2400)
    li s6, (64<<24)
    li s7, (16<<24)
    li s8, (1<<21)
    li s9, 4
.Lpanel:
    mv t0, s4
    mv t1, s5
    li t2, 4
.Lqk_group:
    op 0, 0, t0, t1
    or t1, t1, s8
    .rept 7
    addi t0, t0, 256
    addi t1, t1, 16
    op 0, 0, t0, t1
    .endr
    xor t1, t1, s8
    addi t0, t0, 256
    addi t1, t1, 16
    add t0, t0, s6
    addi t2, t2, -1
    bnez t2, .Lqk_group
#if !GLM
    li t2, (((2<<7)-(1<<7)-1)<<40)
    add t0, t0, t2
    slli t1, t1, 24
    srli t1, t1, 24
    op 0, 0, t0, t1
    or t1, t1, s8
    .rept 3
    addi t0, t0, 256
    addi t1, t1, 32
    op 0, 0, t0, t1
    .endr
#endif
    add s4, s4, s7
    li t0, 10240
    add s5, s5, t0
    addi s9, s9, -1
    bnez s9, .Lpanel
    li t0, 9
    op 0, 1, t0, zero
csa_qk_done:
    li s4, ((((5<<7) | (5<<1))<<40) | (2<<33) | (3<<16) | 128)
    li s5, ((1<<20) | (3<<18) | (2<<16) | 0x2400)
    li s6, (32<<24)
    li s7, ((1<<21) | 20480)
    li s8, 0
    li s9, 8
csa_pv:
    phase 11, s8
    op 0, 0, s4, s5
    add t0, s4, s6
    addi t1, s5, 32
    op 0, 0, t0, t1
    addi t0, s4, 8
    add t1, s5, s7
    op 0, 0, t0, t1
    add t0, t0, s6
    addi t1, t1, 32
    op 0, 0, t0, t1
    li t0, 3
    op 0, 1, t0, zero
    addi s5, s5, 64
    xori s8, s8, 1
    addi s9, s9, -1
    bnez s9, csa_pv
    addi s0, s0, -1
    xori s3, s3, 1
    bnez s0, .Ltile
csa_issuer_done:
    .word 0x00e0007b
    .word 0
