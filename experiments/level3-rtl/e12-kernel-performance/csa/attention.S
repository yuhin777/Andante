#include "attention.h"
#ifndef ATTN_BATCHES
#define ATTN_BATCHES 4
#endif
#if ATTN_BATCHES < 1 || ATTN_BATCHES > 4
#error ATTN_BATCHES must be between 1 and 4
#endif
// Shared consumer for full CSA rows. a0 = selected-ID SMEM pointer, a1 = row,
// a2 = lane, a3 = DDR, a4 = live compressed keys. Private ABI, preserves ra.
// gp = lane, tp = Q byte offset within row, s0/s1/s2 = per-lane sink, O, LSE.
// No stacks, constant loads from IRAM, or lane-dependent branches.
.section .text.attention,"ax",@progbits
.option norvc
.option norelax

.macro op fn, sub, x, y
    .insn r 0x5b, \sub, \fn, t6, \x, \y
    bnez t6, .Lfailed
.endm
.macro expect slot, bytes
    .insn r 0x5b, 2, 1, s9, \slot, \bytes
    srli t6, s9, 1
    bnez t6, .Lfailed
.endm
.macro wait_phase slot, phase
    .insn r 0x5b, 4, 1, t6, \slot, \phase
    addi t6, t6, -1
    bnez t6, .Lfailed
.endm
.macro flit dst, val
    li t6, \val
    fmv.w.x \dst, t6
.endm
.macro desc base, bytes, lines, slot
    li t0, \base
    add t0, a3, t0
    li t1, ((\bytes / 64) << 16) | (\lines << 6) | \slot
    op 0, 4, t0, t1
.endm

.globl csa_attention, csa_qk, csa_softmax, csa_pv, csa_output, csa_attention_done
csa_attention:
    mv gp, a2
    li tp, 0
    li s3, 0x08000000
    li t0, 4
    li t1, 1
    op 1, 0, t0, t1
    li t0, 5
    op 1, 0, t0, t1
    desc CSA_LOCAL, 0x80000, 8, 0
    desc CSA_COMPRESSED, 0x2000000, 8, 1
    desc CSA_QUERY, 0x800000, 128, 2
    slli sp, a1, 16
    slli t0, gp, 2
    add t1, a3, t0
    slli t2, a1, 8
    add t3, t1, t2
    li s0, CSA_SINK
    add s0, s0, t3
    li s2, CSA_LSE
    add s2, s2, t3
    li s1, CSA_OUTPUT
    add s1, s1, t1
    add s1, s1, sp

    // Translate once for all eight traversals. Each lane handles one ID in
    // an octet. Later DXA issues read a single broadcast word from SMEM.
    li s8, 0x0800d400
    add s8, s8, t0
    add a0, a0, t0
    li t1, CSA_POSITION
    add t1, t1, a3
    slli t2, a1, 2
    add t1, t1, t2
    lw t2, 0(t1)
    addi t2, t2, -127
    add t2, t2, gp
    li s5, 16
    li s6, CSA_LOCAL_MAP
    add s6, s6, a3
    li s7, 0
.Ltranslate:
    srli t0, t2, 6
    slli t0, t0, 2
    add t0, t0, s6
    lw t1, 0(t0)
    andi t3, t2, 63
    slli t3, t3, 10
    slli t1, t1, 16
    or t1, t1, t3
    sw t1, 0(s8)
    addi s8, s8, 32
    addi s5, s5, -1
    bnez s7, .Lglobal_next
    addi t2, t2, 8
    bnez s5, .Ltranslate
    li s6, CSA_GLOBAL_MAP
    add s6, s6, a3
    li s5, 64
    li s7, 1
.Lglobal_next:
    beqz s5, .Ltranslated
    lwu t2, 0(a0)
    addi a0, a0, 32
    j .Ltranslate
.Ltranslated:
    op 1, 6, zero, zero

csa_qk:
    li t0, 4
    li t1, 16384
    expect t0, t1
    li t1, 0xa20000
    add t2, sp, tp
    op 0, 5, t1, t2
    wait_phase t0, s9
    li s4, 0
    jal s11, .Ltraverse
    j csa_softmax

.Lfailed:
    li a0, 1
    ret

// One copy phase covers a whole panel. Interleave its last eight copies with
// the preceding panel's MMA commits. A rejection returns immediately, before
// a waiter can park on an expectation that will never be satisfied.
.macro copy_one
    lwu t0, 0(s8)
    op 0, 5, s7, t0
    addi s8, s8, 4
    addi s7, s7, 1024
.endm
.Ltraverse:
    li s5, 0                         // panel j
    li s6, 0x5000                    // current raw buffer
    li s7, 0xa05000                  // slot 4, local pool
    li s8, 0x0800d400
    li s10, 0                        // even number of commits per traversal
    li t0, 4
    li t1, 16384
    expect t0, t1
    li t1, 16
.Linitial:
    copy_one
    addi t1, t1, -1
    bnez t1, .Linitial
.Lpanel:
    li t0, 4
    wait_phase t0, s9
    li a7, 0
    li t1, 39
    beq s5, t1, .Lcompute
    li t1, 16384
    expect t0, t1
    li t1, 0xe000
    sub s7, t1, s6                   // alternate raw offset
    sltiu t1, s5, 7
    li t2, 0xa1
    sub t2, t2, t1                   // next panel uses descriptor 0 or 1
    slli t2, t2, 16
    or s7, s7, t2
    li t1, 8
.Learly:
    copy_one
    addi t1, t1, -1
    bnez t1, .Learly
    li a7, 8
.Lcompute:
    add a5, s3, s6
    li a3, 0x0800d000
    bnez s4, .Lpv_init

    // QK. The two lane quartets copy adjacent rows, one doubleword per
    // lane. The packed tile is a 16x16 BF16 B.
    andi t0, gp, 3
    slli t0, t0, 3
    srli t1, gp, 2
    slli t2, t1, 10
    slli t1, t1, 5
    add a5, a5, t2
    add a5, a5, t0
    add a3, a3, t1
    add a3, a3, t0
    slli a0, s5, 28                  // D cell index = 16*j
    li a1, 0x400002000               // group 1 adds 1024 cells and 8192 B
    li a2, 0x1d000                   // N16, no accumulation
    li a4, 32
    li a6, 2048
    // Load the following tile into registers during the current MMA. The
    // packed B buffer itself is not touched until both groups have committed.
    .macro qk_load
        mv t0, a5
        .irp fr,f0,f1,f2,f3,f4,f5,f6,f7
            fld \fr, 0(t0)
            add t0, t0, a6
        .endr
    .endm
    qk_load
.Lqk_tile:
    fsd f0,   0(a3)
    fsd f1,  64(a3)
    fsd f2, 128(a3)
    fsd f3, 192(a3)
    fsd f4, 256(a3)
    fsd f5, 320(a3)
    fsd f6, 384(a3)
    fsd f7, 448(a3)
    j .Lissue

.Lpv_init:
    // PV. Lane r owns feature pairs at 2r+16u. The two quartets start eight
    // tokens apart to limit each bank to two halfword stores.
    // Exchanges below flip the token half while retaining feature order.
    slli t0, gp, 2
    add a5, a5, t0
    slli t0, gp, 6
    add a3, a3, t0
    srli t0, gp, 2
    slli t1, t0, 13
    add a5, a5, t1
    slli t2, t0, 4
    add a3, a3, t2
    li t3, 8192
    slli t1, t1, 1
    sub t4, t3, t1
    srai t5, t4, 9
    slli a0, s5, 8                   // probability panel j
    li a1, 0x200002800               // group 1 adds 512 cells and 10240 B
    snez a2, s5
    slli a2, a2, 21
    li t0, 0x2d000
    or a2, a2, t0
    li a4, 16
    li a6, 2048
.Lpv_tile:
    mv t0, a5
    mv t1, a3
    .irp part,0,1
        .if \part
            add t0, a5, t4
            add t1, a3, t5
        .endif
        .irp off,0,4,8,12
            .irp half,0,32
                lw t2, \half(t0)
                sh t2, 16*\half+\off(t1)
                srliw t2, t2, 16
                sh t2, 16*\half+\off+32(t1)
                lw t2, 1024+\half(t0)
                sh t2, 16*\half+\off+2(t1)
                srliw t2, t2, 16
                sh t2, 16*\half+\off+34(t1)
            .endr
            .if \off != 12
                add t0, t0, a6
            .endif
        .endr
    .endr
.Lissue:
    op 1, 6, zero, zero
    op 0, 0, a0, a2
    add t0, a0, a1
    op 0, 0, t0, a2
    li t1, 5
    op 0, 1, t1, zero
    beqz a7, .Ljoin
    copy_one
    addi a7, a7, -1
.Ljoin:
    addi a4, a4, -1
    beqz a4, .Llast_tile
    bnez s4, .Lpv_advance
    addi a5, a5, 32
    addi a0, a0, 256
    li a2, 0x21d000
    qk_load
    wait_phase t1, s10
    xori s10, s10, 1
    j .Lqk_tile
.Lpv_advance:
    addi a5, a5, 64
    li t0, 0x20000000
    add a0, a0, t0
    wait_phase t1, s10
    xori s10, s10, 1
    j .Lpv_tile
.Llast_tile:
    wait_phase t1, s10
    xori s10, s10, 1
.Lnext_panel:
    li t1, 0xe000
    sub s6, t1, s6
    addi s5, s5, 1
    li t0, 40
    bne s5, t0, .Lpanel
    jr s11

// Advance the window cursor over 32 windows in the first row group and
// eight in the second. Every control operand is uniform across the warp.
.macro start_pass
    slli s5, s4, 17
    li s6, 40
.endm
.macro next_window target
    addi s5, s5, 16
    addi s6, s6, -1
    li t0, 8
    bne s6, t0, 1f
    li t0, 0xfe00
    add s5, s5, t0
1:  bnez s6, \target
.endm

// Four independent reductions in parallel. For x <= -104, the reduced
// polynomial times 2^-150 rounds to zero. Clamping there before conversion
// also handles a difference that overflows to negative infinity. Split
// 2^n into 2^(n+126) and 2^-126 so only the final product can underflow.
.macro horner a, b, c, d, coeff
    fmadd.s f16, f16, \a, \coeff
    fmadd.s f17, f17, \b, \coeff
    fmadd.s f18, f18, \c, \coeff
    fmadd.s f19, f19, \d, \coeff
.endm
.macro exp4 a, b, c, d, sink=0
    .if !\sink
        .irp v,\a,\b,\c,\d
            fmul.s \v, \v, f22
        .endr
    .endif
    fmv.w.x f16, s7
    fmv.w.x f17, s8
    .irp v,\a,\b,\c,\d
        fsub.s \v, \v, f20
    .endr
    .irp v,\a,\b,\c,\d
        fmax.s \v, \v, f17
    .endr
    fmul.s f17, \a, f16
    fmul.s f18, \b, f16
    fmul.s f19, \c, f16
    fmul.s f16, \d, f16
    .irp v,f17,f18,f19,f16
        fsub.s \v, \v, f30
    .endr
    fcvt.w.s a0, f17, rtz
    fcvt.w.s a1, f18, rtz
    fcvt.w.s a2, f19, rtz
    fcvt.w.s a3, f16, rtz
    fcvt.s.w f16, a0
    fcvt.s.w f17, a1
    fcvt.s.w f18, a2
    fcvt.s.w f19, a3
    .irp coeff,f23,f24
        fmadd.s \a, f16, \coeff, \a
        fmadd.s \b, f17, \coeff, \b
        fmadd.s \c, f18, \coeff, \c
        fmadd.s \d, f19, \coeff, \d
    .endr
    fmadd.s f16, f25, \a, f26
    fmadd.s f17, f25, \b, f26
    fmadd.s f18, f25, \c, f26
    fmadd.s f19, f25, \d, f26
    .irp v,a0,a1,a2,a3
        addi \v, \v, 253
        slli \v, \v, 23
    .endr
    horner \a, \b, \c, \d, f27
    horner \a, \b, \c, \d, f28
    horner \a, \b, \c, \d, f29
    horner \a, \b, \c, \d, f30
    horner \a, \b, \c, \d, f31
    horner \a, \b, \c, \d, f31
    fmv.w.x \a, a0
    fmv.w.x \b, a1
    fmv.w.x \c, a2
    fmv.w.x \d, a3
    fmul.s \a, \a, f16
    fmul.s \b, \b, f17
    fmul.s \c, \c, f18
    fmul.s \d, \d, f19
    fmv.w.x f16, s10
    .irp v,\a,\b,\c,\d
        fmul.s \v, \v, f16
    .endr
    fadd.s f21, f21, \a
    .if !\sink
        fadd.s f21, f21, \b
        fadd.s f21, f21, \c
        fadd.s f21, f21, \d
    .endif
.endm

// Round adjacent FP32 values to BF16 with ties to even. Pack the lower
// dimension in the low half. Integer moves from FP32 are sign-extended.
.macro pair_store lo, hi, offset
    fmv.x.w t0, \lo
    fmv.x.w t1, \hi
    srliw t2, t0, 16
    srliw t3, t1, 16
    andi t2, t2, 1
    andi t3, t3, 1
    add t0, t0, a6
    add t1, t1, a6
    add t0, t0, t2
    add t1, t1, t3
    srliw t0, t0, 16
    and t1, t1, a7
    or t0, t0, t1
    sw t0, \offset(s9)
.endm
.macro pack_window stride
    pair_store f0,  f1,  0
    pair_store f2,  f3,  1*\stride
    pair_store f4,  f5,  2*\stride
    pair_store f6,  f7,  3*\stride
    pair_store f8,  f9,  4*\stride
    pair_store f10, f11, 5*\stride
    pair_store f12, f13, 6*\stride
    pair_store f14, f15, 7*\stride
.endm

csa_softmax:
    li s4, 0
.Lgroup:
    slli s11, s4, 5
    add s11, s11, s0
    start_pass
    li t0, 0xff800000
    .irp v,f16,f17,f18,f19,f20,f21,f22,f23
        fmv.w.x \v, t0
    .endr
.Lmax:
    op 0, 6, s5, zero
    fmax.s f16, f16, f0
    fmax.s f17, f17, f1
    fmax.s f18, f18, f2
    fmax.s f19, f19, f3
    fmax.s f20, f20, f4
    fmax.s f21, f21, f5
    fmax.s f22, f22, f6
    fmax.s f23, f23, f7
    fmax.s f16, f16, f8
    fmax.s f17, f17, f9
    fmax.s f18, f18, f10
    fmax.s f19, f19, f11
    fmax.s f20, f20, f12
    fmax.s f21, f21, f13
    fmax.s f22, f22, f14
    fmax.s f23, f23, f15
    next_window .Lmax
    fmax.s f16, f16, f20
    fmax.s f17, f17, f21
    fmax.s f18, f18, f22
    fmax.s f19, f19, f23
    flit f22, 0x3d3504f3
    fmax.s f16, f16, f18
    fmax.s f17, f17, f19
    flw f19, 0(s11)
    fmax.s f20, f16, f17
    // Positive scale is monotone, so scale the maximum only once.
    fmul.s f20, f20, f22
    fmv.w.x f21, zero
    fmax.s f20, f20, f19
    li s7, 0x3fb8aa3b
    li s8, 0xc2d00000
    li s10, 0x00800000
    flit f23, 0xbf317200
    flit f24, 0xb5bfbe8e
    flit f25, 0x39500d01
    flit f26, 0x3ab60b61
    flit f27, 0x3c088889
    flit f28, 0x3d2aaaab
    flit f29, 0x3e2aaaab
    flit f30, 0x3f000000
    flit f31, 0x3f800000
    start_pass
.Lexponential:
    op 0, 6, s5, zero
    exp4 f0,  f1,  f2,  f3
    exp4 f4,  f5,  f6,  f7
    exp4 f8,  f9,  f10, f11
    exp4 f12, f13, f14, f15
    op 0, 7, s5, zero
    next_window .Lexponential
    flw f0, 0(s11)
    fmv.s f1, f0
    fmv.s f2, f0
    fmv.s f3, f0
    exp4 f0, f1, f2, f3, 1

    // Base-two LSE from the FP32 sum, using the prescribed atanh series.
    fmv.x.w t0, f21
    srliw t1, t0, 23
    addi t1, t1, -127
    fcvt.s.w f16, t1
    li t1, 0x007fffff
    and t0, t0, t1
    li t1, 0x3f800000
    or t0, t0, t1
    fmv.w.x f17, t0
    fsub.s f18, f17, f31
    fadd.s f19, f17, f31
    fdiv.s f18, f18, f19
    flit f23, 0x3d888889
    flit f24, 0x3d9d89d9
    flit f25, 0x3dba2e8c
    flit f26, 0x3de38e39
    flit f27, 0x3e124925
    flit f28, 0x3e4ccccd
    flit f29, 0x3eaaaaab
    flit f30, 0x3f317218
    fmul.s f19, f18, f18
    fadd.s f18, f18, f18
    .irp v,f24,f25,f26,f27,f28,f29,f31
        fmadd.s f23, f23, f19, \v
    .endr
    fmul.s f18, f18, f23
    fmadd.s f18, f16, f30, f18
    fadd.s f18, f20, f18
    fdiv.s f18, f18, f30
    li t0, 0x0800f000
    slli t1, gp, 2
    add t0, t0, t1
    slli t1, s4, 5
    add t0, t0, t1
    fsw f18, 0(t0)

    start_pass
    li s9, 0x2800
    mul s9, s9, s4
    add s9, s9, s3
    slli t0, gp, 5
    add s9, s9, t0
    li a6, 0x7fff
    li a7, -65536
.Lnormalize:
    op 0, 6, s5, zero
    .irp v,f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13,f14,f15
        fdiv.s \v, \v, f21
    .endr
    pack_window 4
    addi s9, s9, 256
    next_window .Lnormalize
    addi s4, s4, 1
    li t0, 2
    bne s4, t0, .Lgroup

csa_pv:
    op 1, 6, zero, zero
    li s4, 1
    jal s11, .Ltraverse

csa_output:
    li s11, 0x0800f000
    slli t0, gp, 2
    add s11, s11, t0
    lw t0, 0(s11)
    sw t0, 0(s2)
    li a6, 0x7fff
    li a7, -65536
    li s4, 0
.Lout_group:
    slli s5, s4, 16
    slli t0, s4, 5
    add s9, s1, t0
    li s6, 32
.Lout_window:
    op 0, 6, s5, zero
    pack_window 64
    addi s9, s9, 512
    addi s5, s5, 16
    addi s6, s6, -1
    bnez s6, .Lout_window
    addi s4, s4, 1
    li t0, 2
    bne s4, t0, .Lout_group
    lw t0, 32(s11)
    sw t0, 32(s2)
    addi s0, s0, 64
    addi s2, s2, 64
    li t0, 16384
    add s1, s1, t0
    add tp, tp, t0
    li t0, ATTN_BATCHES * 16384
    bne tp, t0, csa_qk
csa_attention_done:
    li a0, 0
    ret
