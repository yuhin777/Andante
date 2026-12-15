// Scalar arithmetic follows the ordered CSA approximations. s7 selects
// the scratch group, sp addresses the maximum of the current lane. t4
// carries the return PC. Softmax preserves the pending PV descriptors.
.globl csa_softmax, csa_output
// exp2 on nonpositive arguments. Reduce to a nearest integer exponent,
// evaluate exp(r*ln(2)) by fused Horner steps, scale in two exact powers.
.macro init_exp
    flit f23, 0xc3160000
    flit f24, 0x3f317218
    flit f25, 0x39500d01
    flit f26, 0x3ab60b61
    flit f27, 0x3c088889
    flit f28, 0x3d2aaaab
    flit f29, 0x3e2aaaab
    flit f30, 0x3f000000
    flit f31, 0x3f800000
    li s10, 0x00800000
.endm
.macro exp2 x
    fmax.s \x, \x, f23
    fcvt.w.s t0, \x, rne
    fcvt.s.w f16, t0
    fsub.s \x, \x, f16
    addi t0, t0, 253
    slli t0, t0, 23
    fmul.s \x, \x, f24
    fmv.w.x f17, t0
    fmv.w.x f18, s10
    fmadd.s f16, f25, \x, f26
    .irp c,f27,f28,f29,f30,f31,f31
    fmadd.s f16, f16, \x, \c
    .endr
    fmul.s \x, f16, f17
    fmul.s \x, \x, f18
.endm
#if CSA_EXP8
// Each of the eight chains keeps the original per-element Horner order.
// f16..f23 first hold the rounded integer as FP32, then the polynomial.
// The integer exponents live in a0..a3 and t0..t3 until conversion to a
// power-of-two factor. The final product uses the exact 2^-126 as before.
.macro exp8 a, b, c, d, e, f, g, h
    fcvt.w.s a0, \a, rne
    fcvt.w.s a1, \b, rne
    fcvt.w.s a2, \c, rne
    fcvt.w.s a3, \d, rne
    fcvt.w.s t0, \e, rne
    fcvt.w.s t1, \f, rne
    fcvt.w.s t2, \g, rne
    fcvt.w.s t3, \h, rne
    fcvt.s.w f16, a0
    fcvt.s.w f17, a1
    fcvt.s.w f18, a2
    fcvt.s.w f19, a3
    fcvt.s.w f20, t0
    fcvt.s.w f21, t1
    fcvt.s.w f22, t2
    fcvt.s.w f23, t3
    fsub.s \a, \a, f16
    fsub.s \b, \b, f17
    fsub.s \c, \c, f18
    fsub.s \d, \d, f19
    fsub.s \e, \e, f20
    fsub.s \f, \f, f21
    fsub.s \g, \g, f22
    fsub.s \h, \h, f23
    .irp v,\a,\b,\c,\d,\e,\f,\g,\h
    fmul.s \v, \v, f24
    .endr
    fmadd.s f16, f25, \a, f26
    fmadd.s f17, f25, \b, f26
    fmadd.s f18, f25, \c, f26
    fmadd.s f19, f25, \d, f26
    fmadd.s f20, f25, \e, f26
    fmadd.s f21, f25, \f, f26
    fmadd.s f22, f25, \g, f26
    fmadd.s f23, f25, \h, f26
    .irp v,a0,a1,a2,a3,t0,t1,t2,t3
    addi \v, \v, 253
    slli \v, \v, 23
    .endr
    .irp coeff,f27,f28,f29,f30,f31,f31
    fmadd.s f16, f16, \a, \coeff
    fmadd.s f17, f17, \b, \coeff
    fmadd.s f18, f18, \c, \coeff
    fmadd.s f19, f19, \d, \coeff
    fmadd.s f20, f20, \e, \coeff
    fmadd.s f21, f21, \f, \coeff
    fmadd.s f22, f22, \g, \coeff
    fmadd.s f23, f23, \h, \coeff
    .endr
    fmv.w.x \a, a0
    fmv.w.x \b, a1
    fmv.w.x \c, a2
    fmv.w.x \d, a3
    fmv.w.x \e, t0
    fmv.w.x \f, t1
    fmv.w.x \g, t2
    fmv.w.x \h, t3
    fmul.s \a, \a, f16
    fmul.s \b, \b, f17
    fmul.s \c, \c, f18
    fmul.s \d, \d, f19
    fmul.s \e, \e, f20
    fmul.s \f, \f, f21
    fmul.s \g, \g, f22
    fmul.s \h, \h, f23
    fmv.w.x f16, s10
    .irp v,\a,\b,\c,\d,\e,\f,\g,\h
    fmul.s \v, \v, f16
    .endr
.endm
#else
.macro exp4 a, b, c, d
    .irp v,\a,\b,\c,\d
    fmax.s \v, \v, f23
    .endr
    fcvt.w.s a0, \a, rne
    fcvt.w.s a1, \b, rne
    fcvt.w.s a2, \c, rne
    fcvt.w.s a3, \d, rne
    fcvt.s.w f16, a0
    fcvt.s.w f17, a1
    fcvt.s.w f18, a2
    fcvt.s.w f19, a3
    fsub.s \a, \a, f16
    fsub.s \b, \b, f17
    fsub.s \c, \c, f18
    fsub.s \d, \d, f19
    .irp v,\a,\b,\c,\d
    fmul.s \v, \v, f24
    .endr
    fmadd.s f16, f25, \a, f26
    fmadd.s f17, f25, \b, f26
    fmadd.s f18, f25, \c, f26
    fmadd.s f19, f25, \d, f26
    .irp v,a0,a1,a2,a3
    addi \v, \v, 253
    slli \v, \v, 23
    .endr
    .irp coeff,f27,f28,f29,f30,f31,f31
    fmadd.s f16, f16, \a, \coeff
    fmadd.s f17, f17, \b, \coeff
    fmadd.s f18, f18, \c, \coeff
    fmadd.s f19, f19, \d, \coeff
    .endr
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
.endm
#endif

csa_softmax:
    slli s4, s7, 7
    flit f20, 0xff800000
    flw f21, 0(sp)
    flit f22, 0x3d8293ee
.Lpeak:
    op 0, 6, s4, zero
    fmax.s f0, f0, f8
    fmax.s f1, f1, f9
    fmax.s f2, f2, f10
    fmax.s f3, f3, f11
    fmax.s f4, f4, f12
    fmax.s f5, f5, f13
    fmax.s f6, f6, f14
    fmax.s f7, f7, f15
    fmax.s f0, f0, f4
    fmax.s f1, f1, f5
    fmax.s f2, f2, f6
    fmax.s f3, f3, f7
    fmax.s f0, f0, f2
    fmax.s f1, f1, f3
    fmax.s f0, f0, f1
    fmax.s f20, f20, f0
    addi s4, s4, 16
    slli t0, s7, 7
    addi t0, t0, 64
    bne s4, t0, .Lpeak
    fmul.s f20, f20, f22
    fmax.s f20, f20, f21
    fsw f20, 0(sp)
    fsub.s f21, f21, f20
    init_exp
    exp2 f21
    fsw f21, 32(sp)
    slli s4, s7, 7
    addi s5, s4, 64
    addi s6, sp, -256
.Lprobability:
    op 0, 6, s4, zero
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmul.s f\i, f\i, f22
    .endr
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fsub.s f\i, f\i, f20
    .endr
#if CSA_EXP8
    // Clamp all sixteen differences while f23 still contains the floor.
    // Save max and alpha as exact bits. t4 is the caller's link register.
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmax.s f\i, f\i, f23
    .endr
    fmv.x.w t5, f20
    fmv.x.w t6, f21
    exp8 f0, f1, f2, f3, f4, f5, f6, f7
    exp8 f8, f9, f10, f11, f12, f13, f14, f15
    fmv.w.x f20, t5
    fmv.w.x f21, t6
    flit f22, 0x3d8293ee
    flit f23, 0xc3160000
#else
    exp4 f0, f1, f2, f3
    exp4 f4, f5, f6, f7
    exp4 f8, f9, f10, f11
    exp4 f12, f13, f14, f15
#endif
    op 0, 7, s5, zero
    flw f16, 0(s6)
    flw f17, 32(s6)
    fadd.s f0, f0, f1
    fadd.s f2, f2, f3
    fadd.s f4, f4, f5
    fadd.s f6, f6, f7
    fadd.s f8, f8, f9
    fadd.s f10, f10, f11
    fadd.s f12, f12, f13
    fadd.s f14, f14, f15
    fmul.s f16, f16, f21
    fmul.s f17, f17, f21
    fadd.s f0, f0, f2
    fadd.s f4, f4, f6
    fadd.s f8, f8, f10
    fadd.s f12, f12, f14
    fadd.s f0, f0, f4
    fadd.s f8, f8, f12
    fadd.s f16, f16, f0
    fadd.s f17, f17, f8
    fsw f16, 0(s6)
    fsw f17, 32(s6)
    addi s6, s6, 64
    addi s4, s4, 16
    addi s5, s5, 16
    slli t0, s7, 7
    addi t0, t0, 64
    bne s4, t0, .Lprobability
    op 1, 6, zero, zero
    jr t4

// log2(x) = exponent + 2*atanh((u-1)/(u+1))*log2(e), u in [1,2).
// The sink-only path selects the sink explicitly when all masses vanish.
.macro log2 x
    // All inputs lie in (0,640]. An exact factor of 2^23 normalizes
    // even the smallest subnormal without overflowing any finite total.
    flit f10, 0x4b000000
    fmul.s f10, \x, f10, rne
    fmv.x.w t0, f10
    srliw t1, t0, 23
    addi t1, t1, -150
    fcvt.s.w f10, t1
    li t1, 0x007fffff
    and t0, t0, t1
    li t1, 0x3f800000
    or t0, t0, t1
    fmv.w.x f11, t0
    fsub.s f12, f11, f31
    fadd.s f13, f11, f31
    fdiv.s f12, f12, f13
    flit f14, 0x3d888889
    fmul.s f13, f12, f12
    fadd.s f12, f12, f12
    .irp value,0x3d9d89d9,0x3dba2e8c,0x3de38e39,0x3e124925,0x3e4ccccd,0x3eaaaaab
    flit f15, \value
    fmadd.s f14, f14, f13, f15
    .endr
    fmadd.s f14, f14, f13, f31
    fmul.s f12, f12, f14
    fmadd.s \x, f12, f22, f10
.endm

.macro bf16_pair lo, hi, off, stride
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
    and t0, t0, s4                 // Sink-only lanes always emit +0
    sw t0, (\off*\stride)(s9)
.endm
.macro bf16_window stride
    bf16_pair f0, f1, 0, \stride
    bf16_pair f2, f3, 1, \stride
    bf16_pair f4, f5, 2, \stride
    bf16_pair f6, f7, 3, \stride
    bf16_pair f8, f9, 4, \stride
    bf16_pair f10, f11, 5, \stride
    bf16_pair f12, f13, 6, \stride
    bf16_pair f14, f15, 7, \stride
.endm

csa_output:
    init_exp
    flit f22, 0x3fb8aa3b
    flw f20, 0(sp)
    fmv.w.x f21, zero
    .irp i,0,1,2,3,4,5,6,7
    flw f\i, (32*\i-256)(sp)
    .endr
    .irp i,0,1,2,3,4,5,6,7
    fadd.s f21, f21, f\i
    .endr
    li t0, SINK
    add t0, t0, s0
    add t0, t0, tp
    slli t1, s11, 5
    add t0, t0, t1
    flw f0, 0(t0)
    fmul.s f0, f0, f22
    fmv.w.x f3, zero
    fsub.s f1, f20, f0
    fsub.s f2, f0, f20
    fmin.s f1, f1, f3
    fmin.s f2, f2, f3
    exp2 f1
    exp2 f2
    // A vanished token mass can coincide with a sink far below the
    // running floor. Use a benign total for division and log2 on those
    // lanes, then select zero and the original sink with the saved mask.
    fmv.x.w t0, f21
    snez s4, t0
    neg s4, s4
    fmv.x.w t1, f31
    xor t0, t0, t1
    and t0, t0, s4
    xor t0, t0, t1
    fmv.w.x f21, t0
    fmadd.s f2, f21, f1, f2
    fdiv.s f4, f1, f2
    fmv.x.w t0, f4
    and t0, t0, s4
    fmv.w.x f19, t0
    log2 f21
    fadd.s f21, f21, f20
    fsub.s f1, f0, f21
    fabs.s f1, f1
    fneg.s f1, f1
    exp2 f1
    fadd.s f1, f1, f31
    log2 f1
    fmax.s f21, f21, f0
    fadd.s f21, f21, f1
    fmv.x.w t0, f21
    fmv.x.w t1, f0
    xor t0, t0, t1
    and t0, t0, s4
    xor t0, t0, t1
    li t1, LSE
    add t1, t1, s0
    slli t2, s1, 8
    add t1, t1, t2
    add t1, t1, tp
    slli t2, s11, 5
    add t1, t1, t2
    sw t0, 0(t1)
    li s9, OUTPUT
    add s9, s9, s0
    slli t0, s1, 16
    add s9, s9, t0
    add s9, s9, tp
    slli t0, s11, 13
    add s9, s9, t0
    li a6, 0x7fff
    li a7, -65536
    srli s5, s7, 10
    addi s5, s5, 1
    slli s5, s5, 16
    addi t5, s5, 512
.Lwrite:
    op 0, 6, s5, zero
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmul.s f\i, f\i, f19
    .endr
    bf16_window 32
    addi s9, s9, 256
    addi s5, s5, 16
    bne s5, t5, .Lwrite
    jr t4
