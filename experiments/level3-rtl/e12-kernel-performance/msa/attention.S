// Common BF16 attention consumer for OpenBPU4 MiniMax MSA (H_attn=8, D=128).
// Compiled identically across native, serial IDX, overlapped IDX, and KV sharing
// modes (depends only on ROWS and K_SEL).
// ABI: a0 = id_smem_ptr, a1 = job_id, a2 = lane, a3 = ddr_base, a4 = q0, a5 = pool_base.
// Returns a0 = 0 on success, 1 on async error; preserves ra.
#include "msa.h"
#ifndef K_SEL
#define K_SEL 4
#endif
#if K_SEL < 1 || K_SEL > 16
#error K_SEL must be between 1 and 16
#endif

.section .text.attention,"ax",@progbits
.option norvc
.option norelax

.equ BIND, (1 << 23)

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
.macro desc base_reg, bytes_expr, lines, slot
    li t1, (((\bytes_expr) / 64) << 16) | (\lines << 6) | \slot
    op 0, 4, \base_reg, t1
.endm

// Stable exponential across four FP32 registers (matching stable_exp.h).
// Clobbers a0..a3, t5, f16..f19; reads f20 (peak), s7 (1/ln2), s8 (-104.0), f23..f31.
// Reads f22 (1/sqrt(128)) if scale != 0; accumulates into f21 if add_s != 0.
.macro horner a, b, c, d, coeff
    fmadd.s f16, f16, \a, \coeff
    fmadd.s f17, f17, \b, \coeff
    fmadd.s f18, f18, \c, \coeff
    fmadd.s f19, f19, \d, \coeff
.endm
.macro exp4 a, b, c, d, scale=1, add_s=1
    .if \scale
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
    lui t5, 0x800
    fmv.w.x f16, t5
    .irp v,\a,\b,\c,\d
        fmul.s \v, \v, f16
    .endr
    .if \add_s
        fadd.s f21, f21, \a
        fadd.s f21, f21, \b
        fadd.s f21, f21, \c
        fadd.s f21, f21, \d
    .endif
.endm

// Round adjacent FP32 values to BF16 (RNE) and store packed 32-bit word to offset(base).
// Reads a6 = 0x7fff, a7 = -65536; clobbers t0..t3.
.macro pair_store lo, hi, offset, base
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
    sw t0, \offset(\base)
.endm
.macro pack_window stride, base
    pair_store f0,  f1,  0, \base
    pair_store f2,  f3,  1*\stride, \base
    pair_store f4,  f5,  2*\stride, \base
    pair_store f6,  f7,  3*\stride, \base
    pair_store f8,  f9,  4*\stride, \base
    pair_store f10, f11, 5*\stride, \base
    pair_store f12, f13, 6*\stride, \base
    pair_store f14, f15, 7*\stride, \base
.endm

.globl msa_attention, msa_row_start, msa_qk, msa_softmax, msa_pv, msa_combine, msa_output, msa_attention_done
msa_attention:
    mv s3, a0                      // id_smem_ptr
    mv gp, a2                      // lane (0..7)
    li sp, 0x08000000
    andi s1, a4, 127               // q_local_base = q0 & 127
    srli s5, a4, 7                 // b = q0 >> 7
    li t0, 15
    bleu s5, t0, 1f
    mv s5, t0                      // forced_idx = min(15, b)
1:
    // Output base for (job_id, lane). Keep q_bytes = job_id * ROWS * 2048 in t3.
    li t0, (ROWS * 2048)
    mul t3, a1, t0
    li t1, MSA_OUT_BF16
    add s0, a3, t1
    add s0, s0, t3
    slli t1, gp, 2
    add s0, s0, t1

    // Barriers: slot 4 for DXA, slot 5 for MMA commit.
    li t0, 4
    li t1, 1
    op 1, 0, t0, t1
    li t0, 5
    op 1, 0, t0, t1
    li s10, 0

    // DXA descriptors:
    //   0: Q_bf16 for this job (ROWS * 2048 B, 16 lines per row)
    //   1: pool K_bf16 (129 blocks * 32768 B, 64 lines per 8192 B panel)
    //   2: pool V_bf16 (129 blocks * 32768 B, 64 lines per 8192 B panel)
    li t2, MSA_Q_BF16
    add t2, a3, t2
    add t2, t2, t3                 // + job_id * ROWS * 2048
    desc t2, (ROWS * 2048), 16, 0
    li t2, MSA_POOL_K_BF16
    add t2, a5, t2
    desc t2, (129 * 32768), 64, 1
    li t2, MSA_POOL_V_BF16
    add t2, a5, t2
    desc t2, (129 * 32768), 64, 2

    // Load read-only softmax/exp constants once for the job.
    li s7, 0x3fb8aa3b              // 1 / ln(2)
    li s8, 0xc2d00000              // -104.0f
    flit f22, 0x3db504f3           // 1 / sqrt(128)
    flit f23, 0xbf317200
    flit f24, 0xb5bfbe8e
    flit f25, 0x39500d01
    flit f26, 0x3ab60b61
    flit f27, 0x3c088889
    flit f28, 0x3d2aaaab
    flit f29, 0x3e2aaaab
    flit f30, 0x3f000000
    flit f31, 0x3f800000

    li tp, 0                       // r_q = 0..ROWS-1

msa_row_start:
    // Fetch 2048 B BF16 Q for row r_q into SMEM 0x0000.
    li t0, 4
    li t1, 2048
    expect t0, t1
    li t1, (BIND | (4 << 19))      // desc 0, bar 4, SMEM 0x0000
    slli t2, tp, 11                // 2048 * r_q
    op 0, 5, t1, t2
    li t0, 4
    wait_phase t0, s9

    li s2, 0                       // k_sel = 0..K_SEL-1

.Lblock_loop:
    // Read selected block ID from id_smem_ptr + 64 * r_q.
    slli t0, tp, 6
    add t0, s3, t0
    li t1, (K_SEL - 1)
    mv t2, s2
    bne s2, t1, 1f
    mv t2, s5                      // forced_idx for causal final slot
1:
    slli t2, t2, 2
    add t0, t0, t2
    lwu t0, 0(t0)
    slli s4, t0, 15                // 32768 * blk_id

msa_qk:
    li t0, 4
    li t1, 8192
    expect t0, t1
    li t1, (BIND | (4 << 19) | (1 << 16) | 0x2000)
    op 0, 5, t1, s4
    li s11, 0x2000
    li s6, 0                       // panel a = 0..3
.Lqk_panel:
    li t0, 4
    wait_phase t0, s9
    beqz s6, .Lqk_no_prev
    li t0, 5
    wait_phase t0, s10
    xori s10, s10, 1
.Lqk_no_prev:
    li t0, 3
    beq s6, t0, .Lqk_no_next
    li t0, 4
    li t1, 8192
    expect t0, t1
    li t1, 0x6000
    sub t1, t1, s11
    li t2, (BIND | (4 << 19) | (1 << 16))
    or t1, t1, t2
    addi t2, s6, 1
    slli t2, t2, 13
    add t2, t2, s4
    op 0, 5, t1, t2
.Lqk_no_next:
    slli a0, s6, 5                 // d_col = 32 * a
    slli a0, a0, 24                // d_rg = 0, a_addr = 0
    li t0, (2 << 16)               // fmt = 0 (BF16), n_code = 2 (N32), a_tmem = 0
    or a1, s11, t0                 // b_offset = s11
    op 0, 0, a0, a1                // k = 0 (accum = 0)
    li t0, (1 << 21)
    or a1, a1, t0                  // accum = 1 for k = 1..7
    .rept 7
    addi a0, a0, 256
    addi a1, a1, 1024
    op 0, 0, a0, a1
    .endr
    li t0, 5
    op 0, 1, t0, zero              // MMA_COMMIT(5)
    li t1, 0x6000
    sub s11, t1, s11
    addi s6, s6, 1
    li t0, 4
    bne s6, t0, .Lqk_panel
    li t0, 5
    wait_phase t0, s10
    xori s10, s10, 1

msa_softmax:
    // Set causal limit a5 in 0..127: 127 for historical blocks, q_local for final block.
    li t0, (K_SEL - 1)
    li a5, 127
    bne s2, t0, 1f
    add a5, s1, tp
1:
    // Pass 1: max raw logit over tokens 0..a5 across 8 TMEM windows (cols 0..112).
    li t0, 0xff800000
    fmv.w.x f20, t0
    li s6, 0                       // window w = 0..7
.Lsm_max_win:
    slli t0, s6, 4                 // t_lo = 16 * w
    bltu a5, t0, .Lsm_max_done     // a5 < t_lo -> remaining windows are empty
    op 0, 6, t0, zero              // LD16 into f0..f15
    sub a4, a5, t0                 // a5 - t_lo >= 0
    li t1, 15
    bgeu a4, t1, .Lsm_max_full
    addi a4, a4, 1                 // n_vis in 1..15
    fmax.s f20, f20, f0
    .irp i,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    li t1, \i
    bgeu t1, a4, .Lsm_max_done
    fmax.s f20, f20, f\i
    .endr
    j .Lsm_max_done
.Lsm_max_full:
    fmax.s f0,  f0,  f8
    fmax.s f1,  f1,  f9
    fmax.s f2,  f2,  f10
    fmax.s f3,  f3,  f11
    fmax.s f4,  f4,  f12
    fmax.s f5,  f5,  f13
    fmax.s f6,  f6,  f14
    fmax.s f7,  f7,  f15
    fmax.s f0,  f0,  f4
    fmax.s f1,  f1,  f5
    fmax.s f2,  f2,  f6
    fmax.s f3,  f3,  f7
    fmax.s f0,  f0,  f2
    fmax.s f1,  f1,  f3
    fmax.s f20, f20, f0
    fmax.s f20, f20, f1
    addi s6, s6, 1
    li t0, 8
    bne s6, t0, .Lsm_max_win
.Lsm_max_done:
    fmul.s f20, f20, f22           // m = max_raw * (1 / sqrt(128))

    // Pass 2: compute exp(x - m), accumulate denominator s in f21, and pack
    // unnormalized BF16 weights into SMEM 0x1000..0x1800 in M8N32K16 A layout.
    fmv.w.x f21, zero
    li a6, 0x7fff
    li a7, -65536
    li t4, 0x1000
    add t4, sp, t4
    slli t0, gp, 5
    add t4, t4, t0                 // SMEM 0x1000 + 32*lane
    li s6, 0
.Lsm_exp_win:
    slli t0, s6, 4
    bgeu a5, t0, .Lsm_exp_vis
    .irp k,0,1,2,3,4,5,6,7
    sw zero, (4*\k)(t4)
    .endr
    j .Lsm_exp_next
.Lsm_exp_vis:
    op 0, 6, t0, zero
    sub a4, a5, t0
    li t1, 15
    bgeu a4, t1, .Lsm_exp_full
    addi a4, a4, 1                 // n_vis in 1..15
    li t0, 0xff800000
    .irp i,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    li t1, \i
    bltu t1, a4, 1f
    fmv.w.x f\i, t0
1:
    .endr
    exp4 f0,  f1,  f2,  f3,  1, 0
    exp4 f4,  f5,  f6,  f7,  1, 0
    exp4 f8,  f9,  f10, f11, 1, 0
    exp4 f12, f13, f14, f15, 1, 0
    .irp i,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    li t1, \i
    bltu t1, a4, 1f
    fmv.w.x f\i, zero
1:
    .endr
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fadd.s f21, f21, f\i
    .endr
    pack_window 4, t4
    j .Lsm_exp_next
.Lsm_exp_full:
    exp4 f0,  f1,  f2,  f3,  1, 1
    exp4 f4,  f5,  f6,  f7,  1, 1
    exp4 f8,  f9,  f10, f11, 1, 1
    exp4 f12, f13, f14, f15, 1, 1
    pack_window 4, t4
.Lsm_exp_next:
    addi t4, t4, 256
    addi s6, s6, 1
    li t0, 8
    bne s6, t0, .Lsm_exp_win

msa_pv:
    op 1, 6, zero, zero            // FENCE.ASYNC.SMEM before MMA reads 0x1000
    li t0, 4
    li t1, 8192
    expect t0, t1
    li t1, (BIND | (4 << 19) | (2 << 16) | 0x2000)
    op 0, 5, t1, s4
    li s11, 0x2000
    li s6, 0                       // panel a = 0..3
.Lpv_panel:
    li t0, 4
    wait_phase t0, s9
    beqz s6, .Lpv_no_prev
    li t0, 5
    wait_phase t0, s10
    xori s10, s10, 1
.Lpv_no_prev:
    li t0, 3
    beq s6, t0, .Lpv_no_next
    li t0, 4
    li t1, 8192
    expect t0, t1
    li t1, 0x6000
    sub t1, t1, s11
    li t2, (BIND | (4 << 19) | (2 << 16))
    or t1, t1, t2
    addi t2, s6, 1
    slli t2, t2, 13
    add t2, t2, s4
    op 0, 5, t1, t2
.Lpv_no_next:
    // z = 0: 4 N32 slices (d_col = 128, 160, 192, 224). accum = (a != 0).
    slli t0, s6, 9
    li t1, 0x1000
    add a0, t1, t0                 // a_addr = 0x1000 + 512*a
    li t1, (128 << 24)
    or a0, a0, t1
    snez t0, s6
    slli t0, t0, 21
    li t1, (2 << 16)
    or t0, t0, t1
    or a1, s11, t0
    li t2, (32 << 24)
    .irp n,0,1,2,3
    op 0, 0, a0, a1
    .if \n != 3
    add a0, a0, t2
    addi a1, a1, 1024
    .endif
    .endr

    // z = 1: a_addr + 256, b_offset + 4096, accum = 1.
    slli t0, s6, 9
    li t1, 0x1100
    add a0, t1, t0
    li t1, (128 << 24)
    or a0, a0, t1
    li t0, 4096
    add a1, s11, t0
    li t0, ((1 << 21) | (2 << 16))
    or a1, a1, t0
    .irp n,0,1,2,3
    op 0, 0, a0, a1
    .if \n != 3
    add a0, a0, t2
    addi a1, a1, 1024
    .endif
    .endr

    li t0, 5
    op 0, 1, t0, zero              // MMA_COMMIT(5)
    li t1, 0x6000
    sub s11, t1, s11
    addi s6, s6, 1
    li t0, 4
    bne s6, t0, .Lpv_panel
    li t0, 5
    wait_phase t0, s10
    xori s10, s10, 1

msa_combine:
    li a6, 0x7fff
    li a7, -65536
    li t0, 0x7000
    add s11, sp, t0
    slli t0, gp, 2
    add s11, s11, t0               // SMEM (M, Z) base: 0(s11)=M, 32(s11)=Z
    li t0, 0x6000
    add t4, sp, t0
    slli t1, gp, 2
    add t4, t4, t1                 // SMEM Y base: 0x6000 + 4*lane

    bnez s2, .Lcomb_merge
    fsw f20, 0(s11)                // M = m
    fsw f21, 32(s11)               // Z = s
    li s6, 0
.Lcomb0_win:
    addi t0, s6, 8                 // TMEM col = 128 + 16*w = 16*(8+w)
    slli t0, t0, 4
    op 0, 6, t0, zero
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fdiv.s f\i, f\i, f21
    fmv.x.w t0, f\i
    srliw t1, t0, 16
    andi t1, t1, 1
    add t0, t0, a6
    add t0, t0, t1
    and t0, t0, a7
    fmv.w.x f\i, t0
    fmul.s f\i, f21, f\i
    fsw f\i, (32*\i)(t4)
    .endr
    addi t4, t4, 512
    addi s6, s6, 1
    li t0, 8
    bne s6, t0, .Lcomb0_win
    j .Lcomb_done

.Lcomb_merge:
    flw f0, 0(s11)                 // M_old
    fmv.s f1, f20                  // m
    fmax.s f20, f0, f1             // m_new = max(M_old, m)
    fsw f20, 0(s11)
    fmv.s f2, f20
    fmv.s f3, f20
    exp4 f0, f1, f2, f3, 0, 0      // f0 = alpha = exp(M_old - m_new), f1 = exp(m - m_new)
    fmv.s f17, f0                  // alpha
    fmul.s f18, f21, f1            // beta = s * exp(m - m_new)
    flw f16, 32(s11)               // Z_old
    fmul.s f19, f17, f16           // alpha * Z_old
    fadd.s f19, f19, f18           // alpha * Z_old + beta
    fsw f19, 32(s11)
    li s6, 0
.Lcombm_win:
    addi t0, s6, 8
    slli t0, t0, 4
    op 0, 6, t0, zero
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fdiv.s f\i, f\i, f21
    fmv.x.w t0, f\i
    srliw t1, t0, 16
    andi t1, t1, 1
    add t0, t0, a6
    add t0, t0, t1
    and t0, t0, a7
    fmv.w.x f\i, t0
    flw f16, (32*\i)(t4)
    fmul.s f16, f17, f16           // alpha * Y_old
    fmul.s f\i, f18, f\i           // beta * y
    fadd.s f\i, f16, f\i           // alpha * Y_old + beta * y
    fsw f\i, (32*\i)(t4)
    .endr
    addi t4, t4, 512
    addi s6, s6, 1
    li t0, 8
    bne s6, t0, .Lcombm_win

.Lcomb_done:
    addi s2, s2, 1
    li t0, K_SEL
    bne s2, t0, .Lblock_loop

msa_output:
    li a6, 0x7fff
    li a7, -65536
    li t0, 0x7000
    add t1, sp, t0
    slli t2, gp, 2
    add t1, t1, t2
    flw f21, 32(t1)                // final Z
    li t0, 0x6000
    add t4, sp, t0
    add t4, t4, t2                 // SMEM Y base
    mv t5, s0                      // DDR output pointer for (job_id, r_q, lane)
    li s6, 0
.Lout_win:
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    flw f\i, (32*\i)(t4)
    fdiv.s f\i, f\i, f21
    .endr
    pack_window 32, t5
    addi t4, t4, 512
    addi t5, t5, 256
    addi s6, s6, 1
    li t0, 8
    bne s6, t0, .Lout_win

    li t0, 2048
    add s0, s0, t0
    addi tp, tp, 1
    li t0, ROWS
    bne tp, t0, msa_row_start

msa_attention_done:
    li a0, 0
    ret

.Lfailed:
    li a0, 1
    ret
    .size msa_attention, .-msa_attention
