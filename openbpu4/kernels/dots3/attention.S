// dots3-note-prev BF16, one resident M8. The numerical tile is always
// 32 tokens. The input to both arms is the same 576-channel KV record.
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
.macro phase slot
    li t0, \slot
    .insn r 0x5b, 4, 1, t6, t0, s3
    addi t6, t6, -1
    require_equal t6, zero
.endm
.macro signal slot
    li t0, \slot
    .insn r 0x5b, 2, 1, t6, t0, zero
    require_equal t6, s3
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
    li sp, 0x0800f800
    add sp, sp, tp
    li t0, QUERY
    add t0, t0, s0
    li t1, ((SUFFIX_ROWS*QUERY_STRIDE/64 << 16) | (72 << 6) | 4)
    op 0, 4, t0, t1
    li t0, (4<<16)
#if QUERY_STRIDE != 147456 || KV_STRIDE != 1152 || ROW_STRIDE != 131072
#error "Update the dots3 stride expansions for this layout"
#endif
    slli t1, s1, 17               // 128 heads of 1152 bytes
    slli t2, s1, 14
    add t1, t1, t2
    op 0, 5, t0, t1
    li t0, GLOBAL_KV
    add t0, t0, s0
    li t1, ((GLOBAL_BYTES/64 << 16) | (9 << 6))
    op 0, 4, t0, t1

    // Per lane: running max, denominator, alpha. Initialize the high
    // half of the PACK input once. Only the low 32 masses are consumed.
    li t0, 0xff800000
    sw t0, 0(sp)
    sw zero, 32(sp)
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmv.w.x f\i, zero
    .endr
    li t0, 96
    op 0, 7, t0, zero
    li t0, 112
    op 0, 7, t0, zero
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
    add s11, s11, tp

csa_gather:
    // Resolve the actual ID and per-request map for each visit. Never
    // address a padding token. The final slab ends exactly at LIVE_LIST.
    li s4, (HISTORY-SUFFIX_ROWS+1)
    add s4, s4, s1
    li s5, GLOBAL_MAP
    add s5, s5, s0
    li s7, HISTORY
    li s8, 4
    addi s9, sp, 128
.Lvisit:
    lwu t4, 0(s11)
    bounds t4, s4
    slli t4, t4, 2
    add t4, t4, s5
    lwu t4, 0(t4)
    bounds t4, s7
    slli t0, t4, 10               // Physical record * (1024 + 128)
    slli t4, t4, 7
    add t4, t4, t0
    sw t4, 0(s9)
    addi s9, s9, 32
    addi s11, s11, 32
    addi s8, s8, -1
    bnez s8, .Lvisit
    op 1, 6, zero, zero
    li t0, 14
    li t1, (32*KV_STRIDE)
    .insn r 0x5b, 2, 1, t6, t0, t1
    require_equal t6, s3
    li s4, ((1<<23) | (14<<19) | 0x4800)
    li s5, 0x0800f880
    li s6, 32
.Lcopy:
    lwu t0, 0(s5)
    op 0, 5, s4, t0
    addi s5, s5, 4
    addi s4, s4, KV_STRIDE
    addi s6, s6, -1
    bnez s6, .Lcopy
    phase 14
    op 1, 6, zero, zero
csa_tile_ready:
    signal 8
    phase 9

csa_softmax:
    // Keep the maximum in natural units. Round the 1/sqrt(192) scale
    // before the subtraction. The exponential uses the shared polynomial.
    flw f20, 0(sp)
    flit f22, 0x3d93cd3a
    li s4, 0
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
    fmul.s f0, f0, f22, rne
    fmax.s f20, f20, f0
    addi s4, s4, 16
    li t0, 32
    bne s4, t0, .Lpeak
    init_exp
    flit f21, 0x3fb8aa3b
    flw f0, 0(sp)
    fsw f20, 0(sp)
    fsub.s f0, f0, f20, rne
    fmul.s f0, f0, f21, rne
    exp2 f0
    fsw f0, 64(sp)
    li s4, 0
    li s5, 64
    fmv.w.x f21, zero
.Lmass:
    op 0, 6, s4, zero
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmul.s f\i, f\i, f22, rne
    .endr
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fsub.s f\i, f\i, f20, rne
    .endr
    flit f16, 0x3fb8aa3b
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmul.s f\i, f\i, f16, rne
    .endr
    exp4 f0, f1, f2, f3
    exp4 f4, f5, f6, f7
    exp4 f8, f9, f10, f11
    exp4 f12, f13, f14, f15
    op 0, 7, s5, zero
    fadd.s f0, f0, f1, rne
    fadd.s f2, f2, f3, rne
    fadd.s f4, f4, f5, rne
    fadd.s f6, f6, f7, rne
    fadd.s f8, f8, f9, rne
    fadd.s f10, f10, f11, rne
    fadd.s f12, f12, f13, rne
    fadd.s f14, f14, f15, rne
    fadd.s f0, f0, f2, rne
    fadd.s f4, f4, f6, rne
    fadd.s f8, f8, f10, rne
    fadd.s f12, f12, f14, rne
    fadd.s f0, f0, f4, rne
    fadd.s f8, f8, f12, rne
    fadd.s f0, f0, f8, rne
    fadd.s f21, f21, f0, rne
    addi s4, s4, 16
    addi s5, s5, 16
    li t0, 32
    bne s4, t0, .Lmass
    flw f0, 32(sp)
    flw f1, 64(sp)
    fmul.s f0, f0, f1, rne
    fadd.s f0, f0, f21, rne
    fsw f0, 32(sp)
    op 1, 6, zero, zero
csa_pack:
    li t0, (64 | (128<<11))
    li t1, (1<<19)
    op 3, 3, t0, t1
csa_release:
    signal 11
    phase 3

csa_update:
    // BF16 PACK retains no sigma. Multiply the old numerator by alpha
    // with one FP32 rounding, then add the completed two-step PV result.
    lw s7, 64(sp)
    li s4, 0x10000
    li s5, 0x20000
    li s6, 0x10200
.Ladd:
    // LD16 writes f0..f15. Start the independent alpha move before its status check.
    fmv.w.x f31, s7
    op 0, 6, s4, zero
    fmul.s f16, f0, f31, rne
    fmul.s f17, f1, f31, rne
    fmul.s f18, f2, f31, rne
    fmul.s f19, f3, f31, rne
    fmul.s f20, f4, f31, rne
    fmul.s f21, f5, f31, rne
    fmul.s f22, f6, f31, rne
    fmul.s f23, f7, f31, rne
    fmul.s f24, f8, f31, rne
    fmul.s f25, f9, f31, rne
    fmul.s f26, f10, f31, rne
    fmul.s f27, f11, f31, rne
    fmul.s f28, f12, f31, rne
    fmul.s f29, f13, f31, rne
    fmul.s f30, f14, f31, rne
    fmul.s f31, f15, f31, rne
    op 0, 6, s5, zero
    fadd.s f0, f0, f16, rne
    fadd.s f1, f1, f17, rne
    fadd.s f2, f2, f18, rne
    fadd.s f3, f3, f19, rne
    fadd.s f4, f4, f20, rne
    fadd.s f5, f5, f21, rne
    fadd.s f6, f6, f22, rne
    fadd.s f7, f7, f23, rne
    fadd.s f8, f8, f24, rne
    fadd.s f9, f9, f25, rne
    fadd.s f10, f10, f26, rne
    fadd.s f11, f11, f27, rne
    fadd.s f12, f12, f28, rne
    fadd.s f13, f13, f29, rne
    fadd.s f14, f14, f30, rne
    fadd.s f15, f15, f31, rne
    op 0, 7, s4, zero
    addi s4, s4, 16
    addi s5, s5, 16
    bne s4, s6, .Ladd
    addi s2, s2, 1
    xori s3, s3, 1
    li t0, (INDEX_TOPK/32)
    bne s2, t0, csa_gather

csa_output:
    flw f19, 32(sp)
    flit f31, 0x3f800000
    fmax.s f19, f19, f31
    fdiv.s f19, f31, f19, rne
    li s9, OUTPUT
    add s9, s9, s0
    slli t0, s1, 17               // 128 heads of 1024 bytes
    add s9, s9, t0
    add s9, s9, tp
    li a6, 0x7fff
    li a7, -65536
    li s4, -1
    li s5, 0x10000
    li s6, 0x10200
.Loutput:
    op 0, 6, s5, zero
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmul.s f\i, f\i, f19, rne
    .endr
    bf16_window 32
    addi s9, s9, 256
    addi s5, s5, 16
    bne s5, s6, .Loutput
    op 1, 7, zero, zero
csa_attention_done:
    ret

.globl csa_issuer, csa_qk, csa_qk_done, csa_pv, csa_issuer_done
csa_issuer:
    mv s0, a0
    li s3, 0
.Ltile:
    phase 8
csa_qk:
    // Two strips of sixteen tokens, 32 latent plus four rotary K16
    // commands each. Only the first command in each strip clears C.
    li s4, (((2<<7) | (9<<1))<<40)
    li s5, ((1<<16) | 0x4800)
    li s6, (16<<24)
    li s7, (16*KV_STRIDE)
    li s8, (1<<21)
    li s9, 2
.Lstrip:
    mv t0, s4
    mv t1, s5
    li t2, 9
.Lqk:
    op 0, 0, t0, t1
    or t1, t1, s8
    .rept 3
    addi t0, t0, 256
    addi t1, t1, 32
    op 0, 0, t0, t1
    .endr
    addi t0, t0, 256
    addi t1, t1, 32
    addi t2, t2, -1
    bnez t2, .Lqk
    add s4, s4, s6
    add s5, s5, s7
    addi s9, s9, -1
    bnez s9, .Lstrip
    li t0, 9
    op 0, 1, t0, zero
csa_qk_done:
    phase 11
csa_pv:
    // Across all D512 features, clear with tokens 0..15 then feed back
    // tokens 16..31. Values alias the first 512 channels of the same KV.
    li s4, ((((4<<7) | (9<<1))<<40) | (2<<33) | 128)
    li s5, ((1<<20) | (2<<16) | 0x4800)
    li s6, (32<<24)
    li s9, 2
.Lhalf:
    mv t0, s4
    mv t1, s5
    li t2, 16
.Lpv:
    op 0, 0, t0, t1
    add t0, t0, s6
    addi t1, t1, 64
    addi t2, t2, -1
    bnez t2, .Lpv
    addi s4, s4, 8
    add s5, s5, s7
    or s5, s5, s8
    addi s9, s9, -1
    bnez s9, .Lhalf
    li t0, 3
    op 0, 1, t0, zero
    addi s0, s0, -1
    xori s3, s3, 1
    bnez s0, .Ltile
csa_issuer_done:
    .word 0x00e0007b
    .word 0
