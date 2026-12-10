// A warp owns eight Keys per packet. A single LD16 returns two groups of
// eight heads to each lane. Keep the four sums live across all four windows.
// Only f0..f15 alias the window. Each original weight is read once per packet.
.globl csa_reduce, csa_reduce_block, csa_reduce_done
csa_reduce:
    li s0, 0
    li s4, (8/REDUCE_WARPS)
    mul s4, s4, a3
    slli t0, s4, 5
    slli t1, a2, 2
    add t0, t0, t1
    add a0, a0, t0
    fmv.w.x f31, zero
.Lnext_block:
    andi s1, s0, 1
    srli s2, s0, 1
    andi s2, s2, 1
    wait_slot 4, s2
csa_reduce_block:
    mv s3, s4
    mv a5, a0
    li s5, (8/REDUCE_WARPS)
.Lpacket:
    andi t0, s3, 3
    slli t0, t0, 16
    andi t1, s3, 4
    slli t1, t1, 4
    or t0, t0, t1
    slli t1, s1, 7
    or t0, t0, t1
    li t2, 0x08001100
    li t3, 4
    .irp i,16,17,18,19
    fmv.w.x f\i, zero
    .endr
.Lpair_groups:
    .insn r 0x5b, 6, 0, t6, t0, zero
    // Fetch odd weights in parallel with register-window completion.
    .irp i,0,1,2,3,4,5,6,7
    flw f2\i, (8*\i+4)(t2)
    .endr
    bnez t6, .Lerror
    .irp i,1,3,5,7,9,11,13,15,0,2,4,6,8,10,12,14
    fmax.s f\i, f\i, f31
    .endr
    fmul.s f1, f1, f20, rne
    fmul.s f3, f3, f21, rne
    fmul.s f5, f5, f22, rne
    fmul.s f7, f7, f23, rne
    fmul.s f9, f9, f24, rne
    fmul.s f11, f11, f25, rne
    fmul.s f13, f13, f26, rne
    fmul.s f15, f15, f27, rne
    .irp i,0,1,2,3,4,5,6,7
    flw f2\i, (8*\i)(t2)
    .endr
    fmadd.s f0, f0, f20, f1, rne
    fmadd.s f2, f2, f21, f3, rne
    fmadd.s f4, f4, f22, f5, rne
    fmadd.s f6, f6, f23, f7, rne
    fmadd.s f8, f8, f24, f9, rne
    fmadd.s f10, f10, f25, f11, rne
    fmadd.s f12, f12, f26, f13, rne
    fmadd.s f14, f14, f27, f15, rne
    addi t0, t0, 16
    addi t2, t2, 64
    fadd.s f16, f16, f0, rne
    fadd.s f17, f17, f2, rne
    fadd.s f18, f18, f4, rne
    fadd.s f19, f19, f6, rne
    addi t3, t3, -1
    fadd.s f16, f16, f8, rne
    fadd.s f17, f17, f10, rne
    fadd.s f18, f18, f12, rne
    fadd.s f19, f19, f14, rne
    bnez t3, .Lpair_groups
    fadd.s f16, f16, f17, rne
    fadd.s f18, f18, f19, rne
    addi s3, s3, 1
    addi s5, s5, -1
    fadd.s f16, f16, f18, rne
    addi a5, a5, 32
    fsw f16, -32(a5)
    bnez s5, .Lpacket
    arrive 6
    addi a0, a0, 256
    addi s0, s0, 1
    bne s0, a1, .Lnext_block
