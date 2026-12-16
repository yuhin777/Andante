// Native H32/H64 index producer. Each head block stays in its original half
// planes with embedded scales and weights. K value copies skip the scale
// line to meet 128-byte alignment, and the LSU reads the scales directly.
// Score vectors use exactly the MMA window layout of the common TC path.
// Both callers preinclude their own request layout.
.section .text.csa_producer,"ax",@progbits
.option norvc
.option norelax
.equ ddr, (DDR_BASE + REQUEST*REQUEST_BYTES)
.equ Q_SCALE, 256
.equ KEY_SCALE, 272
.equ QUERY_BASE, 0xdc00
.equ QUERY_NEXT, (QUERY_BASE + 0x1200)
.equ KEY_BASE, 0xbc00
.equ SCALE_NEXT, 304
.equ BIND, (1 << 23)
.macro checked f3, f7, x, y
    .insn r 0x5b, \f3, \f7, t6, \x, \y
    bnez t6, .Lreject
.endm
.macro expect slot, bytes
    .insn r 0x5b, 2, 1, t6, \slot, \bytes
    srli t6, t6, 1
    bnez t6, .Lreject
.endm
.macro wait_phase slot, parity
    .insn r 0x5b, 4, 1, t6, \slot, \parity
    addi t6, t6, -1
    bnez t6, .Lreject
.endm
.macro fetch_keys
    li t1, 0
    li t2, 4096
    expect t1, t2
    // Use K0 for even packets through group 92. Reuse K1 for both
    // groups 94 and 95. All DMA tickets remain bound to slot zero.
    li t4, 94
    sltu t3, t0, t4
    xori t3, t3, 1
    or t3, t3, t0
    andi t3, t3, 1
    slli t3, t3, 12
    li t4, (BIND | (1 << 16) | KEY_BASE)
    add t3, t3, t4
    slli t4, t0, 12               // Four key groups of 1088 bytes
    slli t2, t0, 8
    add t4, t4, t2
    .rept 3
    checked 5, 0, t3, t4
    addi t3, t3, 1024
    addi t4, t4, 1088
    .endr
    checked 5, 0, t3, t4
.endm
.macro scale_pair off, lo, hi
    lw t0, \off(t1)
    fmv.w.x \lo, t0
    srliw t0, t0, 16
    fmv.w.x \hi, t0
.endm
.macro stage_scales stride, column
    scale_pair 0, f0, f8
    scale_pair 32, f1, f9
    addi t1, t1, \stride
    scale_pair 0, f2, f10
    scale_pair 32, f3, f11
    .if INDEX_HEADS == 64 || \stride == 1088
    addi t1, t1, \stride
    scale_pair 0, f4, f12
    scale_pair 32, f5, f13
    addi t1, t1, \stride
    scale_pair 0, f6, f14
    scale_pair 32, f7, f15
    .else
    .irp i,4,5,6,7,12,13,14,15
    fmv.w.x f\i, zero
    .endr
    .endif
    checked 7, 0, \column, zero
.endm
// One M8N16K64 pair per 16 heads per octet. Low results feed the matching highs.
.macro mma_group
    mv a3, s4
    add a2, a0, s7
    add a4, a3, s11
    .rept (INDEX_HEADS/16 - 1)
    checked 0, 0, a0, a3
    checked 0, 0, a2, a4
    add a0, a0, s8
    add a2, a2, s8
    add a3, a3, s10
    add a4, a4, s10
    .endr
    checked 0, 0, a0, a3
    checked 0, 0, a2, a4
.endm
.globl csa_producer, csa_mma_block
csa_producer:
    slli t0, a2, 2
    add tp, a0, t0
    li s2, (ddr + INDEX_K + 1024)
    add s2, s2, t0
    li t1, (ddr + INDEX_Q)
    li t2, (72*INDEX_HEADS)
    // Query offset uses the same byte stride as the barrier credit in t2.
#if INDEX_HEADS == 64
    slli t3, s11, 12
    slli t4, s11, 9
#elif INDEX_HEADS == 32
    slli t3, s11, 11
    slli t4, s11, 8
#else
#error "Unsupported producer head count"
#endif
    add t3, t3, t4
    add t1, t1, t3
    li t4, ((3*72*INDEX_HEADS/64 << 16) | (72*INDEX_HEADS/128 << 6))
    checked 4, 0, t1, t4
    li t1, 2
    slli t2, t2, 1
    expect t1, t2
    li t3, (BIND | (2 << 19) | QUERY_BASE)
    checked 5, 0, t3, zero
    li t3, (BIND | (2 << 19) | QUERY_NEXT)
    li t4, (2*72*INDEX_HEADS)
    checked 5, 0, t3, t4
    li t1, (ddr + INDEX_K)
    li t2, (((INDEX_KEYS(HISTORY)/16*17) << 16) | (8 << 6) | 1)
    checked 4, 0, t1, t2
    li t0, 0
    fetch_keys
    li s0, 0
    li s1, (INDEX_KEYS(HISTORY)/32)
    // Retain 64-column octet spacing. Each group ends at H-16.
    li s6, ((1 << 40) + (1 << 33) - ((INDEX_HEADS-16) << 24) + 256)
    li s7, ((8 << 40) + 512)
    li s8, (16 << 24)
    li s9, ((1 << 40) - (3 << 33) + ((80-INDEX_HEADS) << 24) + 768)
    li s10, ((2 << 40) + 1152)
    li s11, ((8 << 40) + (1 << 21) + 512)
    li t0, 2
    wait_phase t0, zero
    li t1, (0x08000400 + QUERY_BASE)
    slli t2, a2, 2
    add t1, t1, t2
    li t2, Q_SCALE
    stage_scales 1152, t2

    li t1, (0x08000400 + QUERY_NEXT)
    slli t2, a2, 2
    add t1, t1, t2
    li t2, SCALE_NEXT
    stage_scales 1152, t2

// s0 = 2*key block + row parity. Slots 4/5 publish D0/D1.
// Both workers acknowledge D slots at 6/7 before the next use.
csa_mma_block:
    andi s3, s0, 1
    li s4, ((SCALE_NEXT << 40) | (2 << 18) | (1 << 16) | QUERY_NEXT)
    bnez s3, .Lrow_ready
    li s4, ((Q_SCALE << 40) | (2 << 18) | (1 << 16) | QUERY_BASE)
    srli t2, s0, 1
    andi t2, t2, 1
    li t0, 0
    wait_phase t0, t2
    slli s5, t2, 4
    addi s5, s5, KEY_SCALE
    mv t1, s2
    stage_scales 1088, s5
    li t0, 4352
    add s2, s2, t0
.Lrow_ready:
#if WORKERS
    addi t0, s0, -2
    bltz t0, .Lfree
    addi t1, s3, 6
    srli t2, t0, 1
    andi t2, t2, 1
    wait_phase t1, t2
.Lfree:
#endif
    slli a0, s5, 40
    srli t0, s0, 1
    li t4, 94
    sltu t3, t0, t4
    xori t3, t3, 1
    or t3, t3, t0
    andi t3, t3, 1
    slli t3, t3, 12
    li t0, KEY_BASE
    add t0, t0, t3
    or a0, a0, t0
    slli t0, s3, 31
    or a0, a0, t0
    mma_group
    .irp off,0,512,0,-1,0,512,0
    .if \off == -1
    add a0, a0, s9
    .else
    add a0, a0, s6
    .if \off
    addi a0, a0, \off
    .endif
    .endif
    mma_group
    .endr
    addi t1, s3, 4
    checked 1, 0, t1, zero
    // In steady state A(g) is sealed. Wait for B(g-1) before reusing
    // its K slot for g+1 and overlap this issue with reduction.
#if HISTORY == 24576
    li t0, (2*93)
#elif HISTORY == 18432
    // The last packet has no successor. Both rows must skip the prefetch.
    li t0, (2*(INDEX_KEYS(HISTORY)/64-1))
#else
#error Unqualified two-row score layout
#endif
    bgeu s0, t0, .Ltail
    bnez s3, .Lloaded
    beqz s0, .Lprefetch
    li t1, 5
    srli t2, s0, 1
    addi t2, t2, -1
    andi t2, t2, 1
    wait_phase t1, t2
    j .Lprefetch
.Ltail:
    // Packets 93..95 share K1. Do not overwrite it until B(g) commits.
    beqz s3, .Lloaded
    addi t0, s0, 1
    beq t0, s1, .Lloaded
    srli t2, s0, 1
    andi t2, t2, 1
    wait_phase t1, t2
.Lprefetch:
    srli t0, s0, 1
    addi t0, t0, 1
    fetch_keys
.Lloaded:
#if !WORKERS
    srli t0, s0, 1
    andi t0, t0, 1
    wait_phase t1, t0
    li gp, 0
    jal sp, .Lreduce
#endif
    addi s0, s0, 1
    bne s0, s1, csa_mma_block
    checked 2, 0, zero, zero
#if !WORKERS
    checked 7, 1, zero, zero
#endif
    ret

#if WORKERS
.globl csa_worker
csa_worker:
    li s0, 0
    li s1, (INDEX_KEYS(HISTORY)/32)
    // First octet owned by this helper.
#if WORKERS == 1
    slli gp, a3, 3
#elif WORKERS == 2
    slli gp, a3, 2
#elif WORKERS == 4
    slli gp, a3, 1
#else
#error "Unsupported producer helper count"
#endif
    slli t0, gp, 5
    slli t1, a2, 2
    add t0, t0, t1
    add tp, a0, t0
.Lnext:
    andi s3, s0, 1
    srli t0, s0, 1
    andi t0, t0, 1
    addi t1, s3, 4
    wait_phase t1, t0
    jal sp, .Lreduce
    // .Lreduce advanced tp by 256 B. Alternate the two row bases.
    li t0, -0x6000
    bnez s3, .Ladvance_score
    li t0, 0x5f00
.Ladvance_score:
    add tp, tp, t0
    addi t0, s3, 6
    expect t0, zero
    addi s0, s0, 1
    bne s0, s1, .Lnext
#if CSA_SMEM_SCORES
    checked 6, 1, zero, zero
#else
    checked 7, 1, zero, zero
#endif
    li t0, 12
    expect t0, zero
    j csa_worker_ready
#endif
.Lreject:
    .word 0
// Private subroutine ABI. gp is the first octet, tp the corresponding
// score address. sp is the return address. Preserve all producer state.
.Lreduce:
    mv a4, gp
    mv a5, tp
#if WORKERS
    li a6, (8/WORKERS)
#else
    li a6, 8
#endif
    fmv.w.x f31, zero
.Lpacket:
    andi t0, a4, 3
    slli t0, t0, 16
    andi t1, a4, 4
    slli t1, t1, 4
    or t0, t0, t1
    slli t1, s3, 7
    or t0, t0, t1
    li t2, (0x08000440 + QUERY_BASE)
    beqz s3, .Lweight
    li t2, (0x08000440 + QUERY_NEXT)
.Lweight:
    li t3, (INDEX_HEADS/16)
    .irp i,16,17,18,19
    fmv.w.x f\i, zero
    .endr
.Lpair_groups:
    .insn r 0x5b, 6, 0, t6, t0, zero
    // Fetch odd weights in parallel with register-window completion.
    .irp i,0,1,2,3,4,5,6,7
    flw f2\i, (8*\i+4)(t2)
    .endr
    bnez t6, .Lreject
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
    addi t2, t2, 1152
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
    addi a4, a4, 1
    addi a6, a6, -1
    fadd.s f16, f16, f18, rne
    addi a5, a5, 32
    fsw f16, -32(a5)
    bnez a6, .Lpacket
    addi tp, tp, 256
    jr sp
