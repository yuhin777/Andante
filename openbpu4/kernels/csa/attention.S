// Shared Main body. All request and launch state enters through registers.
// Owner ABI: a0 = request base, a1 = suffix row, a2 = lane.
// Issuer ABI: a0 = exact number of gathered tiles in this CTA.
.section .text.attention,"ax",@progbits
.option norvc
.option norelax

.macro require_equal x, y
    beq \x, \y, .Lok\@
    .word 0                       // Abort the cluster, including parked peers.
.Lok\@:
.endm
.macro op fn, sub, x, y
    .insn r 0x5b, \sub, \fn, t6, \x, \y
    require_equal t6, zero
.endm
.macro phase slot, parity
    .insn r 0x5b, 4, 1, t6, \slot, \parity
    addi t6, t6, -1
    require_equal t6, zero
.endm
.macro signal slot, parity
    .insn r 0x5b, 2, 1, t6, \slot, zero
    require_equal t6, \parity
.endm
.macro desc offset, bytes, lines, slot
    li t0, \offset
    add t0, s0, t0
    li t1, (((\bytes / 64) << 16) | (\lines << 6) | \slot)
    op 0, 4, t0, t1
.endm
.macro flit dst, value
    li t6, \value
    fmv.w.x \dst, t6
.endm
// Branches use the first lane. Check the complete unsigned vector before
// dereferencing a logical ID or using a physical page number.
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
.macro batch b
    li s7, (1536 * \b)            // (scratch group << 9)
    li sp, (0x0800fd00 + 384 * \b)
    add sp, sp, tp                 // Lane's running maximum
.endm

.equ qk_scaled, (((1 << 7) | (5 << 1) | 1) << 40)
.equ qk_bf16,   (((2 << 7) | (5 << 1)) << 40)
.equ pv_fp8,    (((5 << 7) | (5 << 1)) << 40)
.equ pv_bf16,   (((4 << 7) | (5 << 1)) << 40)

.globl csa_attention, csa_cohort, csa_gather, csa_tile_ready, csa_attention_done
csa_attention:
    mv s0, a0
    mv s1, a1
    mv gp, a2
    slli tp, gp, 2
    li s11, 0                      // Even M8 batch index
    li s3, 0                       // Even flip count for slots 8, 9 and 10 per cohort.
    desc LOCAL_KV, LOCAL_BYTES, 3, 0
    desc GLOBAL_KV, GLOBAL_BYTES, 3, 1
    desc LOCAL_KV, LOCAL_BYTES, 1, 2
    desc GLOBAL_KV, GLOBAL_BYTES, 1, 3
    desc QUERY, (SUFFIX_ROWS*ROW_STRIDE), 64, 4

csa_cohort:
    slli t1, s1, 16
    slli t2, s11, 13
    add t1, t1, t2
    li t0, (4<<16)
    op 0, 5, t0, t1
    li t2, 8192
    add t0, t0, t2
    add t1, t1, t2
    op 0, 5, t0, t1

    // Clear the two online states and all 1,024 numerator columns.
    batch 0
    .irp i,0,1,2,3,4,5,6,7
    sw zero, (32*\i-256)(sp)
    sw zero, (32*\i-256+384)(sp)
    .endr
    li t0, 0xf149f2ca
    sw t0, 0(sp)
    sw t0, 384(sp)
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    fmv.w.x f\i, zero
    .endr
    li t0, 0x10000
    li t1, 0x10200
    li t2, 0x10000
.Lzero:
    op 0, 7, t0, zero
    add t3, t0, t2
    op 0, 7, t3, zero
    addi t0, t0, 16
    bne t0, t1, .Lzero
    op 1, 5, zero, zero
    li s2, 0

csa_gather:
#if CSA_AHEAD
    bnez s2, .Lhave_map
    jal t5, .Ltranslate_tile
    j .Lhave_map
.Ltranslate_tile:
#endif
    // Keep one tile of offsets. Entries 0..127 come from the causal
    // local window. The remaining tiles consume the selected list in order.
    li s4, 0x0800f800
    add s4, s4, tp
    li a0, (HISTORY-SUFFIX_ROWS+1)
    add a0, a0, s1
    li a3, 36864
    li a5, 8
    li a6, 2
    bgeu s2, a6, .Lcompressed
    li s6, LOCAL_MAP
    li s8, LOCAL_KV
    li s9, ((1<<23) | (14<<19) | 0x4000)
    slli s7, s2, 6
    add s7, s7, a0
    add s7, s7, gp
    addi s7, s7, -128
    li a4, 8
    j .Lpool
.Lcompressed:
    li s6, GLOBAL_MAP
    li s8, GLOBAL_KV
    li s9, ((1<<23) | (14<<19) | (1<<16) | 0x4000)
    li s7, (LIST - 512)
    slli t0, s2, 8
    add s7, s7, t0
    add s7, s7, tp
    srli a0, a0, 2
    li a4, GLOBAL_PAGES
.Lpool:
    add s6, s6, s0
    add s8, s8, s0
.Lmap:
    bltu s2, a6, .Lposition
    lwu t4, 0(s7)
    addi s7, s7, 32
    bounds t4, a0
    j .Ltranslate
.Lposition:
    mv t4, s7
    addi s7, s7, 8
.Ltranslate:
    srli t0, t4, 6
    slli t0, t0, 2
    add t0, t0, s6
    lwu t0, 0(t0)
    bounds t0, a4
#if KV_STRIDE != 37376
#error "CSA page stride must cover 64 payloads and footers"
#endif
    // Physical page * (32768 + 4096 + 512).
    slli t1, t0, 15
    slli t2, t0, 12
    slli t0, t0, 9
    add t1, t1, t2
    add t0, t1, t0
    // Reuse the 8-byte footer offset for the 576-byte payload.
    andi t1, t4, 63
    slli t3, t1, 3
    add t2, t1, t3
    slli t2, t2, 6
    add t2, t2, t0
    sw t2, 0(s4)
    add t1, t3, t0
    add t1, t1, a3
    sw t1, 256(s4)
    addi s4, s4, 32
    addi a5, a5, -1
    bnez a5, .Lmap
    op 1, 6, zero, zero

#if CSA_AHEAD
    jr t5
.Lhave_map:
    // PV and softmax clobber both pool registers. Recreate them from
    // the current tile number, independent of the earlier translation.
    li s8, LOCAL_KV
    li s9, ((1<<23) | (14<<19) | 0x4000)
    li t0, 2
    bltu s2, t0, .Lpool_selected
    li s8, GLOBAL_KV
    li s9, ((1<<23) | (14<<19) | (1<<16) | 0x4000)
.Lpool_selected:
    add s8, s8, s0
#endif
    // Two TMAs cover 512 bytes per entry. One LSU operation across all
    // lanes moves the other 64 payload bytes. Keep the alignment gap.
    li t0, 14
    li t2, 32768
    .insn r 0x5b, 2, 1, s7, t0, t2
    require_equal s7, s3
    li s4, 0x0800f800
    li s5, 0x0800f900
    add s5, s5, tp
    li a0, 0x08004000
    slli a1, gp, 3
    add a0, a0, a1
    add a2, s8, a1
    li a3, ((2<<16) + 512)
    li a4, 64
.Lentry:
    lwu t2, 0(s4)
    op 0, 5, s9, t2
    add t3, s9, a3
    addi t4, t2, 448
    op 0, 5, t3, t4
    add t3, t2, a2
    ld t4, 384(t3)
    sd t4, 384(a0)
    addi s9, s9, 640
    addi a0, a0, 640
    addi s4, s4, 4
    addi a4, a4, -1
    bnez a4, .Lentry
    li t1, 0x0800fa00
    add t1, t1, a1
    .irp i,0,1,2,3,4,5,6,7
    lwu t2, (32*\i)(s5)
    add t2, t2, s8
    ld t3, 0(t2)
    sd t3, (64*\i)(t1)
    .endr
    li t0, 14
    phase t0, s7
    op 1, 6, zero, zero

csa_tile_ready:
    li t0, 8
    signal t0, s3
#if CSA_AHEAD
    // No current-tile reader needs the offset table after the gather
    // fence. Refill just those 512 B during QK0. Keep payload, footer,
    // TMA byte count and ID lifetime unchanged through the last UPDATE.
    li t0, 9
    beq s2, t0, .Lno_next
.globl csa_next_map, csa_next_ready
csa_next_map:
    addi s2, s2, 1
    jal t5, .Ltranslate_tile
csa_next_ready:
    addi s2, s2, -1
.Lno_next:
#endif
    li t0, 9
    phase t0, s3
    batch 0
    jal t4, csa_softmax
    jal t4, csa_pv
#if CSA_OVERLAP
    // A and sigma have two slots. Only compute the coefficients for g2.
    // They remain in f20/f21 until done0 and UPDATE0 free the even slot.
    li s4, 1
    jal t5, csa_prepare
    jal t5, csa_pack
    li s4, 2
    jal t5, csa_prepare
.globl csa_owner_begin, csa_owner_ready, csa_qk_join, csa_wait_softmax
csa_owner_begin:
    li s5, (pv_fp8 | (256<<24) | 192)
    li s6, ((1<<20) | (3<<18) | (2<<16) | 0x4000)
    li s10, ((64<<24) | 32)
    li a0, (32<<24)
    li a1, ((1<<21) | 20480)
    li a2, 3
    li a3, 7
csa_owner_ready:
    // Slot 8 flips three times. QK0 completion proves the issuer took
    // the tile. Release the second softmax only after the first masses.
    li t0, 8
    xori t1, s3, 1
    signal t0, t1
    li t0, 10
    phase t0, s3
csa_qk_join:
    jal t4, .Lself_start
csa_wait_softmax:
    li t0, 8
    phase t0, s3
#else
    // Even A and sigma remain live through softmax 1. Its state and
    // scratch group are disjoint. Do not release group 0 prematurely.
    li t0, 10
    phase t0, s3
    batch 1
    jal t4, csa_softmax
    batch 0
    jal t4, .Lrun_pv
#endif
    // The old odd slot still holds rotary A. The even slot was freed
    // by UPDATE6. Prepare the next group 0 before waiting for done7.
    batch 1
    jal t4, csa_pv
    li s4, 7
    jal t5, .Ldone_pv
    jal t4, .Lrun_pv
    li s4, 7
    jal t5, .Ldone_pv

    xori s3, s3, 1
    addi s2, s2, 1
    li t0, 10
    bne s2, t0, csa_gather

    batch 0
    jal t4, csa_output
    addi s11, s11, 1
    batch 1
    jal t4, csa_output
    addi s11, s11, 1
    li t0, HEAD_BATCHES
    bne s11, t0, csa_cohort
    op 1, 7, zero, zero
csa_attention_done:
    ret

// Precompute group-zero vector descriptors. Keep a4..a7, s8 and s9
// live until the final UPDATE. Both batches share the parity slots.
.globl csa_pv, csa_prepare, csa_update, csa_prescale, csa_pack, csa_release
csa_pv:
    addi t0, s7, 64
    addi t1, s7, 128
    addi t2, s7, 384
    slli t1, t1, 11
    slli t2, t2, 22
    or a4, t0, t1
    or a4, a4, t2
    slli a5, s7, 7
    addi a5, a5, 384
    addi t0, s7, 128
    addi t1, s7, 192
    slli t1, t1, 11
    or a6, t0, t1
    srli t0, s7, 10                // 0 or 1
    addi t0, t0, 1
    slli t0, t0, 9
    addi t1, s7, 256
    slli t1, t1, 11
    or a7, t0, t1
    // Align the lane-private pointer down to a warp mailbox offset.
    srli s8, sp, 5
    andi s8, s8, 2047
    slli s8, s8, 5
    addi s8, s8, 32
    li s9, ((0x2edbe6ff << 32) | 0xfa00)
    flit f22, 0x43e00000
    flit f31, 0x3f800000
    li s4, 0
    jal t5, csa_prepare
    jal t5, csa_pack
    jr t4

.Lrun_pv:
    flit f22, 0x43e00000
    flit f31, 0x3f800000
    li s4, 0
    jal t5, csa_release
    li s4, 1
    jal t5, csa_prepare
    jal t5, csa_pack
    jal t5, csa_release
    li s4, 2
#if CSA_OVERLAP
    j .Loverlap
.Lself_start:
    li s4, 0
    jal t5, csa_release
    li s4, 1
    jal t5, csa_release
    li s4, 2
    j .Lprepared
#endif
.Loverlap:
    // Both divides issue before waiting for the previous use of this
    // slot. UPDATE uses only integer descriptors. The stores after it
    // also wait for the scalar scoreboard to release the true results.
    jal t5, csa_prepare
.Lprepared:
    addi s4, s4, -2
    jal t5, .Ldone_pv
    jal t5, csa_update
    addi s4, s4, 2
    jal t5, csa_pack
    jal t5, csa_release
    addi s4, s4, 1
    li t0, 7
    bne s4, t0, .Loverlap

csa_prescale:
    andi t0, a7, 2047
    addi t0, t0, 448
    li t1, (1<<19)
    or t1, t1, s8
    op 3, 4, t0, t1
    li s4, 5
    jal t5, .Ldone_pv
    jal t5, csa_update
    li t0, ((32<<11) - 64)         // X = masses, Y = odd A
    add t0, t0, a6
    li t1, (1<<19)
    op 3, 3, t0, t1
    li s4, 6
    jal t5, .Ldone_pv
    li s4, 7
    jal t5, csa_release
    li s4, 6
    jal t5, csa_update
    jr t4

csa_prepare:
    slli t0, s4, 16
    or t0, t0, s9
    op 3, 2, a4, t0
    .insn r 0x5b, 3, 0, t0, a5, zero
    li t1, 0xffffffff
    bne t0, t1, .Lmaximum
    .word 0
.Lmaximum:
    fmv.w.x f20, t0
    fdiv.s f20, f20, f22, rne
    fdiv.s f21, f31, f20, rne
    jr t5

csa_pack:
    fsw f20, 64(sp)
    fsw f21, 96(sp)
    op 1, 6, zero, zero
    andi t0, s4, 1
    slli t1, t0, 20
    add t1, t1, s8
    addi t1, t1, 32
    slli t0, t0, 16                // Odd Y is 32 columns later
    add t0, t0, a6
    op 3, 3, t0, t1
    jr t5

csa_update:
    andi t0, s4, 1
    slli t1, t0, 20
    or t1, t1, s8
    slli t0, t0, 17                // Odd Y is 64 columns later
    add t0, t0, a7
    slli t2, s4, 6
    add t0, t0, t2
    op 3, 4, t0, t1
    jr t5

// Each done slot flips four times per batch. Ready slots do the same
// only for peer issue. Their old parity is bit 1 of the group index.
csa_release:
#if CSA_OVERLAP
    beqz s7, csa_self_issue
#endif
    andi t0, s4, 1
    slli t0, t0, 1
    addi t0, t0, 11
    srli t1, s4, 1
    andi t1, t1, 1
    signal t0, t1
    jr t5
.Ldone_pv:
    andi t0, s4, 1
    neg t0, t0                     // Select slot 3 or 15.
    andi t0, t0, 12
    addi t0, t0, 3
    srli t1, s4, 1
    andi t1, t1, 1
    phase t0, t1
    jr t5

#if CSA_OVERLAP
// Warp 0 issues batch 0 locally. Descriptors survive vector calls in
// s5/s6/s10 and a0..a3. Neither g1 nor g2 can overwrite an older sigma.
// Preserve the alternating done slots and all checked commit responses.
.globl csa_self_issue, csa_self_return, csa_self_rotary
csa_self_issue:
    beq s4, a3, csa_self_rotary
    op 0, 0, s5, s6
    add t0, s5, a0
    addi t1, s6, 32
    op 0, 0, t0, t1
    addi t0, s5, 8
    add t1, s6, a1
    op 0, 0, t0, t1
    add t0, t0, a0
    addi t1, t1, 32
    op 0, 0, t0, t1
    op 0, 1, a2, zero
    xori a2, a2, 12
    xor s5, s5, s10
    addi s6, s6, 64
csa_self_return:
    jr t5

csa_self_rotary:
    li s5, (pv_bf16 | (1<<33) | (448<<24) | 224)
    li s6, ((1<<21) | (1<<20) | (2<<16) | 0x4200)
    li a1, 10240
    li t3, 4
.Lowner_rotary:
    op 0, 0, s5, s6
    add t0, s5, a0
    addi t1, s6, 64
    op 0, 0, t0, t1
    addi s5, s5, 8
    add s6, s6, a1
    addi t3, t3, -1
    bnez t3, .Lowner_rotary
    op 0, 1, a2, zero
    j csa_self_return
#endif

// Warp 1 owns QK and the peer-issued PV commands. B stays in the gathered array.
// The split 22-bit extension is {rs1[50:40], rs2[50:40]}. With pitch
// five, layout and pitch occupy the high eleven bits except for the top
// footer bit. All QK footer lines (500..503) have this bit set.
.globl csa_issuer, csa_qk, csa_qk_done, csa_ordinary, csa_rotary, csa_issuer_done
csa_issuer:
    mv s0, a0
    li s1, 0
.Lissuer_tile:
    li t0, 8
    phase t0, s1
    li s2, 0

csa_qk:
    slli s3, s2, 1
    add s3, s3, s2                // Scratch group = 3*b
    li s4, 4
    li s5, qk_scaled
    slli t0, s2, 13
    add s5, s5, t0
    slli t0, s3, 33
    add s5, s5, t0
    li s6, ((((500-256) << 3) << 40) | (1 << 16) | 0x4000)
    li s7, (1<<21)
    li s8, (1<<40)
    li s9, (qk_bf16 - qk_scaled)
    li s10, (16<<24)
    li s11, ((8<<40) | 10240)
.Lqk_panel:
    mv t0, s5
    mv t1, s6
    li t2, 7
.Lqk_group:
    op 0, 0, t0, t1
    or t1, t1, s7                 // Only d=0 uses D clear
    .rept 3
    addi t0, t0, 256
    addi t1, t1, 16
    op 0, 0, t0, t1
    .endr
    addi t0, t0, 256
    addi t1, t1, 16
    add t1, t1, s8
    addi t2, t2, -1
    bnez t2, .Lqk_group
    add t0, t0, s9
    slli t1, t1, 24               // Drop both footer fields
    srli t1, t1, 24
    addi t1, t1, 64               // Skip the alignment gap at offset 448
    .rept 4
    op 0, 0, t0, t1
    addi t0, t0, 256
    addi t1, t1, 32
    .endr
    add s5, s5, s10
    add s6, s6, s11
    addi s4, s4, -1
    bnez s4, .Lqk_panel
    addi t0, s2, 9
    op 0, 1, t0, zero
csa_qk_done:
    xori s2, s2, 1
    bnez s2, csa_qk

#if CSA_OVERLAP
    // Both warps wait for QK1 completion. The second slot-8 event also
    // orders the two mass streams if warp 0 encounters arbitrary stalls.
    li t0, 10
    phase t0, s1
    li t0, 8
    xori t1, s1, 1
    phase t0, t1
    .insn r 0x33, 0, 0x60, tp, zero, zero
    slli tp, tp, 2
    batch 1
    jal t4, csa_softmax
.globl csa_softmax_ready
csa_softmax_ready:
    li t0, 8
    signal t0, s1
    li s2, 1
#endif
.Lissuer_pv:
    slli s3, s2, 1
    add s3, s3, s2
    li s4, 0
    li s5, (pv_fp8 | (256<<24) | 192)
    slli t0, s3, 33
    slli t1, s3, 16
    or s5, s5, t0
    or s5, s5, t1
    li s6, ((1<<20) | (3<<18) | (2<<16) | 0x4000)
    li s7, (32<<24)
    li s8, ((1<<21) | 20480)
    li s9, ((64<<24) | 32)
    li s10, 3
    li s11, 7
.Lwait_ready:
    andi t0, s4, 1
    slli t0, t0, 1
    addi t0, t0, 11
    srli t1, s4, 1
    andi t1, t1, 1
    phase t0, t1
    beq s4, s11, csa_rotary

csa_ordinary:
    // Both N halves clear C for the first 32 tokens. Both second halves
    // consume those FP32 results through the normal MMA dependency path.
    op 0, 0, s5, s6
    add t0, s5, s7
    addi t1, s6, 32
    op 0, 0, t0, t1
    addi t0, s5, 8
    add t1, s6, s8
    op 0, 0, t0, t1
    add t0, t0, s7
    addi t1, t1, 32
    op 0, 0, t0, t1
    op 0, 1, s10, zero
    xori s10, s10, 12
    xor s5, s5, s9
    addi s6, s6, 64
    addi s4, s4, 1
    j .Lwait_ready

csa_rotary:
    li s5, (pv_bf16 | (448<<24) | 224)
    slli t0, s3, 16
    or s5, s5, t0
    addi t0, s2, 1
    slli t0, t0, 33
    or s5, s5, t0
    li s6, ((1<<21) | (1<<20) | (2<<16) | 0x4200)
    li s8, 10240
    li s4, 4
.Lrotary:
    op 0, 0, s5, s6
    add t0, s5, s7
    addi t1, s6, 64
    op 0, 0, t0, t1
    addi s5, s5, 8
    add s6, s6, s8
    addi s4, s4, -1
    bnez s4, .Lrotary
    op 0, 1, s10, zero
    xori s2, s2, 1
    bnez s2, .Lissuer_pv
    addi s0, s0, -1
    xori s1, s1, 1
    bnez s0, .Lissuer_tile
csa_issuer_done:
    .word 0x00e0007b
    .word 0

#include "../common/scalar.inc"
