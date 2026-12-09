// Warp 0. a0 = DDR descriptor, a1 = padded 64-Key block count, a2 = lane.
// Only ra is preserved. Input planes are immutable for the whole launch.
// The fixture puts Q, Q scales and weights in one contiguous 4608-byte span.
    .section .text.csa_producer,"ax",@progbits
    .option norvc
    .globl csa_producer
    .type csa_producer, @function

    .equ KEY_BASE, 0x1200
    .equ KEY_BYTES, 0x1100
    .equ Q_PANEL, 0x4000
    .equ Q_SCALE, 256
    .equ KEY_SCALE, 272
    .equ BIND, (1 << 23)

    // All statuses are uniform. Fault on rejection before a missing arrival
    // could park this warp or leave the reader waiting for invalid data.
    .macro checked f3, f7, lhs, rhs
    .insn r 0x5b, \f3, \f7, t6, \lhs, \rhs
    bnez t6, .Lreject
    .endm

    .macro expect slot, bytes
    .insn r 0x5b, 2, 1, t6, \slot, \bytes
    srli t6, t6, 1                 // ARRIVE_EXPECT_TX returns old parity.
    bnez t6, .Lreject
    .endm

    .macro wait_phase slot, parity
    .insn r 0x5b, 4, 1, t6, \slot, \parity
    addi t6, t6, -1
    bnez t6, .Lreject
    .endm

    // t0 = block. RX barriers 0/1 alternate with the two Key panels.
    // The first 4096 bytes are two 32-Key tiles, followed by 256 scale bytes.
    .macro fetch_keys
    andi t1, t0, 1
    li t2, KEY_BYTES
    expect t1, t2
    neg t3, t1
    and t3, t3, t2
    slli t1, t1, 19
    add t3, t3, t1
    li t4, (BIND | (1 << 16) | KEY_BASE)
    add t3, t3, t4
    slli t4, t0, 12
    checked 5, 0, t3, t4
    li t4, ((1 << 16) + 4096)
    add t3, t3, t4
    slli t4, t0, 8
    checked 5, 0, t3, t4
    .endm

    // Scale cell bits 31:16 are ignored. One aligned ST16 holds both K64
    // halves of all 64 vectors. Lane r writes vectors 8*i+r at i and i+8.
    .macro scale_pair i, low, high
    lw t0, (32*\i)(t1)
    fmv.w.x \low, t0
    srliw t0, t0, 16
    fmv.w.x \high, t0
    .endm

    .macro stage_scales col
    scale_pair 0, f0, f8
    scale_pair 1, f1, f9
    scale_pair 2, f2, f10
    scale_pair 3, f3, f11
    scale_pair 4, f4, f12
    scale_pair 5, f5, f13
    scale_pair 6, f6, f14
    scale_pair 7, f7, f15
    checked 7, 0, \col, zero
    .endm

    // a0 encodes eight A vectors, their D rows and their scale column.
    // a3..a6 encode two 32-vector B tiles at z=0, then both at z=1.
    .macro mma_group
    add a1, a0, s8
    add a2, a0, s7
    add a7, a1, s7
    checked 0, 0, a0, a3
    checked 0, 0, a1, a4
    checked 0, 0, a2, a5
    checked 0, 0, a7, a6
    .endm

csa_producer:
    beqz a1, .Lreturn
    mv s1, a1
    slli s2, a2, 2
    li t0, 0x08000000
    add s2, s2, t0
    li t0, 1
    li t1, 2
    checked 0, 1, t1, t0
    ld t2, 16(a0)
#if DIRECT
    // Gather the DDR layout [8-head group][K64 half][head][32 bytes]
    // into [32-head tile][K64 half][head][32 bytes] for SMEM B.
    li t3, ((72 << 16) | (2 << 6))
    checked 4, 0, t2, t3
    li t2, 4608
    expect t1, t2
    .irp g,0,1,2,3,4,5,6,7
    li t3, (BIND | (2 << 19) | (Q_PANEL + 2048*(\g/4) + 256*(\g%4)))
    li t4, (512*\g)
    checked 5, 0, t3, t4
    addi t3, t3, 1024
    addi t4, t4, 256
    checked 5, 0, t3, t4
    .endr
    // Leave Q scales and weights at their original SMEM offsets.
    li t3, (BIND | (2 << 19) | 0x1000)
    li t4, 4096
    checked 5, 0, t3, t4
    addi t3, t3, 256
    addi t4, t4, 256
    checked 5, 0, t3, t4
#else
    li t3, ((72 << 16) | (36 << 6))
    checked 4, 0, t2, t3
    li t2, 4608
    expect t1, t2
    li t3, (BIND | (2 << 19))
    checked 5, 0, t3, zero
#endif

    checked 0, 1, zero, t0
    checked 0, 1, t0, t0
    ld t1, 40(a0)
    slli t2, s1, 22                // 64 bursts per 64-Key value panel.
    li t3, ((32 << 6) | 1)
    or t2, t2, t3
    checked 4, 0, t1, t2
    ld t1, 48(a0)
    slli t2, s1, 18                // Four bursts per scale panel.
    ori t2, t2, ((2 << 6) | 2)
    checked 4, 0, t1, t2
    li t0, 0
    fetch_keys

    li s0, 0
#if DIRECT
    // Key group g owns D row group g%4 and columns 64*(g/4)..+63.
    // A advances by 256 bytes per group, skipping the other K64 half
    // at the 32-Key boundary. Each second-half MMA accumulates in place.
    li s6, ((1 << 40) + (1 << 33) + 256)
    li s7, ((8 << 40) + 1024)
    li s8, (32 << 24)
    li s9, ((1 << 40) - (3 << 33) + (64 << 24) + 1280)
#else
    li s6, ((1 << 40) + (1 << 33) + 512)  // g -> g+1 in one wave.
    li s7, ((8 << 40) + 256)              // z=0 -> z=1 at fixed D.
    li s8, (32 << 24)                     // Second 32-Key D tile.
    li s9, ((1 << 40) - (3 << 33) + (64 << 24) + 512) // g=3 -> g=4.
#endif
    li s10, ((4 << 40) + 2048)            // Second 32-vector B tile.
    li s11, ((8 << 40) + (1 << 21) + 1024) // z=1 with accumulation.

    li t0, 2
    wait_phase t0, zero
    li t1, 0x1000
    add t1, t1, s2
    li t2, Q_SCALE
    stage_scales t2

    .globl csa_mma_block
csa_mma_block:
    andi s3, s0, 1
    srli t2, s0, 1
    andi t2, t2, 1
    wait_phase s3, t2

    neg t0, s3
    li s4, KEY_BYTES
    and s4, s4, t0
    li t1, KEY_BASE
    add s4, s4, t1
    li t1, 4096
    add t1, t1, s4
    add t1, t1, s2
    slli s5, s3, 4
    addi s5, s5, KEY_SCALE
    stage_scales s5

    // All consumers must release D before reuse. The serial control keeps
    // the same input prefetches but waits for the immediately prior block.
#if SERIAL_PIPE
    addi t0, s0, -1
#else
    addi t0, s0, -2
#endif
    bltz t0, .Lfree
    andi t1, t0, 1
    addi t1, t1, 6
    srli t2, t0, 1
    andi t2, t2, 1
    wait_phase t1, t2
.Lfree:
#if DIRECT
    slli a0, s5, 40
    or a0, a0, s4
    li a3, ((Q_SCALE << 40) | (2 << 18) | (2 << 16) | Q_PANEL)
#else
    li a0, (Q_SCALE << 40)
    slli a3, s5, 40
    li t0, ((2 << 18) | (2 << 16))
    or a3, a3, t0
    or a3, a3, s4
#endif
    slli t0, s3, 31               // D base = 128 * (block mod 2).
    or a0, a0, t0
    add a4, a3, s10
    add a5, a3, s11
    add a6, a4, s11
    mma_group

    // Keep the MMA queue occupied while starting the alternate panel.
    // Its prior contents belong to b-1. Join that commit before DXA can
    // overwrite them, independently of the reader's release of D.
    addi t0, s0, 1
    beq t0, s1, .Lloaded
    beqz s0, .Lfetch
    xori t1, s3, 1
    addi t1, t1, 4
    addi t2, s0, -1
    srli t2, t2, 1
    andi t2, t2, 1
    wait_phase t1, t2
.Lfetch:
    fetch_keys
.Lloaded:
    .rept 3
    add a0, a0, s6
    mma_group
    .endr
    add a0, a0, s9
    mma_group
    .rept 3
    add a0, a0, s6
    mma_group
    .endr

    // A commit delivers exactly one arrival after all D acknowledgements.
    addi t1, s3, 4
    checked 1, 0, t1, zero
    addi s0, s0, 1
    bne s0, s1, csa_mma_block
    checked 2, 0, zero, zero      // Drain the final commit and queue records.
.Lreturn:
    ret
.Lreject:
    .word 0
    .size csa_producer, .-csa_producer
