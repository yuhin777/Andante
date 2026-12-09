    .section .text
    .globl _start

    // One warp. All control flow is uniform. A failed check is ORed into
    // the lane's diagnostic word, including full-width command statuses.
    .macro check reg, value=0
    li t6, \value
    xor t6, t6, \reg
    or s10, s10, t6
    .endm

_start:
    .word 0x00c0007b                         // START_WARP(1)
    .insn r 0x33, 0, 0x60, s0, x0, x0       // Lane ID
    slli s1, s0, 3
    li s2, 0x100000000                      // Shared 256-byte records
    csrr s3, mhartid
    addi s3, s3, 1
    slli s3, s3, 18
    add s3, s3, s2
    add s3, s3, s1                          // Private 4 KiB reports
    li s4, 0x0800ff80
    li s10, 0
    li t0, 1
    .insn r 0x5b, 0, 1, t1, x0, t0
    check t1
    .insn r 0x5b, 0, 1, t1, t0, t0
    check t1

    // Two panels of BF16 ones for the native K16 overlap trial.
    li t0, 0x08000000
    add t0, t0, s1
    li t1, 0x3f803f803f803f80
    .irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
    sd t1, (64*\n)(t0)
    .endr

next:
    ld s5, 128(s2)                          // Binding
    ld s6, 136(s2)                          // Trial kind, see jobs.h
    andi s7, s5, 15                         // Barrier slot
    srli s8, s5, 5                          // Old phase
    andi t0, s5, 16
    slli t0, t0, 7
    li s9, 0x0800e000
    add s9, s9, t0
    add s9, s9, s1                          // Per-lane result word
    li t0, 0x5a5a5a5a5a5a5a5a
    .rept 32
    sd t0, 0(s9)
    addi s9, s9, 64
    .endr
    addi s9, s9, -2048
    add t0, s2, s1
    add t1, s4, s1
    ld t2, 0(t0)
    ld t3, 64(t0)
    sd t2, 0(t1)
    sd t3, 64(t1)
    .insn r 0x5b, 6, 1, t1, x0, x0         // FENCE.ASYNC.SMEM
    check t1
    li t0, 1
    bne s6, t0, submit
    lr.d s11, (s9)
    check s11, 0x5a5a5a5a5a5a5a5a

submit:
    .insn r 0x5b, 0, 3, a0, s4, s5
    bnez a0, report                         // No arrival on rejection
    li t0, 4
    beq s6, t0, close                       // END_WARP must drain this scan
    li t0, 2
    bne s6, t0, try_amo

    // Static rejects must return while this producer still owns its slot.
    .insn r 0x5b, 0, 3, t0, x0, x0
    check t0, 0xffffffff
    ori t1, s5, 64
    .insn r 0x5b, 0, 3, t0, s4, t1
    check t0, 0xffffffff
    slli t1, s0, 32
    or t1, t1, s4
    .insn r 0x5b, 0, 3, t0, t1, s5
    check t0, 0xffffffff
    slli t1, s0, 32
    or t1, t1, s5
    .insn r 0x5b, 0, 3, t0, s4, t1
    check t0, 0xffffffff
    li t1, 255
    li t0, 0
    csrwi 0x00a, 1
    .insn r 0x5b, 0, 3, t0, s4, s5
    csrw 0x00a, t1
    check t0, 0xffffffff
    li t0, 0
    csrwi 0x00a, 0
    .insn r 0x5b, 0, 3, t0, s4, s5
    csrw 0x00a, t1
    check t0, 0xffffffff
    li t1, 1
    .insn r 0x5b, 0, 1, t0, s7, t1         // BAR_INIT on a locked slot
    check t0, 0xffffffff

    // M8N32K16, A at 0, B at 256. Use distinct D columns.
    li t1, (2 << 16) | 256
    .irp col,0,32,64,96,128,160,192,224
    li t2, (\col << 24)
    .insn r 0x5b, 0, 0, t0, t2, t1
    check t0
    .endr
    .insn r 0x5b, 2, 0, t0, x0, x0         // WAIT_MMA
    check t0
    .insn r 0x5b, 3, 0, t0, x0, x0         // READ D column 0
    check t0, 0x41800000
    j join

try_amo:
    li t0, 3
    bne s6, t0, join
    li t0, 0x08000000
    add t0, t0, s1
    amoadd.d t1, x0, (t0)                   // Disjoint AMO during a scan
    check t1, 0x3f803f803f803f80
    .insn r 0x5b, 3, 1, t1, s7, s8         // Already published after drain
    check t1, 1
join:
    .insn r 0x5b, 4, 1, t0, s7, s8
    check t0, 1
    li t0, 1
    bne s6, t0, report
    sc.d t1, x0, (s9)                       // Only IDX wrote since LR
    check t1, 1

report:
    sd a0, 0(s3)
    sd s10, 64(s3)
    li s10, 0
    addi t0, s3, 256
    li t1, 32
copy:
    ld t2, 0(s9)
    sd t2, 0(t0)
    addi s9, s9, 64
    addi t0, t0, 64
    addi t1, t1, -1
    bnez t1, copy
    ld t0, 144(s2)
    addi s2, s2, 256
    li t1, 4096
    add s3, s3, t1
    bnez t0, next
    .insn r 0x5b, 7, 1, x0, x0, x0
close:
    .word 0x00e0007b                        // END_WARP
    j done
    .org 0x4000
done:
    j done
