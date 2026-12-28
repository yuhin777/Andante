// After all local Main CTAs for request j have retired, both harts
// rendezvous before either can submit the next request. One writer
// publishes each cache line. Only its peer consumes and restores it.
// The fixtures reserve the two lines in the gap before INDEX_Q.
#if INDEX_Q < 640 || SUFFIX_ROWS != 4
#error "Two disjoint rendezvous lines are required"
#endif
.macro one_join j
    .word 0x00c0007b
    li t0, (DDR_BASE + (\j)*REQUEST_BYTES + 512)
    csrr t1, mhartid
    slli t1, t1, 6
    add t0, t0, t1
    xori t2, t0, 64
    .insn r 0x5b, 7, 1, t6, zero, zero
    bnez t6, .Ljoin_invalid\@
    li t3, 1
    csrw 0x00a, t3
    sw t3, 0(t0)
    li t4, 255
    csrw 0x00a, t4
.Ljoin_poll\@:
    // Publish the local word and invalidate a cached peer miss on retry.
    .insn r 0x5b, 7, 1, t6, zero, zero
    bnez t6, .Ljoin_invalid\@
    lw t5, 0(t2)
    bne t5, t3, .Ljoin_poll\@
    li t5, -1515870811
    csrw 0x00a, t3
    sw t5, 0(t2)
    csrw 0x00a, t4
    .insn r 0x5b, 7, 1, t6, zero, zero
    bnez t6, .Ljoin_invalid\@
    .word 0x00e0007b
    j .Ljoin_end\@
.Ljoin_invalid\@:
    .word 0
.Ljoin_end\@:
.endm
