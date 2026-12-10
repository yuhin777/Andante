    .section .text.boot,"ax",@progbits
    .globl _start
_start:
    .macro run_case id
    .word 0x00c0007b               // START_WARP x0
    .insn r 0x33, 0, 0x60, a1, x0, x0
    csrr a2, mhartid
    // Eight descending 2 KiB stacks. IDX reserves the upper SMEM region.
#ifdef M3_IDX
    li sp, 0x08008800
#else
    li sp, 0x0800c800
#endif
    slli t0, a1, 11
    add sp, sp, t0
    li a0, \id
    call kernel_main
    .word 0x00e0007b               // END_WARP
    .endm
    run_case 0
    run_case 1
    j done
    .section .passcode,"ax",@progbits
done:
    j done
