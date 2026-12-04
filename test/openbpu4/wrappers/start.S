    .section .text.boot,"ax",@progbits
    .globl _start
_start:
    .word 0x00c0007b                  # START one 32-lane warp
    .insn r 0x33,0,0x60,t0,x0,x0     # lane ID
    slli t1,t0,10
    li sp,0x10031000
    add sp,sp,t1
    call check_wrappers
    .insn r 0x33,0,0x60,t0,x0,x0
    slli t0,t0,2
    li t1,0x10020000
    add t1,t1,t0
    sw a0,0(t1)
    fence
    .word 0x00e0007b                  # END
    j pass
    .section .passcode,"ax",@progbits
pass:
    .rept 64
    nop
    .endr
    j pass
