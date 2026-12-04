    .section .text.boot,"ax",@progbits
    .globl _start
_start:
    .macro run_case id
    .word 0x00c0007b
    .insn r 0x33,0,0x60,t0,x0,x0
    slli t1,t0,10
    li sp,0x10031000
    add sp,sp,t1
    li a0,\id
    call kernel_main
    .word 0x00e0007b
    .endm
    run_case 0
    run_case 1
    j msa_pass
    .section .passcode,"ax",@progbits
msa_pass:
    .rept 64
    nop
    .endr
    j msa_pass
