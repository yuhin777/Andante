.section .text.start,"ax"
.globl _start
_start:
    csrr t0, mhartid
    bnez t0, .Lidle
    la sp, stack_top
    call run_tile
    fence rw,rw
    la t0, tohost
    li t1, 1
    sw t1, 0(t0)
.Lidle:
    j .Lidle

.section .tohost,"aw",@progbits
.balign 64
.globl tohost, fromhost
tohost:   .dword 0
fromhost: .dword 0

.section .operands,"a",@progbits
.balign 64
.globl operands
operands: .incbin "operands.bin"

.section .signature,"aw",@progbits
.balign 64
.globl begin_signature, end_signature
begin_signature: .fill (16 * 16 + 2) * 2, 4, 0xdeadbeef
end_signature:

.section .bss.stack,"aw",@nobits
.balign 16
.space 4096
stack_top:
