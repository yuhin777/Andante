# Report success through FESVR once the ROM transfers control to DRAM.
.globl _start
_start:
  la t0, tohost
  li t1, 1
  sw t1, 0(t0)
1: j 1b
.section .tohost,"aw",@progbits
.balign 8
.globl tohost
tohost: .dword 0
.globl fromhost
fromhost: .dword 0
