ENTRY(_start)
SECTIONS {
    . = 0x80000000;
    .text : { *(.text.start) *(.text .text.*) }
    .tohost ALIGN(4096) : { *(.tohost) }
    .operands ALIGN(4096) : { *(.operands) }
    .signature ALIGN(4096) : { *(.signature) }
    .bss (NOLOAD) : { *(.bss .bss.*) }
}
