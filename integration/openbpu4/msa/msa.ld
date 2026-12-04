ENTRY(_start)
SECTIONS {
    . = 0x80000000;
    .text : { KEEP(*(.text.boot)) *(.text .text.*) }
    ASSERT(. < 0x80004000, "kernel overlaps the test completion page")
    . = 0x80004000;
    .pass : { KEEP(*(.passcode)) }
    . = 0x1003c000;
    .data : { *(.rodata .rodata.* .srodata .srodata.* .data .data.* .sdata .sdata.*) }
    .bss (NOLOAD) : { *(.bss .bss.* .sbss .sbss.* COMMON) }
    /DISCARD/ : { *(.comment .eh_frame .eh_frame.*) }
}
