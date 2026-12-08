ENTRY(_start)
SECTIONS {
    . = 0x80000000;
    .text : { KEEP(*(.text.boot)) *(.text .text.*) }
    ASSERT(. <= 0x80004000, "kernel overlaps the completion PC")
    . = 0x80004000;
    .pass : { KEEP(*(.passcode)) }
    .data : { *(.rodata* .srodata* .data* .sdata* .bss* .sbss* COMMON) }
    ASSERT(SIZEOF(.data) == 0, "I-RAM cannot serve data loads")
    /DISCARD/ : { *(.comment .eh_frame .eh_frame.*) }
}
