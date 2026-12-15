OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS {
    . = 0x80000000;
    .text : { *(.text.boot) *(.text) *(.text.csa_producer) *(.text.workers) }
    ASSERT(. <= 0x80004000, "producer overlaps done PC")
    . = 0x80004000;
    .done : { *(.text.done) }
    .attention : { *(.text.attention) }
    ASSERT(. <= 0x80008000, "attention exceeds IRAM")
    /DISCARD/ : { *(.note*) *(.comment) *(.riscv.attributes) }
}
