#include "bf16_mma.h"

enum {
    DIM = 16,
    ROW_BYTES = DIM * sizeof(uint16_t),
    WORDS = DIM * DIM,
    A0 = 0x1240, B0 = 0x8240,
    A1 = 0x10580, B1 = 0x1e480,
    D = 0x14240
};

#define SMEM_BASE UINT32_C(0xff000000)
#define GEMMINI_MMIO ((volatile uint32_t *)(SMEM_BASE + 0x23000u))
extern const uint16_t operands[4][WORDS];
extern volatile uint32_t begin_signature[];

/* The Virgo Gemmini command window takes two 64-bit arguments in pairs
 * of RV32 stores. The final instruction store submits the command. */
static void gemmini_command(uint32_t funct, uint32_t rs1_lo, uint32_t rs1_hi,
                            uint32_t rs2_lo, uint32_t rs2_hi) {
    GEMMINI_MMIO[0x10 / 4] = rs1_lo;
    GEMMINI_MMIO[0x14 / 4] = rs1_hi;
    GEMMINI_MMIO[0x18 / 4] = rs2_lo;
    GEMMINI_MMIO[0x1c / 4] = rs2_hi;
    GEMMINI_MMIO[0] = (funct << 25) | 0x0020b07bu;
}

/* k_MVIN addresses the shared scratchpad in 32-byte rows. Each operation
 * fetches a packed 16x16 tile from DRAM using the configured source stride. */
static void dma_tile(const uint16_t *src, uint32_t offset) {
    gemmini_command(2, (uintptr_t)src, 0, offset / ROW_BYTES, (DIM << 16) | DIM);
    while (GEMMINI_MMIO[0x20 / 4] & 1u) {}
}

static void snapshot(volatile uint32_t *dst) {
    volatile uint32_t *region = (volatile uint32_t *)(SMEM_BASE + D - 4);
    for (unsigned i = 0; i < WORDS + 2; ++i)
        dst[i] = region[i];
}

void run_tile(void) {
    volatile uint32_t *d = (volatile uint32_t *)(SMEM_BASE + D);
    d[-1] = 0xabcddcbau;
    for (unsigned i = 0; i < WORDS; ++i)
        d[i] = 0x7fc12345u;
    d[WORDS] = 0x1badc0deu;

    /* Same CONFIG_LD encoding as Virgo Hopper, including its identity scale.
     * The BF16 configuration copies the 16-bit payloads verbatim. */
    gemmini_command(0, (DIM << 16) | (1u << 8) | 1u, 0x3c00, ROW_BYTES, 0);

    dma_tile(operands[0], A0);
    dma_tile(operands[1], B0);
    bf16_mma(A0, B0, D, false);
    snapshot(begin_signature);

    dma_tile(operands[2], A1);
    dma_tile(operands[3], B1);
    bf16_mma(A1, B1, D, true);
    snapshot(begin_signature + WORDS + 2);
}
