#pragma once

// Offsets from logical DDR (DdrBase = 0x1_0000_0000).
// Supports up to 4 cores, Q <= 16 jobs, R <= 32 (full attention up to Q*R <= 160),
// and b <= 128 historical blocks (129 blocks total including forced block b).
#define MSA_DDR_BYTES       0x03000000

#define MSA_DESC_BASE       0x00000000
#define MSA_QVAL_BASE       0x00010000
#define MSA_QVAL_STRIDE     0x00000800
#define MSA_QSCALE_BASE     0x00018000
#define MSA_QSCALE_STRIDE   0x00000080
#define MSA_Q_BF16          0x00020000

// Writable validation outputs (initialized to 0xa5 before launch).
#define MSA_IDS_OUT         0x00100000
#define MSA_IDS_STRIDE      0x00000800
#define MSA_OUT_BF16        0x00110000
#define MSA_OUT_END         0x00160000

// Up to 4 independent KV pools (shared-KV uses pool 0; distinct-KV uses pool h).
#define MSA_KV_BASE         0x00200000
#define MSA_POOL_STRIDE     0x00a00000
#define MSA_POOL_KVAL       0x00000000
#define MSA_POOL_KSCALE     0x00100000
#define MSA_POOL_K_BF16     0x00120000
#define MSA_POOL_V_BF16     0x00540000
#define MSA_POOL_END        0x00948000
