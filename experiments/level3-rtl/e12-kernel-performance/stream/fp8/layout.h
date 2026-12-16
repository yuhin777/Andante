// Constants HISTORY, INDEX_HEADS, HEAD_BATCHES, REQUEST_COUNT, SCALE_BITS,
// GLM and MISTRAL precede this file in the generated header.
#define DDR_BASE      0x100000000
#define SUFFIX_ROWS   4
#define MAIN_HEADS    64
#define INDEX_Q       0x001000
#define INDEX_K       0x010000
#if defined(FP8_EXTENDED_LAYOUT)
// Larger arenas are resolved by generate.py before this template.
#elif (GLM && HISTORY > 131072) || (MISTRAL && HISTORY > 32768)
// Up to 40,960 index keys. Keep four non-overlapping 256 KiB score rows.
#define SCORES        0x2c0000
#define SCORE_LOG2    18
#define INDEX_IDS     0x3d0000
#define GLOBAL_MAP    0x3e0000
#define GLOBAL_KV     0x480000
#if GLM
#define REQUEST_BYTES 0x5800000
#define QUERY         0x5700000
#define OUTPUT        0x5780000
#else
#define REQUEST_BYTES 0x2000000
#define QUERY         0x1f00000
#define OUTPUT        0x1f80000
#endif
#else
#define SCORES        0x240000
#define SCORE_LOG2    17
#define INDEX_IDS     0x2d0000
#define GLOBAL_MAP    0x2e0000
#if GLM && HISTORY > 32768
// Up to 32,768 index keys, 131,072 map entries and 66 MiB of compact KV.
#define REQUEST_BYTES 0x4800000
#define GLOBAL_KV     0x380000
#define QUERY         0x4600000
#define OUTPUT        0x4700000
#else
#define REQUEST_BYTES 0x2000000
#define GLOBAL_KV     0x300000
#define QUERY         0x1900000
#define OUTPUT        0x1a00000
#endif
#endif
#define ROW_STRIDE    65536
#define LIST          0x0800e000
#define LIVE_LIST     0x0800d800
#define LOCAL_MAP     GLOBAL_MAP
#define SINK          (GLOBAL_MAP + 4*HISTORY)
#define LOCAL_KV      GLOBAL_KV
#if GLM
#define INDEX_TOPK    512
#define INDEX_KEYS(n) ((n)/4)
#define KV_STRIDE     528
#define QUERY_WIDTH   512
#define TILES         34
#define LIST_SHIFT    11
#else
#define INDEX_TOPK    2048
#define INDEX_KEYS(n) (n)
#define KV_STRIDE     656
#define QUERY_WIDTH   576
#define TILES         32
#define LIST_SHIFT    13
#endif
#define GLOBAL_BYTES  (HISTORY * KV_STRIDE)
#define QUERY_STRIDE  (MAIN_HEADS * QUERY_WIDTH * 2)
#define CSA_K         INDEX_TOPK
#if INDEX_KEYS(HISTORY) <= 8192
#define LOCAL_SCORE_OFFSET 0x4000
#define CSA_TOPK_12K 1
#define CSA_SMEM_SCORES 1
#define CSA_HIST4 1
#else
#define CSA_TOPK_12K 0
#define CSA_SMEM_SCORES 0
#define CSA_HIST4 0
#endif
#define TOKEN_MASSES_64 1
