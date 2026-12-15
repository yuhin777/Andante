#pragma once
// Byte offsets within one request. A and B have disjoint data and descriptors.
#define DDR_BASE      0x100000000
#define INDEX_Q       0x001000
#define INDEX_K       0x010000
#define SUFFIX_ROWS   4
#define INDEX_HEADS   64
#define INDEX_TOPK    512
#define INDEX_KEYS(n) ((n)/4)
#define REQUEST_COUNT 2
#define KV_STRIDE     37376
#define LOCAL_BYTES   (8*KV_STRIDE)
#define GLOBAL_BYTES  (GLOBAL_PAGES*KV_STRIDE)
#define ROW_STRIDE    65536
#define LIST          0x0800e000
#if HISTORY == 24576
// Native producer scratch for an optional resident score row, before Main.
#define LOCAL_SCORE_OFFSET 0x4000
#define REQUEST_BYTES 0x1000000
#define SCORES        0x100000
#define SCORE_LOG2    16
#define INDEX_IDS     0x140000
#define LOCAL_MAP     0x150000
#define GLOBAL_MAP    0x151000
#define SINK          0x152000
#define LOCAL_KV      0x180000
#define GLOBAL_KV     0x200000
#define GLOBAL_PAGES  256
#define QUERY         0xc00000
#define OUTPUT        0xd00000
#define LSE           0xe00000
#elif HISTORY == 90112
#define REQUEST_BYTES 0x2000000
#define SCORES        0x200000
#define SCORE_LOG2    17
#define INDEX_IDS     0x280000
#define LOCAL_MAP     0x290000
#define GLOBAL_MAP    0x292000
#define SINK          0x293000
#define LOCAL_KV      0x300000
#define GLOBAL_KV     0x380000
#define GLOBAL_PAGES  512
#define QUERY         0x1800000
#define OUTPUT        0x1900000
#define LSE           0x1a00000
#else
#error Unsupported CSA history
#endif
#if HEAD_BATCHES != 2 && HEAD_BATCHES != 4 && HEAD_BATCHES != 8
#error A cohort requires two complete M8 batches
#endif
