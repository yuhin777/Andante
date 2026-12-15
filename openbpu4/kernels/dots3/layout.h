#pragma once
// Offsets within one disjoint 32 MiB dots3 request arena.
#define HISTORY       14336
#define DDR_BASE      0x100000000
#define REQUEST_BYTES 0x2000000
#define REQUEST_COUNT 2
#define SUFFIX_ROWS   4
#define INDEX_HEADS   64
#define INDEX_TOPK    2048
#define INDEX_KEYS(n) (n)
#define INDEX_Q       0x001000
#define INDEX_K       0x010000
#define SCORES        0x110000
#define SCORE_LOG2    16
#define INDEX_IDS     0x160000
#define GLOBAL_MAP    0x180000
#define GLOBAL_KV     0x200000
#define KV_STRIDE     1152
#define GLOBAL_BYTES  (HISTORY * KV_STRIDE)
#define QUERY         0x1300000
#define OUTPUT        0x1400000
#define MAIN_HEADS    128
#define HEAD_BATCHES  1
#define QUERY_STRIDE  (MAIN_HEADS * KV_STRIDE)
#define ROW_STRIDE    (MAIN_HEADS * 1024)
#define LIST          0x0800e000
#define LIVE_LIST     0x0800d800
// Probe aperture aliases for the shared XRT driver. dots3 has one identity
// map, one KV pool, no local window, no sink and no LSE allocation.
#define LOCAL_MAP     GLOBAL_MAP
#define SINK          (GLOBAL_MAP + 4 * HISTORY)
#define LOCAL_KV      GLOBAL_KV
