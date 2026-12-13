#pragma once
// Two disjoint request arenas. Numbers are byte offsets in a 16 MiB arena.
// The default four-row CSA layout remains byte-compatible with the short run.
#define REQUEST_BYTES 0x1000000
#define DDR_BASE      0x100000000
#define INDEX_Q       0x001000
#if defined(PROFILE_CSA) || defined(PROFILE_GLM) || defined(PROFILE_KIMI) || defined(PROFILE_MISTRAL) || defined(PROFILE_ERNIE)
#define SUFFIX_ROWS   16
#define INDEX_K       0x020000
#define SCORES        0x260000
#define SCORE_LOG2    17
#define INDEX_IDS     0x460000
#define LOCAL_MAP     0x480000
#define GLOBAL_MAP    0x481000
#define SINK          0x482000
#define LOCAL_KV      0x500000
#define GLOBAL_KV     0x580000
#define GLOBAL_PAGES  128
#else
#define SUFFIX_ROWS   4
#define INDEX_K       0x010000
#define SCORES        0x100000
#define SCORE_LOG2    16
#define INDEX_IDS     0x140000
#define LOCAL_MAP     0x150000
#define GLOBAL_MAP    0x151000
#define SINK          0x152000
#define LOCAL_KV      0x180000
#define GLOBAL_KV     0x200000
#define GLOBAL_PAGES  256
#endif
#define QUERY         0xc00000
#define OUTPUT        0xd00000
#define LSE           0xe00000
#define KV_STRIDE     37376
#define LOCAL_BYTES   (8*KV_STRIDE)
#define GLOBAL_BYTES  (GLOBAL_PAGES*KV_STRIDE)
#define ROW_STRIDE    65536
#define LIST          0x0800e000

#if defined(PROFILE_GLM) || defined(PROFILE_KIMI) || defined(PROFILE_MISTRAL)
#define INDEX_HEADS   32
#else
#define INDEX_HEADS   64
#endif
#if defined(PROFILE_KIMI) || defined(PROFILE_MISTRAL) || defined(PROFILE_ERNIE)
#define INDEX_TOPK    2048
#else
#define INDEX_TOPK    512
#endif
#if defined(PROFILE_ERNIE)
#define INDEX_KEYS(n) ((n)-128)
#elif defined(PROFILE_KIMI) || defined(PROFILE_MISTRAL)
#define INDEX_KEYS(n) (n)
#else
#define INDEX_KEYS(n) ((n)/4)
#endif
#ifndef HEAD_BATCHES
#define HEAD_BATCHES  1
#endif
#ifndef REQUEST_COUNT
#define REQUEST_COUNT 2
#endif
