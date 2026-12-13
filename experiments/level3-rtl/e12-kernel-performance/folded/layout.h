#pragma once
// Two disjoint request arenas. Numbers are byte offsets in a 16 MiB arena.
#define REQUEST_BYTES 0x1000000
#define DDR_BASE      0x100000000
#define INDEX_Q       0x001000
#define INDEX_K       0x010000
#define SCORES        0x100000
#define INDEX_IDS     0x140000
#define LOCAL_MAP     0x150000
#define GLOBAL_MAP    0x151000
#define SINK          0x152000
#define LOCAL_KV      0x180000
#define GLOBAL_KV     0x200000
#define QUERY         0xc00000
#define OUTPUT        0xd00000
#define LSE           0xe00000
#define KV_STRIDE     37376
#define LOCAL_BYTES   (8*KV_STRIDE)
#define GLOBAL_BYTES  (256*KV_STRIDE)
#define ROW_STRIDE    65536
#define LIST          0x0800e000
