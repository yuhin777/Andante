#pragma once

// Offsets from logical DDR. A request has at most 128 consecutive query rows.
// The local map retains eight pages, enough for all overlapping 128-token windows.
#define CSA_COMPRESSED 0x01000000
#define CSA_LOCAL      0x03000000
#define CSA_LOCAL_MAP  0x03080000
#define CSA_GLOBAL_MAP 0x03082000
#define CSA_POSITION   0x03090000
#define CSA_SINK       0x030a0000
#define CSA_QUERY      0x03100000
#define CSA_OUTPUT     0x03900000
#define CSA_LSE        0x04100000
