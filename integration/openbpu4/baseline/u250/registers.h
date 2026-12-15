#pragma once

// Byte offsets for xrt::ip. Read 64-bit values low word first, after done and idle.
namespace ob4_csr {
constexpr unsigned Control = 0x00, CodeBuffer = 0x10, DataBuffer = 0x18, DdrBytes = 0x20;
constexpr unsigned ExpectedCtas = 0x28, Timeout = 0x30, Error = 0x38, Drain = 0x3c;
constexpr unsigned ErrorAddress = 0x40, Elapsed = 0x48, Hits = 0x50, Misses = 0x54;
constexpr unsigned TmaHits = 0x58, L1dHits = 0x5c, Releases = 0x60, Engines = 0x64;
constexpr unsigned Start = 1, Done = 2, Idle = 4, Ready = 8, HasIdx = 1u << 31;

constexpr unsigned native(unsigned core) { return 0x100 + 0x100 * core; }
constexpr unsigned NativeLast = 0x80, NativeWords = 18;

// Check Engines for the image capability before accessing optional registers.
constexpr unsigned HasFold = 1u << 30, ScanRows = 0x2c;
constexpr unsigned FaultTileRow = 0x68, FaultIdHead = 0x6c;  // HasFold only
// Legacy HasIdx only, except the L2 bank shared by both extensions.
constexpr unsigned FaultCookie = 0x68, FaultDetail = 0x6c;
constexpr unsigned idx(unsigned core) { return 0x400 + 0x200 * core; }
constexpr unsigned IdxLast = 0xc0, IdxCounters = 24, IdxSnapshotFields = 34;
constexpr unsigned L2 = 0x800, L2Counters = 13;
} // namespace ob4_csr
