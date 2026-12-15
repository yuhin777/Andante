// Reuse the two-row Folded submission loop with the actual arena stride.
#define IMAGE_BASE (DDR_BASE + REQUEST*REQUEST_BYTES)
#define SCAN_ROWS SUFFIX_ROWS
#include "../short/scan.S"
