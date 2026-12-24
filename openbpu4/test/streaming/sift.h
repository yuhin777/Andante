#pragma once
#include <cstdint>
#include <utility>
#include <vector>

using Record = std::pair<uint32_t, unsigned>;

// Predict service from the path in the cleared, fixed-size tree. Callers
// independently check admission and the final sorted IDs.
inline unsigned sift(std::vector<Record> &slots, Record item) {
    unsigned hole = 0, clocks = 1;
    for (unsigned child = 1; child < slots.size(); child = 2 * hole) {
        clocks += 2;
        if (child != 1 && slots[child + 1] < slots[child]) ++child;
        if (item <= slots[child]) {
            slots[hole] = item;
            return clocks;
        }
        slots[hole] = slots[child];
        hole = child;
    }
    slots[hole] = item;
    return clocks + 1;
}
