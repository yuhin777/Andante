// Untimed replay of an eight-row tile. Keep the score and logical ID
// together so the larger ID wins ties even across successive merges.
#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

using Item = std::pair<float, int>;
constexpr int rows = 8, watermark = 480;

extern "C" int trace(int stride, int end, int heads, int k, int continuous,
                     const float *scores, const int *ids,
                     int *out, int capacity) {
    const int ratio = k == 512 ? 4 : 1;
    if ((heads != 32 && heads != 64) || (k != 512 && k != 2048) ||
        stride < end || end <= k + 16 || end % (rows / ratio) || capacity < rows) return -1;
    // Only steady arrivals affect the decision. The final drain can be shorter.
    const int spacing = heads / 2 + (continuous ? 0 : 4);
    const int tail = continuous ? heads / 2 + 41 : 48;
    const int pending = (tail + spacing - 1) / spacing;
    const auto budget = static_cast<std::size_t>(k);
    std::vector<Item> live[rows];
    float cutoff[rows] = {};
    for (int r = 0; r < rows; ++r) {
        live[r].reserve(k + 512);
        for (int i = 0; i < k; ++i) live[r].emplace_back(scores[r * stride + i], i);
        cutoff[r] = std::min_element(live[r].begin(), live[r].end())->first;
    }
    int cursor = k, next = 0;
    auto advance = [&](int to) {
        bool stop = false;
        for (int r = 0; r < rows; ++r) {
            auto &v = live[r];
            // Tile ends align to a complete pool. Earlier rows see only
            // floor(visible_tokens / ratio) complete keys, even at drain.
            const int bound = end - (rows - 1 - r + ratio - 1) / ratio;
            for (int i = cursor; i < std::min(to, bound); ++i) {
                float value = scores[r * stride + i];
                if (value >= cutoff[r]) v.emplace_back(value, i);
            }
            stop |= v.size() >= budget + watermark;
        }
        cursor = to;
        return stop;
    };
    auto compact = [&](int r) {
        auto &v = live[r];
        if (v.size() <= budget) return;
        std::nth_element(v.begin(), v.begin() + k - 1, v.end(), std::greater<Item>());
        v.resize(k);
        cutoff[r] = v.back().first;
    };
    // A same-edge arrival is invisible to the registered launch decision.
    for (int issued = k + 16; issued < end; issued += 16) {
        if (!advance(issued - pending)) continue;
        advance(issued);
        if (next + 2 + 2 * rows > capacity) return -2;
        out[next++] = issued / 16;
        int count = next++;
        out[count] = 0;
        for (int r = 0; r < rows; ++r) {
            if (live[r].size() < budget + watermark) continue;
            if (live[r].size() > budget + 512) return -3;
            ++out[count];
            out[next++] = static_cast<int>(live[r].size()) - k;
            compact(r);
        }
    }
    advance(end);
    for (int r = 0; r < rows; ++r) {
        if (live[r].size() > budget + 512) return -3;
        out[next++] = static_cast<int>(live[r].size()) - k;
        compact(r);
        std::sort(live[r].begin(), live[r].end(),
                  [](auto a, auto b) { return a.second < b.second; });
        for (int j = 0; j < k; ++j)
            if (ids[r * k + j] != live[r][j].second) return -4;
    }
    return next;
}
