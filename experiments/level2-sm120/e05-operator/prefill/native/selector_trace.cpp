// Untimed replay of an eight-row, 64-head token tile. Keep the score and
// token together so the larger ID wins ties even across successive merges.
#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

using Item = std::pair<float, int>;
constexpr int k = 2048, rows = 8, watermark = 480, pending = 2;

extern "C" int trace(int stride, int end, const float *scores, const int *ids,
                     int *out, int capacity) {
    if (stride < end || end <= k + 16 || end % rows || capacity < rows) return -1;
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
            for (int i = cursor; i < std::min(to, end - 7 + r); ++i) {
                float value = scores[r * stride + i];
                if (value >= cutoff[r]) v.emplace_back(value, i);
            }
            stop |= v.size() >= k + watermark;
        }
        cursor = to;
        return stop;
    };
    auto compact = [&](int r) {
        auto &v = live[r];
        if (v.size() <= k) return;
        std::nth_element(v.begin(), v.begin() + k - 1, v.end(), std::greater<Item>());
        v.resize(k);
        cutoff[r] = v.back().first;
    };
    // ceil(48 / (4 + 64 / 2)) keys remain in flight at launch.
    for (int issued = k + 16; issued < end; issued += 16) {
        if (!advance(issued - pending)) continue;
        advance(issued);
        if (next + 2 + 2 * rows > capacity) return -2;
        out[next++] = issued / 16;
        int count = next++;
        out[count] = 0;
        for (int r = 0; r < rows; ++r) {
            if (live[r].size() < k + watermark) continue;
            if (live[r].size() > k + 512) return -3;
            ++out[count];
            out[next++] = static_cast<int>(live[r].size()) - k;
            compact(r);
        }
    }
    advance(end);
    for (int r = 0; r < rows; ++r) {
        if (live[r].size() > k + 512) return -3;
        out[next++] = static_cast<int>(live[r].size()) - k;
        compact(r);
        std::sort(live[r].begin(), live[r].end(),
                  [](auto a, auto b) { return a.second < b.second; });
        for (int j = 0; j < k; ++j)
            if (ids[r * k + j] != live[r][j].second) return -4;
    }
    return next;
}
