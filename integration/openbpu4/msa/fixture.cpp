#include "fixture.hpp"
#include <fstream>

int main() {
    check_exp();
    const auto in = make_inputs();
    const auto bytes = pack(in);
    std::ofstream panels("panels.bin", std::ios::binary);
    panels.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    panels.close();
    if (!panels) return 1;
    for (unsigned c = 0; c < cases; ++c) {
        const auto ref = reference(in, c);
        std::printf("case %u scores %g %g %g IDs %u %u output", c, ref.scores[0],
                    ref.scores[1], ref.scores[2], ref.ids[0], ref.ids[1]);
        for (auto word : ref.output) std::printf(" %04x", word);
        std::puts("");
    }
    return 0;
}
