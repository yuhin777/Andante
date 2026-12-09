#include "fixture.hpp"
#include <fstream>

// Keep the original device image and exact record generator independent of
// the dense error metric. This sidecar contains only host FP64 references.
int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "shared") && std::strcmp(argv[1], "distinct")))
        return 2;
    const bool distinct = std::strcmp(argv[1], "shared") != 0;
    std::ofstream ideal("ideal.bin", std::ios::binary);
    for (unsigned hart = 0; hart < 4; ++hart) {
        auto in = make_inputs();
        if (distinct) {
            if (hart & 1) std::swap(in.ki[0], in.ki[1]);
            for (auto& block : in.v)
                for (auto& token : block)
                    for (auto& value : token) value += 2 * hart;
        }
        for (unsigned c = 0; c < cases; ++c) {
            const auto ref = reference(in, c);
            ideal.write(reinterpret_cast<const char*>(ref.ideal), sizeof(ref.ideal));
        }
    }
    ideal.close();
    return !ideal;
}
