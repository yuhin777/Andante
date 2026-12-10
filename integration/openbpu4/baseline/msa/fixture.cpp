#include "fixture.hpp"
#include "layout.h"
#include <fstream>

namespace {
using namespace m3;

// Pack the logical Vortex inputs directly into M8 panels. Q is copied once.
void pack_pool(uint8_t* p, const inputs& in) {
    for (unsigned r = 0; r < 8; ++r) {
        for (unsigned h = 0; h < 2; ++h)
            pack_index(p + 256*h + 32*r, in.qi, h);
        for (unsigned d = 0; d < dim; ++d)
            pack_bf16(p + 512 + 32*r + 2*d, in.q[d]);
    }
    for (unsigned b = 0; b < blocks; ++b) {
        for (unsigned t = 0; t < tokens; ++t) {
            for (unsigned c = 0; c < cases; ++c) {
                for (unsigned h = 0; h < 2; ++h) {
                    const unsigned tile = ((c*blocks + b)*4 + t/32)*2 + h;
                    pack_index(p + mx_keys + 1024*tile + 32*(t%32), in.ki[c][b][t], h);
                }
            }
            for (unsigned d = 0; d < dim; ++d) {
                pack_bf16(p + keys + b*block_bytes + 32*t + 2*d, in.k[b][t][d]);
                pack_bf16(p + values + b*block_bytes + 512*(t/16) + 32*d + 2*(t%16),
                          in.v[b][t][d]);
            }
        }
    }
}
}

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "shared") && std::strcmp(argv[1], "distinct")))
        return 2;
    const uint32_t stride = std::strcmp(argv[1], "shared") ? 0x40000 : 0;
    std::vector<uint8_t> image(16u << 20);
    std::memcpy(image.data() + pool_stride_addr, &stride, sizeof(stride));
    std::ofstream oracle("oracle.bin", std::ios::binary);
    for (unsigned hart = 0; hart < 4; ++hart) {
        auto in = make_inputs();
        if (stride) {
            // Alternate the winning block and distinguish even same-ID outputs.
            if (hart & 1) std::swap(in.ki[0], in.ki[1]);
            for (auto& block : in.v)
                for (auto& token : block)
                    for (auto& x : token) x += 2 * hart;
        }
        if (stride || !hart) pack_pool(image.data() + stride*hart, in);
        std::memset(image.data() + output_offset + hart*workspace, 0xa5, cases*sizeof(result));
        for (unsigned c = 0; c < cases; ++c) {
            const auto ref = reference(in, c);
            result record{};
            for (unsigned s = 0; s < stages; ++s) record.cycles[s] = s;
            std::copy_n(ref.scores, blocks, record.scores);
            std::copy_n(ref.ids, kept, record.ids);
            std::copy_n(ref.output, dim, record.output);
            oracle.write(reinterpret_cast<const char*>(&record), sizeof(record));
        }
    }
    std::ofstream data("ddr.bin", std::ios::binary);
    data.write(reinterpret_cast<const char*>(image.data()), image.size());
    data.close();
    oracle.close();
    return !data || !oracle;
}
