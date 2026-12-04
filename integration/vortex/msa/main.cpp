#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <vortex2.h>
#include <dxa.h>
#include "fixture.hpp"

#define CHECK(call) do { if ((call) != 0) { std::fprintf(stderr, "%s failed\n", #call); std::exit(1); } } while (0)

int main() {
    check_exp();
    const auto in = make_inputs();
    const auto data = pack(in);
    std::array<result, cases> results;
    std::memset(results.data(), 0xa5, sizeof(results));
    vx_device_h dev;
    vx_queue_h queue;
    vx_module_h module;
    vx_kernel_h kernel;
    vx_buffer_h src, dst;
    CHECK(vx_device_open(0, &dev));
    vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
    CHECK(vx_queue_create(dev, &qi, &queue));
    CHECK(vx_module_load_file(dev, "kernel.vxbin", &module));
    CHECK(vx_module_get_kernel(module, "main", &kernel));
    CHECK(vx_buffer_create(dev, data.size(), VX_MEM_READ, &src));
    CHECK(vx_buffer_create(dev, sizeof(results), VX_MEM_READ_WRITE, &dst));
    uint64_t src_addr;
    kernel_args args{};
    CHECK(vx_buffer_address(src, &src_addr));
    CHECK(vx_buffer_address(dst, &args.results));
    CHECK(vx_enqueue_write(queue, src, 0, data.data(), data.size(), 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(queue, dst, 0, results.data(), sizeof(results), 0, nullptr, nullptr));
    CHECK(vortex::dxa::program_1d(dev, 0, src_addr, data.size() / 4, panel_bytes / 4, 4));
    vx_launch_info_t launch{};
    launch.struct_size = sizeof(launch);
    launch.kernel = kernel;
    launch.args_host = &args;
    launch.args_size = sizeof(args);
    launch.ndim = 1;
    launch.grid_dim[0] = cases;
    launch.block_dim[0] = rows;
    launch.lmem_size = 2 * panel_bytes + tokens * sizeof(uint16_t);
    for (unsigned c = 0; c < cases; ++c) {
        std::printf("MSA_BUFFER case=%u score=0x%llx k=0x%llx v=0x%llx panel_bytes=%u indices=0x%llx output=0x%llx output_bytes=%zu\n",
            c, (unsigned long long)(src_addr + c * score_panels * panel_bytes),
            (unsigned long long)(src_addr + key_base * panel_bytes),
            (unsigned long long)(src_addr + value_base * panel_bytes), panel_bytes,
            (unsigned long long)(args.results + c * sizeof(result) + offsetof(result, ids)),
            (unsigned long long)(args.results + c * sizeof(result) + offsetof(result, output)), sizeof(result::output));
    }
    std::fflush(stdout);
    CHECK(vx_enqueue_launch(queue, &launch, 0, nullptr, nullptr));
    CHECK(vx_enqueue_read(queue, results.data(), dst, 0, sizeof(results), 0, nullptr, nullptr));
    CHECK(vx_queue_finish(queue, VX_TIMEOUT_INFINITE));
    unsigned errors = 0;
    for (unsigned c = 0; c < cases; ++c) {
        const auto want = reference(in, c);
        const auto& got = results[c];
        errors += !std::equal(want.ids, want.ids + kept, got.ids) || got.errors != 0;
        for (unsigned b = 0; b < blocks; ++b) errors += want.scores[b] != got.scores[b];
        double max_error = 0;
        for (unsigned d = 0; d < dim; ++d) {
            const double error = std::abs(double(from_bf16(got.output[d])) - want.ideal[d]);
            max_error = std::max(max_error, error);
            if (got.output[d] != want.output[d] || !(error <= 0.125)) {
                std::fprintf(stderr, "case %u output[%u]=%04x expected=%04x dense=%.7f\n",
                             c, d, got.output[d], want.output[d], want.ideal[d]);
                ++errors;
            }
        }
        std::printf("MSA_RESULT case=%u scores=%.2f,%.2f,%.2f ids=%u,%u expected=%u,%u status=%u max_dense_error=%.8f output=",
                    c, got.scores[0], got.scores[1], got.scores[2], got.ids[0], got.ids[1], want.ids[0], want.ids[1], got.errors, max_error);
        for (auto x : got.output) std::printf("%04x ", x);
        std::printf("\nMSA_MCYCLE case=%u begin=%u scales_ready=%u selected=%u keys0=%u weights0=%u partial0=%u keys1=%u weights1=%u partial1=%u output_done=%u\n",
                    c, got.cycles[begin], got.cycles[scales_ready], got.cycles[selected], got.cycles[keys0_ready], got.cycles[weights0_ready], got.cycles[partial0_ready],
                    got.cycles[keys1_ready], got.cycles[weights1_ready], got.cycles[partial1_ready], got.cycles[output_done]);
    }
    CHECK(vx_buffer_release(src));
    CHECK(vx_buffer_release(dst));
    CHECK(vx_kernel_release(kernel));
    CHECK(vx_module_release(module));
    CHECK(vx_queue_release(queue));
    CHECK(vx_device_release(dev));
    std::printf("MSA errors=%u\n", errors);
    return errors != 0;
}
