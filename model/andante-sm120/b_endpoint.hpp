#ifndef ANDANTE_B_ENDPOINT_HPP
#define ANDANTE_B_ENDPOINT_HPP

#include <cstddef>
#include <cstdint>

class gpgpu_sim;
class kernel_info_t;
class simt_core_cluster;
class mem_fetch;

namespace andante_b {
bool acquire(gpgpu_sim *gpu, kernel_info_t *kernel);
bool holds(const kernel_info_t *kernel);
bool active();
bool progressed();
void cycle(gpgpu_sim *gpu, simt_core_cluster **clusters);
void finish_core_cycle(gpgpu_sim *gpu);
bool receive(mem_fetch *packet);

void stage_mmio_write(unsigned sid, unsigned wid, unsigned lane, uint64_t addr,
                      std::size_t size, uint64_t value);
bool try_commit_mmio_write(gpgpu_sim *gpu, mem_fetch *mf, uint64_t cycle);

void note_sm_attention_mma(unsigned sm_id, uint64_t cycle);
void note_ldst_response(gpgpu_sim *gpu, mem_fetch *mf, uint64_t cycle);
void note_global_write(gpgpu_sim *gpu, mem_fetch *mf, uint64_t cycle);
void flush_trace(gpgpu_sim *gpu);
}  // namespace andante_b

#endif
