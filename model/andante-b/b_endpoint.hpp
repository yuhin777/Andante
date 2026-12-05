#ifndef ANDANTE_B_ENDPOINT_HPP
#define ANDANTE_B_ENDPOINT_HPP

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
bool receive(mem_fetch *packet);
}

#endif
