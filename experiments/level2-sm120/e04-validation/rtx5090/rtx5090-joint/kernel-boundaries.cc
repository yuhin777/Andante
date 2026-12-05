// Observe the existing completion callback and its timestamp fields without changing simulated time.
// Build against the exact simulator source and the same FLASH_GPGPU_SIM_OMP setting.
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include "kernel_info.h"

class gpgpu_sim;
extern "C" void completed(gpgpu_sim*, kernel_info_t*)
    asm("_ZN9gpgpu_sim15set_kernel_doneEP13kernel_info_t");

extern "C" void completed(gpgpu_sim* simulator, kernel_info_t* kernel) {
    using Callback = void (*)(gpgpu_sim*, kernel_info_t*);
    static const auto original = reinterpret_cast<Callback>(
        dlsym(RTLD_NEXT, "_ZN9gpgpu_sim15set_kernel_doneEP13kernel_info_t"));
    if (!original) {
        std::fprintf(stderr, "Cannot resolve the simulator completion callback\n");
        std::abort();
    }
    original(simulator, kernel);
    std::printf("observed_kernel_uid=%u first_issue=%llu retired=%llu\n",
                kernel->get_uid(), kernel->start_cycle, kernel->end_cycle);
}
