// Diagnostic interposer for one CTA, shared address and phase of the release
// timing model. Build against the same release headers as the loaded runtime.
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

#include "src/gpgpu-sim/flash/mbarrier.h"

using flash_gpgpu_sim::mbarrier_manager_t;

namespace {
unsigned long required(const char* name) {
    const char* value = std::getenv(name);
    char* end = nullptr;
    const unsigned long result = value ? std::strtoul(value, &end, 0) : 0;
    if (!value || end == value || *end != '\0') {
        std::fprintf(stderr, "Set %s to an integer.\n", name);
        std::abort();
    }
    return result;
}

bool selected(int cta, unsigned long addr, int phase) {
    static const auto target = required("TRACE_CTA");
    static const auto address = required("TRACE_ADDR");
    static const auto generation = required("TRACE_PHASE");
    return static_cast<unsigned long>(cta) == target && addr == address &&
           static_cast<unsigned long>(phase) == generation;
}

template<typename F> F original(const char* symbol) {
    auto func = reinterpret_cast<F>(dlsym(RTLD_NEXT, symbol));
    if (!func) std::abort();
    return func;
}

// All selected operations belong to the one barrier manager on the target SM.
int expected = 0;
int completed = 0;
bool captured = false;

template<typename Barrier>
void snapshot(const char* op, int warp, int amount, int before, const Barrier& b) {
    std::fprintf(stderr, "CREDIT op=%s cta=%d slot=%d warp=%d addr=%#lx "
                 "phase_after=%d arrivals_after=%d tx_before=%d amount=%d "
                 "tx_after=%d expected=%d completed=%d waiting=%zu\n", op,
                 b.m_sw_cta_id, b.m_hw_cta_id, warp,
                 static_cast<unsigned long>(b.m_addr), b.m_phase,
                 b.m_pending_arrival_count, before, amount, b.m_tx_count,
                 expected, completed, b.m_waiting_warps.size());
    if (!captured && expected > 0 && completed == expected &&
        b.m_pending_arrival_count == 0 && b.m_tx_count > 0 && !b.m_waiting_warps.empty()) {
        captured = true;
        if (std::getenv("TRACE_TRAP")) std::raise(SIGTRAP);
    }
}
}  // namespace

std::set<int> mbarrier_manager_t::complete_tx(gpgpu_sim* gpu, const thread_index_t& idx,
                                              uint64_t addr, int count) {
    using F = std::set<int>(*)(mbarrier_manager_t*, gpgpu_sim*, const thread_index_t&, uint64_t, int);
    static F call = original<F>("_ZN15flash_gpgpu_sim18mbarrier_manager_t11complete_txEP9gpgpu_simRKNS0_14thread_index_tEmi");
    auto* b = get_mbarrier(idx.sw_cta_id, addr);
    if (!b || !selected(idx.sw_cta_id, addr, b->m_phase)) return call(this, gpu, idx, addr, count);
    int before = b->m_tx_count;
    auto released = call(this, gpu, idx, addr, count);
    completed += count;
    snapshot("complete", idx.sw_warp_id, count, before, *b);
    return released;
}

void mbarrier_manager_t::expect_tx(gpgpu_sim* gpu, const thread_index_t& idx,
                                   uint64_t addr, int count) {
    using F = void(*)(mbarrier_manager_t*, gpgpu_sim*, const thread_index_t&, uint64_t, int);
    static F call = original<F>("_ZN15flash_gpgpu_sim18mbarrier_manager_t9expect_txEP9gpgpu_simRKNS0_14thread_index_tEmi");
    auto* b = get_mbarrier(idx.sw_cta_id, addr);
    if (!b || !selected(idx.sw_cta_id, addr, b->m_phase)) return call(this, gpu, idx, addr, count);
    int before = b->m_tx_count;
    call(this, gpu, idx, addr, count);
    expected += count;
    snapshot("expect", idx.sw_warp_id, count, before, *b);
}

bool mbarrier_manager_t::try_wait(gpgpu_sim* gpu, const thread_index_t& idx,
                                  uint64_t addr, int parity) {
    using F = bool(*)(mbarrier_manager_t*, gpgpu_sim*, const thread_index_t&, uint64_t, int);
    static F call = original<F>("_ZN15flash_gpgpu_sim18mbarrier_manager_t8try_waitEP9gpgpu_simRKNS0_14thread_index_tEmi");
    auto* b = get_mbarrier(idx.sw_cta_id, addr);
    if (b && b->m_phase > 0 && selected(idx.sw_cta_id, addr, b->m_phase - 1) &&
        !captured &&
        parity == ((b->m_phase - 1) & 1)) {
        bool ready = call(this, gpu, idx, addr, parity);
        if (ready) {
            captured = true;
            snapshot("wait-ready", idx.sw_warp_id, parity, b->m_tx_count, *b);
            if (std::getenv("TRACE_TRAP")) std::raise(SIGTRAP);
        }
        return ready;
    }
    if (!b || !selected(idx.sw_cta_id, addr, b->m_phase)) return call(this, gpu, idx, addr, parity);
    int before = b->m_tx_count;
    bool was_waiting = b->m_waiting_warps.count(idx.hw_warp_id) != 0;
    bool ready = call(this, gpu, idx, addr, parity);
    if (!was_waiting) snapshot("wait", idx.sw_warp_id, parity, before, *b);
    return ready;
}
