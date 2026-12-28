#pragma once
// The six non-CSA kernels leave the final softmax state in private SMEM.
// Sample the existing write taps, without issuing any memory transaction.
struct Normalizer {
    const uint32_t *addr, *data, *mask;
    uint32_t state[16]{};
    unsigned seen=0;
    template<class Window>
    void bind(const Window& window, unsigned c) {
        const auto prefix="dut.kernel.cluster.gen_core["+std::to_string(c)+
            "].core.u_async_subsystem_top.u_smem_fabric.write_";
        addr=window.words(prefix+"addr",288);
        data=window.words(prefix+"data",1024);
        mask=window.words(prefix+"byte_mask",128);
    }
    void sample(unsigned enabled) {
#ifdef QUERY_WIDTH
        constexpr unsigned target=0xca00/128;
#else
        constexpr unsigned target=0xf800/128;
#endif
        for (enabled&=65535; enabled; enabled&=enabled-1) {
            unsigned b=__builtin_ctz(enabled), off=9*b%32;
            auto p=addr+9*b/32;
            uint32_t row=p[0]>>off;
            if (off>23) row|=p[1]<<(32-off);
            if ((row&511)!=target) continue;
            if (((mask[b/8]>>(4*(b%8)))&15)==15) {
                state[b]=data[b];
                seen|=1u<<b;
            }
        }
    }
    void record(unsigned c, uint64_t tick) {
        if (seen!=65535) throw std::runtime_error("Incomplete softmax state");
        std::cout<<"NORM "<<c<<' '<<tick;
        for(auto word:state) std::cout<<' '<<word;
        std::cout<<'\n';
        seen=0;
    }
};
