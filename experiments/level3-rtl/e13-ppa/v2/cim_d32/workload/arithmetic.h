#pragma once
// Integer decomposition of two ordered K64 intervals. Keep this independent
// from the double-based arithmetic witness and from the RTL shifter network.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace d32 {
using u32 = uint32_t;
using u64 = uint64_t;
constexpr int half[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
inline u32 raw(float x) {
    u32 u;
    std::memcpy(&u,&x,4);
    return u;
}
inline float as_float(u32 u) {
    float x;
    std::memcpy(&x,&u,4);
    return x;
}
inline bool special(u32 x) { return (x & 0x7f800000u)==0x7f800000u; }
inline bool invalid(bool live, unsigned qs, unsigned ks, u32 weight) {
    return live && (qs==255 || ks==255 || special(weight));
}
inline u32 rank_code(float x) {
    const u32 r = raw(x);
    return x<0 ? ~r : r|0x80000000u;
}
struct Operand {
    uint8_t code[128]{};
    uint8_t scale[4]{};
    float weight{};
};
struct Partials {
    int p[8]{};
    int e[4]{};
    bool active[4]{};
};
struct Segment {
    int lo, hi;
    u32 mask;
};
inline Segment segment(const Operand& q,const Operand& k,unsigned offset) {
    int sum[2]{};
    u32 mask=0;
    for (unsigned j=0;j<32;++j) {
        int p=half[q.code[offset+j]]*half[k.code[offset+j]];
        mask |= u32(p!=0)<<j;
        sum[j/16]+=p;
    }
    return {sum[0],sum[1],mask};
}
inline Partials dot_terms(const Operand& q,const Operand& k) {
    Partials p{};
    for (int s=0;s<4;++s) {
        auto t=segment(q,k,32*s);
        p.p[2*s]=t.lo;
        p.p[2*s+1]=t.hi;
        p.active[s]=t.mask!=0;
        p.e[s]=q.scale[s]+k.scale[s]-254;
    }
    return p;
}

inline int64_t align(int x,int shift) {
    if (x==0 || shift<=-31) return 0;
    const auto u=u64(std::abs(x));
    int64_t m=shift<0 ? u>>(-shift) : u<<shift;
    return x<0 ? -m : m;
}
inline u32 truncate(int64_t x,int e) {
    if (x==0) return 0;
    const u32 sign=x<0 ? 0x80000000u : 0;
    const u64 m=std::abs(x);
    const int bit=63-__builtin_clzll(m), exponent=e+bit-35;
    if (exponent>127) return sign|0x7f800000u;
    if (exponent < -149) return sign;
    const int r=bit-23+std::max(0,-126-exponent);
    const u32 mag=r<0 ? m<<(-r) : m>>r;
    return sign | u32(std::max(0,exponent+127))<<23 | (mag&0x7fffffu);
}
inline u32 k64(const Partials& p,int z,u32 c) {
    const int field=(c>>23)&255;
    require(field!=255,"faulting low result consumed by high");
    const int ce=std::max(field,1)-127;
    int cm=int(c&0x7fffff) + ((field!=0)<<23);
    int e=ce;
    for (int s=2*z;s<2*z+2;++s) if (p.active[s]) e=std::max(e,p.e[s]);
    int64_t sum=align(c>>31 ? -cm : cm,ce-e+12);
    for (int i=4*z;i<4*z+4;++i) sum+=align(p.p[i],p.e[i/2]-e+33);
    return truncate(sum,e);
}
inline int issue_head(int slot) { return (slot>>4)*8 + (slot&6) + !(slot&8); }
} // namespace d32
