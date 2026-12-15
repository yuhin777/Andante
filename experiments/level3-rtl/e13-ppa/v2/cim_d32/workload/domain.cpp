// Reference-only CPU tests. Compile with -ffp-contract=off and without fast math.
#include "arithmetic.h"
#include "test/openbpu4_andante/score/arithmetic.h"
#include <iostream>
#include <set>
using namespace d32;
namespace {
// Contrast a gate that masks stale resident bits with the table-based model.
int local(unsigned q,unsigned k,unsigned prior,bool suppress) {
    unsigned held=(suppress && !(k&7)) ? prior : q;
    int m=std::abs(half[k]);
    int sig=(held&1 ? m:0) + (held&6 ? 2*m:0);
    const int shift=std::max(int((held&6)/2)-1,0);
    if (!(k&7)) return 0;
    return ((held^k)&8 ? -1:1)*(sig<<shift);
}

void codes() {
    unsigned zero=0;
    std::set<int> p;
    for (unsigned q=0;q<16;++q) for (unsigned k=0;k<16;++k) {
        int prod=half[q]*half[k];
        zero+=prod==0;
        for (unsigned old=0;old<16;++old)
            for (bool gate:{false,true}) require(local(q,k,old,gate)==prod,"stale held lane");
        require((prod!=0)==bool((q&7)&&(k&7)),"zero sign");
        p.insert(prod);
    }
    require(zero==60,"zero pair population");
    std::cout<<"PASS 256 products, "<<p.size()<<" distinct, 60 zero codes, 8192 hold cases\n";
    for (int n=2;n<=16;n*=2) {
        std::set<int> next;
        for (int a:p) for (int b:p) next.insert(a+b);
        p.swap(next);
        require(*p.begin()==-144*n && *p.rbegin()==144*n,"sum bounds");
        std::cout<<"terms "<<n<<" reachable "<<p.size()<<" max "<<*p.rbegin()<<'\n';
    }
}

Operand unpack(const Vector& v) {
    Operand x;
    std::copy_n(v.x,128,x.code);
    std::copy_n(v.scale,4,x.scale);
    x.weight=v.weight;
    return x;
}

void compare(const Vector& q,const Vector& k) {
    Terms ref(q,k);
    auto p=dot_terms(unpack(q),unpack(k));
    for (int s=0;s<4;++s) {
        require(p.e[s]==ref.exponent[s] && p.active[s]==ref.active[s],"active or exponent");
        for (int j:{2*s,2*s+1}) require(p.p[j]==ref.sum[j],"partial");
    }
    u32 lo=k64(p,0,0);
    require(lo==ref.half(0,0),"low K64");
    if (!special(lo)) require(k64(p,1,lo)==ref.half(1,lo),"high K64");
}

void arithmetic() {
    Vector q,k;
    unsigned i=0;
    while (witness(i,q,k)) { compare(q,k); ++i; }
    require(i==9,"arithmetic witness coverage");
    std::mt19937 rng(173);
    for (int trial=0;trial<32768;++trial) {
        q.randomize(rng,trial&1);
        k.randomize(rng,trial&1);
        if (trial&2) for (int j=0;j<128;++j) {
            if (rng()&1) q.x[j]=rng()&8;
            if (rng()&1) k.x[j]=rng()&8;
        }
        compare(q,k);
    }
    // First and second legal scale endpoints. The product may be zero
    // even though the selected metadata is invalid.
    for (bool live:{false,true}) {
        for (unsigned a=0;a<256;++a) for (unsigned b=0;b<256;++b) {
            require(invalid(live,a,b,0)==(live && std::max(a,b)==255),"scale fault");
            require(-254<=int(a)+int(b)-254 && int(a)+int(b)-254<=256,"signed scale sum");
        }
        for (u32 exp=0;exp<256;++exp) for (u32 sign:{0u,1u})
            for (u32 m:{0u,1u,1u<<22,0x7fffffu}) {
                u32 w=sign<<31 | exp<<23 | m;
                require(invalid(live,0,254,w)==(live && !std::isfinite(as_float(w))),"weight fault");
            }
    }
    require(rank_code(-0.f)==rank_code(0.f),"rank signed zero");
    const float w=1.f+0x1p-23f;
    require(raw(std::fma(1.5f,w,0.f))==0x3fc00002 &&
            raw(std::fma(1.5f,w,-0x1p-100f))==0x3fc00001,"fused rank discriminator");
    std::cout<<"PASS nine witnesses, 32768 signed-zero or random vectors, 131072 scale cases, "
             <<"4096 FP32 guards, fused rank boundary\n";
}

void schedule() {
    for (int h:{32,64}) {
        for (int a=0;a<=16;++a) for (int b=0;b<=16;++b) {
            unsigned reads=0, programmed=0, release=0;
            bool q_valid[4][128]{};
            for (int r=0;r<2;++r) if (r?b:a)
                for (int block=0;block<h/16;++block) for (int line=0;line<16;++line)
                    for (int word=0;word<4;++word) {
                        int addr=64*r+block*16+2*(line&7)+word/2;
                        int s=2*(line>>3)+(word&1);
                        require(!q_valid[s][addr],"duplicate write");
                        q_valid[s][addr]=true;
                        ++programmed;
                    }
            if (a||b) for (int key=0;key<16;++key) {
                bool seen[2][64]{};
                for (int i=0;i<2*h;++i) {
                    const int slot=((4+i)%128-4+128)%128;
                    const int r=slot&1, head=((slot>>4)<<3)|(slot&6)|!(slot&8);
                    require(head==issue_head(i) && head<h && !seen[r][head],"slot permutation");
                    seen[r][head]=true;
                    if (head&1) require(issue_head(i+8)==head-1,"odd-even latency");
                    if (key<(r?b:a)) for (int s=0;s<4;++s) {
                        require(q_valid[s][64*r+head],"read before reload");
                        ++reads;
                    }
                    release=key*(4+2*h)+4+i;
                }
            }
            require(reads==4u*(a+b)*h,"masking");
            require(programmed==4u*h*((a!=0)+(b!=0)),"query reload");
            require(!(a||b) || release+59==(h==64?2170:1146),"last slot or group tail");
        }
    }
    std::cout<<"PASS H32/H64 reload and address ownership, both 17x17 occupancy matrices\n";
}
}
int main() {
    codes();
    arithmetic();
    schedule();
}
