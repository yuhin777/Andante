// Host only. One process, one paired replay's Indexer input ranges.
#include "arithmetic.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace d32;
namespace {
int pop(u32 x) { return __builtin_popcount(x); }

struct Slice {
    u64 pairs[256]{};
    u64 transitions[2][65536]{};
    u64 k_disabled[6]{}, product_disabled[6]{}, q_zero[6]{};
    u64 active_cancel{}, zero_partials{}, negative_zero{}, q_flips{}, k_flips{}, term_flips{};
    u64 carry_hold{}, lane_bypasses{}, gated_q_flips{}, sign_flips{};
    u64 first_enabled{}, repeated_q_words{}, repeated_k_words{}, q_ones{}, k_ones{};
    u64 partial_flips{}, active_flips{};
    uint8_t old[32]{}, held[32]{};
    bool held_valid[32]{};
    int old_lo{},old_hi{};
    bool old_active{};

    void start() { std::fill_n(held_valid,32,false); }
    void sample(const Operand& q,const Operand& k,const Partials& p,int s,
                bool preceding,bool within) {
        u32 qm=0,km=0;
        bool same_q=true,same_k=true;
        for (int j=0;j<32;++j) {
            unsigned a=q.code[32*s+j],b=k.code[32*s+j],v=16*a+b;
            const unsigned u=old[j];
            old[j]=v;
            ++pairs[v];
            q_ones+=pop(a);
            k_ones+=pop(b);
            qm|=u32((a&7)!=0)<<j;
            km|=u32((b&7)!=0)<<j;
            negative_zero+=(b==8);
            // Model a K-controlled hold only at the Q latch. Force the
            // product to integer zero even when the retained Q is stale.
            if (b&7) {
                if (held_valid[j]) gated_q_flips+=pop(a^held[j]);
                else ++first_enabled;
                held[j]=a;
                held_valid[j]=true;
            } else {
                ++lane_bypasses;
                carry_hold+=held_valid[j];
            }
            if (!preceding) continue;
            ++transitions[within][u*256+v];
            const unsigned qa=u>>4,kb=u&15;
            same_q&=qa==a;
            same_k&=kb==b;
            q_flips+=pop(a^qa);
            k_flips+=pop(b^kb);
            sign_flips+=((a^qa^b^kb)>>3);
            term_flips+=pop(((half[qa]*half[kb])^(half[a]*half[b]))&511u);
        }
        repeated_q_words+=preceding && same_q;
        repeated_k_words+=preceding && same_k;
        u32 pm=qm&km;
        constexpr u32 start_mask[]={0xffffffff,0x55555555,0x11111111,
                                    0x01010101,0x00010001,0x00000001};
        for (int i=0;i<6;++i) {
            const u32 positions=start_mask[i];
            q_zero[i]+=pop(positions&~qm);
            k_disabled[i]+=pop(positions&~km);
            product_disabled[i]+=pop(positions&~pm);
            if (i==5) break;
            qm|=qm>>(1<<i);
            km|=km>>(1<<i);
            pm|=pm>>(1<<i);
        }
        int lo=p.p[2*s],hi=p.p[2*s+1];
        bool active=p.active[s];
        active_cancel+=active && lo+hi==0;
        zero_partials+=active && !lo && !hi;
        if (preceding) {
            partial_flips+=pop((lo^old_lo)&8191u)+pop((hi^old_hi)&8191u);
            active_flips+=active!=old_active;
        }
        old_lo=lo; old_hi=hi; old_active=active;
    }
};

struct Stats {
    Slice slice[4];
    u64 slots{}, live{}, keys{}, keys_live{}, first{}, addr_changes{}, adjacent_addr{};
    u64 pair_reads{}, consecutive_row_pairs{}, masked_slots{}, addr_flips{}, paired_addr_flips{};
    u64 served_ranks{}, held_k_changes{}, held_k_ones{}, k_sign_changes{}, nonzero_changes{};
    u64 masked_rows{};
    void dump() const {
        std::ofstream pairs("pairs.csv"), trans("transitions.csv"), groups("groups.csv");
        pairs<<"slice,q,k,q_half,k_half,count\n";
        trans<<"slice,scope,prev_q,prev_k,q,k,count\n";
        groups<<"slice,width,groups,all_q_zero,all_k_zero,all_product_zero\n";
        std::ofstream counts("events.csv");
        counts<<"slice,event,count\n";
        for (int s=0;s<4;++s) {
            const auto& t=slice[s];
            for (int a=0;a<16;++a) for (int b=0;b<16;++b)
                pairs<<s<<','<<a<<','<<b<<','<<half[a]<<','<<half[b]<<','<<t.pairs[a*16+b]<<'\n';
            for (int w=0;w<2;++w) for (unsigned index=0;index<65536;++index)
                if (u64 n=t.transitions[w][index]) trans<<s<<','<<(w?"within":"next")
                    <<','<<(index>>12)<<','<<((index>>8)&15)<<','<<((index>>4)&15)<<','<<(index&15)<<','<<n<<'\n';
            for (int i=0;i<6;++i)
                groups<<s<<','<<(1<<i)<<','<<live*(32>>i)<<','<<t.q_zero[i]<<','<<t.k_disabled[i]
                      <<','<<t.product_disabled[i]<<'\n';
#define EVENT(k) counts<<s<<','<<#k<<','<<t.k<<'\n'
            EVENT(active_cancel); EVENT(zero_partials); EVENT(negative_zero);
            EVENT(q_flips); EVENT(k_flips); EVENT(term_flips); EVENT(carry_hold);
            EVENT(lane_bypasses); EVENT(gated_q_flips); EVENT(first_enabled); EVENT(sign_flips);
            EVENT(repeated_q_words); EVENT(repeated_k_words); EVENT(q_ones); EVENT(k_ones);
            EVENT(partial_flips); EVENT(active_flips);
#undef EVENT
        }
#define TOTAL(k) counts<<-1<<','<<#k<<','<<k<<'\n'
        TOTAL(slots); TOTAL(live); TOTAL(keys); TOTAL(keys_live); TOTAL(first);
        TOTAL(addr_changes); TOTAL(adjacent_addr); TOTAL(pair_reads); TOTAL(consecutive_row_pairs);
        TOTAL(masked_slots); TOTAL(addr_flips); TOTAL(paired_addr_flips); TOTAL(served_ranks);
        TOTAL(held_k_changes); TOTAL(held_k_ones); TOTAL(k_sign_changes); TOTAL(nonzero_changes);
        TOTAL(masked_rows);
#undef TOTAL
        require(counts.good() && groups.good() && trans.good() && pairs.good(),"stats write");
    }
};

Operand load(std::ifstream& in) {
    uint8_t buf[72];
    in.read(reinterpret_cast<char*>(buf),72);
    require(in.good(),"truncated operand");
    Operand x;
    for (int i=0;i<128;++i) x.code[i]=(buf[i/2]>>(4*(i&1)))&15;
    std::copy_n(buf+64,4,x.scale);
    std::memcpy(&x.weight,buf+68,4);
    return x;
}
struct Stream {
    std::ofstream out;
    explicit Stream(const std::string& name): out(name,std::ios::binary) {}
    void put(u32 x) { out.write(reinterpret_cast<const char*>(&x),4); }
    void end() { out.close(); require(out.good(),"trace write"); }
};

void process(int heads,int n,const std::string& input) {
    auto stats=std::make_unique<Stats>();
    auto& m=*stats;
    std::ifstream in(input,std::ios::binary);
    Stream dots[2]={Stream("dots0.bin"),Stream("dots1.bin")};
    Stream ranks[2]={Stream("ranks0.bin"),Stream("ranks1.bin")};
    Stream scores("scores.bin");
    for (int req=0;req<2;++req) {
        int bounds[4];
        in.read(reinterpret_cast<char*>(bounds),sizeof(bounds));
        std::vector<Operand> q(256),k(n);
        for (auto& op:q) op=load(in);
        for (auto& op:k) op=load(in);
        for (int c=0;c<2;++c) {
            for (auto& s:m.slice) s.start();
            std::vector<u32> all[2];
            bool prev=false;
            unsigned prev_addr=0,prev_pair=0;
            for (int key=0;key<n;++key) {
                ++m.keys;
                if (key) {
                    for (int j=0;j<128;++j) {
                        auto a=k[key-1].code[j],b=k[key].code[j];
                        m.held_k_changes+=pop(a^b);
                        m.k_sign_changes+=(a^b)>>3;
                        m.nonzero_changes+=bool(a&7)!=bool(b&7);
                    }
                }
                for (auto v:k[key].code) m.held_k_ones+=pop(v);
                float odd[2][4]{},lane[2][4]{};
                bool within=false;
                for (int slot=0;slot<2*heads;++slot) {
                    int h=issue_head(slot),row=slot&1,r=2*c+row;
                    const auto& a=q[64*r+h];
                    const auto& b=k[key];
                    const bool live=key<bounds[r];
                    for (int s=0;s<4;++s)
                        require(!invalid(live,a.scale[s],b.scale[s],raw(a.weight)),"invalid metadata");
                    // Evaluate inactive slots only to reproduce the separate
                    // all-key Native oracle. No activity or folded output.
                    auto p=dot_terms(a,b);
                    auto lo=k64(p,0,0),hi=k64(p,1,lo);
                    require(!special(hi),"invalid high dot");
                    float relu=hi>>31 ? 0.f : as_float(hi);
                    const int l=(h>>1)&3;
                    if (h&1) odd[row][l]=relu*a.weight;
                    else lane[row][l]+=std::fma(relu,a.weight,odd[row][l]);
                    ++m.slots;
                    if (!live) { ++m.masked_slots; continue; }
                    ++m.live;
                    m.first+=!prev;
                    unsigned addr=64*row+h, packed=2*h+row;
                    if (!row || key>=bounds[2*c]) ++m.pair_reads;
                    if (prev) {
                        m.addr_changes+=prev_addr!=addr;
                        m.addr_flips+=pop(prev_addr^addr);
                        m.paired_addr_flips+=pop(prev_pair^packed);
                        m.adjacent_addr+=(prev_addr+1==addr);
                        m.consecutive_row_pairs+=prev_addr+64==addr;
                    }
                    for (int s=0;s<4;++s) m.slice[s].sample(a,b,p,s,prev,within);
                    prev_addr=addr; prev_pair=packed;
                    prev=true;
                    within=true;
                    dots[c].put(lo); dots[c].put(hi);
                }
                m.keys_live+=within;
                for (int row=0;row<2;++row) {
                    auto* v=lane[row];
                    float x=(v[0]+v[1])+(v[2]+v[3]);
                    require(std::isfinite(x),"invalid score");
                    all[row].push_back(raw(x));
                    if (key<bounds[2*c+row]) {
                        ranks[c].put(rank_code(x));
                        ++m.served_ranks;
                    } else ++m.masked_rows;
                }
            }
            for (auto& row:all) for (u32 x:row) scores.put(x);
        }
    }
    require(in.peek()==EOF,"trailing stimulus");
    scores.end();
    for (auto& trace:dots) trace.end();
    for (auto& trace:ranks) trace.end();
    m.dump();
}
} // namespace
int main(int argc,char** argv) {
    try {
        require(argc==4,"profile HEADS KEYS PACKED");
        const int h=std::stoi(argv[1]),n=std::stoi(argv[2]);
        require((h==64 || h==32) && n>0 && n%16==0,"shape");
        process(h,n,argv[3]);
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
