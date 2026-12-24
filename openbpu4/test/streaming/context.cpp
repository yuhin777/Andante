// Long-context regression at the two-row engine's L2 interface. Hold only
// pending transactions and the two heaps. No per-clock event array.
#include "Vtb_stream.h"
#include "sift.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <deque>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using Line = std::array<uint32_t,16>;
constexpr unsigned Link = 8;
static unsigned tick;
static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Tile {
    Line desc{};
    std::vector<Line> data;
    std::vector<unsigned> ranks[2], ids;
    unsigned h, k, n;
    uint64_t address(unsigned i) const { return desc[i] | (uint64_t(desc[i+1]) << 32); }

    // The last two rows of a shared Q1024 image have bounds n-1
    // and n for all seven profiles. n is a multiple of 16.
    explicit Tile(const std::string& name) {
        const bool ties = name == "ties";
        std::ifstream f;
        auto read = [&](void* dst, size_t bytes) {
            check(bool(f.read(static_cast<char*>(dst), bytes)), "short capture");
        };
        if (ties) {
            constexpr unsigned count = 1u<<20;
            desc = {0x1000,1,0x20000000,1,0x8000,1,count/16,9,count-1,count};
        } else {
            f.open(name, std::ios::binary);
            read(desc.data(), sizeof desc);
        }
        h = (desc[7] & 2) ? 64 : 32;
        k = (desc[7] & 1) ? 2048 : 512;
        n = desc[9];
        check(desc[7] >> 2 == 2 && n > k+1 && n <= (k == 512 ? 262144u : 1048576u)
              && n%16 == 0 && desc[8] == n-1 && desc[6] == n/16, "invalid final pair");
        data.resize(2*h*72/64 + 17*desc[6]);
        if (!ties) read(data.data(), data.size()*sizeof(Line));
        // All-zero finite MXFP4 inputs yield +0 even with scale code 0.
        for (unsigned r=0; r<2; ++r) {
            ranks[r].resize(desc[8+r], 0x80000000u);
            if (!ties) read(ranks[r].data(), ranks[r].size()*4);
        }
        ids.resize(2*k);
        if (ties) {
            for (unsigned i=0; i<2*k; ++i) ids[i] = desc[8+i/k]-k+i%k;
        } else {
            read(ids.data(), ids.size()*4);
            check(f.peek() == EOF && !f.bad(), "trailing input");
        }
    }
};

struct Reply { unsigned tag, line, due; };

void run(Tile& a, bool fault) {
    const unsigned h=a.h, k=a.k, n=a.n, groups=n/16, qlines=2*h*72/64;
    const unsigned period=32*h;
    // One outstanding Q line. Each metadata unpack holds an early
    // successor for seven clocks. K needs four rounds of four and one.
    const unsigned first_k=qlines*(Link+1) + (2*(h/8)-1)*(16-Link-1) + 16+1;
    const unsigned first=std::max(k/2+1,first_k+5*(Link+1));
    const unsigned finish=first+groups*period+55;
    // A reserved scale at the largest ID is masked in row 0, live
    // on the second issue of the last phase of row 1.
    if (fault) a.data.back()[15] |= 0xff;
    const unsigned bad=finish-55-2*h+4;
    Vtb_stream d;
    auto rise=[&] { d.clk=1; d.eval(); d.clk=0; };
    d.clk=d.rst_n=d.start_i=d.clear_i=d.rsp_valid_i=d.wr_retire_i=0;
    d.rd_ready_i=d.wr_ready_i=1;
    std::copy(a.desc.begin(),a.desc.end(),&d.desc_i[0]);
    d.eval();
    rise();
    d.rst_n=1;
    std::deque<Reply> pending;
    std::vector<Record> heap[2]={std::vector<Record>(k),std::vector<Record>(k)};
    unsigned reads=0, sent=0, seen=0, free=0, order=0, word=0, end=0, retire=0;
    unsigned pops=0, accepted=0, expected_wins=0, words=0;
    for (tick=0; tick<=finish+24*k+1000; ++tick) {
        d.start_i=tick==0;
        d.rsp_valid_i=!pending.empty() && pending.front().due<=tick;
        if (d.rsp_valid_i) {
            const auto& r=pending.front();
            d.rsp_tag=r.tag;
            std::copy_n(a.data[r.line].begin(),16,&d.rsp_data[0]);
        }
        d.wr_retire_i=retire && retire==tick;
        d.eval();
        check(d.fault_o == (fault && tick==bad), "fault edge");
        if (d.fault_o) {
            check(d.fault_row_o && d.fault_id_o==n-1 && d.fault_head_o==1, "fault detail");
            d.clear_i=1;
            rise();
            d.clear_i=0;
            d.eval();
            check(!d.busy_o && !d.owned && !d.fault_o && !d.wr_valid_o, "fault cancellation");
            std::cout<<"PASS last-ID fault id="<<n-1<<" edge="<<tick<<'\n';
            return;
        }
        if (end && tick==end) break;
        check(d.busy_o==(tick!=0) && d.owned==(first<tick && tick<=finish), "ownership");
        if (d.rd_valid_o) {
            const bool q=reads<qlines;
            const uint64_t addr=q ? a.address(0)+64*reads : a.address(2)+64*(reads-qlines);
            check(reads<a.data.size() && d.rd_addr==addr, "read address");
            if (reads==qlines) check(tick==first_k, "K start");
            check(d.rd_tag<4 && (!q || !d.rd_tag), "read tag");
            for (auto& p:pending) check(p.tag!=d.rd_tag, "tag still pending");
            pending.push_back({d.rd_tag,reads++,tick+Link});
        }
        if (d.rsp_valid_i && d.rsp_ready_o) pending.pop_front();
        auto event=[&](unsigned t) { return tick>=t && tick<t+period*groups && (tick-t)%period==0; };
        check(d.group_start==event(first) && d.release_key==event(first+28*h+7) &&
              d.group_done==event(first+period+55), "group cadence");
        check(d.issue==(tick>=first+2 && tick<first+2+period*groups), "scorer gap");
        unsigned pos=tick-first-2*h-54, phase=pos/(2*h), odd=pos%(2*h);
        unsigned row=phase%2, id=(phase/2)*2+odd;
        bool live=phase<16*groups && odd<2 && id<a.desc[8+row];
        check(d.rank_valid==live, "rank timing");
        if (live) {
            unsigned rank=a.ranks[row][id];
            check(d.rank_row==row && d.rank_id==id && d.rank_value==rank, "rank value or owner");
            Record item{rank,id};
            bool win=item>heap[row][0];
            free=std::max(free,tick+2)+(win ? sift(heap[row],item) : 1);
            expected_wins+=win;
            ++seen;
        }
        pops+=d.pop;
        accepted+=d.accepted;
        if (tick==finish) {
            order=std::max(finish+2,free+1);
            unsigned passes=n<=1024 ? 2 : n<=32768 ? 3 : 4;
            word=order+(2*passes+1)*k+32*passes+3;
            end=2*(word+k)-order+Link+2;
        }
        if (order) {
            unsigned gap=word+k+1-order;
            check(d.order_start==(tick==order || tick==order+gap), "order command");
            check(d.word_valid==(tick-word<k || tick-word-gap<k), "publication cadence");
        }
        if (d.word_valid) {
            check(d.word_ready && words<2*k && d.word_data==a.ids[words] &&
                  d.word_last==(words+1==2*k), "ordered word");
            ++words;
        }
        if (d.wr_valid_o) {
            check(sent<2*k && d.wr_addr_o==a.address(4)+4*sent && tick>retire, "store");
            for (unsigned i=0; i<16; ++i) check(d.wr_data_o[i]==a.ids[sent++], "output ID");
            retire=tick+Link;
        }
        rise();
    }
    check(!fault && tick==end && tick==retire+1 && !d.busy_o && !d.wr_valid_o &&
          !d.pending_writes && !d.rd_valid_o && pending.empty() && reads==a.data.size() &&
          seen==2*n-1 && pops==seen && accepted==expected_wins && sent==2*k && words==2*k,
          "counts or final drain");
    std::cout<<"PASS H="<<h<<" K="<<k<<" n="<<n<<" groups="<<groups<<" first="<<first
             <<" scan="<<finish+1-first<<" tail="<<tick-finish-1<<" cycles="<<tick
             <<" reads="<<reads<<" ranks="<<seen<<" wins="<<accepted<<" ids="<<sent<<'\n';
}

int main(int argc, char** argv) try {
    Verilated::commandArgs(argc,argv);
    check(argc==2 || (argc==3 && std::string(argv[2])=="fault"), "expected ties|case.tile [fault]");
    Tile tile(argv[1]);
    run(tile,argc==3);
} catch (const std::exception& e) {
    std::cerr<<"FAIL edge "<<tick<<" "<<e.what()<<'\n';
    return 1;
}
