// Reduce settled node records at receiver pins. Regenerate the exact graph
// and require the caller to compare its digest with the source replay.
#include "design.hpp"

namespace {
enum SourceClass : uint8_t { Digital, RAM, PI, Tie, CLK, Unset };
constexpr const char* classes[]={"digital","RAM","PI","tie","CLK"};
struct Record { uint32_t tc,high; };
struct Tally { uint64_t pins=0,tc=0,high=0; };
using Group=std::array<Tally,Unset>;

class PinAudit {
    const Design& d;
    uint64_t steps;
    std::vector<SourceClass> owner;
    std::vector<Record> activity;
    uint64_t n_stdcells=0,n_outputs=0,n_memory=0;

    void define(Id id,SourceClass kind) {
        check(id<owner.size() && owner[id]==Unset,"multiple or invalid driver");
        owner[id]=kind;
    }
    void add(Group& g,Id id) const {
        check(id<owner.size() && owner[id]!=Unset && owner[id]!=CLK,"unexpected data source");
        auto& sum=g[owner[id]];
        ++sum.pins;
        sum.tc+=activity[id].tc;
        sum.high+=activity[id].high;
    }
    void clock(Group& g) const {
        ++g[CLK].pins;
        g[CLK].tc+=2*steps;
    }
    void emit(Str kind, Str receiver, Str pin, const Group& g) const {
        for (unsigned src=0;src<Unset;++src) {
            auto& s=g[src];
            if (!s.pins) continue;
            std::cout<<kind<<'\t'<<receiver<<'\t'<<pin<<'\t'<<classes[src]<<'\t'
                     <<s.pins<<'\t'<<s.tc<<'\t';
            if (src==CLK) std::cout<<"-1";
            else std::cout<<s.high;
            std::cout<<'\n';
        }
    }
    void read(const char* file) {
        std::ifstream f(file);
        check(bool(f),"cannot open node activity");
        string line;
        for (auto& a:activity) {
            check(bool(std::getline(f,line)),"short node activity");
            auto split=line.find(' ');
            check(split!=string::npos,"malformed activity");
            Str view(line);
            auto tc=decimal(view.substr(0,split));
            auto hi=decimal(view.substr(split+1));
            check(tc<=steps && hi<=steps && tc<=2*std::min(hi,steps-hi)+1,
                  "impossible sampled counter");
            a={uint32_t(tc),uint32_t(hi)};
        }
        check(!std::getline(f,line) && f.eof(),"unexpected extra activity or read error");
        check(activity[0].tc==0 && activity[0].high==0 &&
              activity[1].tc==0 && activity[1].high==steps,"constant state mismatch");
        check(!activity[Clock].tc && !activity[Clock].high,"reserved clock ID is not a data node");
    }
    void standard() {
        std::vector<std::array<Group,6>> by_type(d.cells.size());
        size_t ffkind=d.cells.size();
        for (size_t k=0;k<d.cells.size();++k) {
            const Cell& c=d.cells[k];
            if (!c.count || c.d<0) continue;
            check(ffkind==d.cells.size() && c.count==d.ff.size(),"ambiguous DFF type");
            ffkind=k;
        }
        check(d.ff.empty() || ffkind<d.cells.size(),"DFF type missing");
        for (const Gate& g:d.gates)
            for (unsigned i=0;i<d.cells[g.kind].arity;++i)
                add(by_type[g.kind][i],g.a[i]);
        for (const Flop& f:d.ff) {
            const auto data=d.cells[ffkind].d;
            add(by_type[ffkind][data],f.d);
            clock(by_type[ffkind][1-data]);
        }
        for (size_t k=0;k<d.cells.size();++k) {
            const Cell& c=d.cells[k];
            for (unsigned i=0;i<c.arity;++i) {
                auto& group=by_type[k][i];
                uint64_t pins=0;
                for (const auto& t:group) pins+=t.pins;
                check(pins==c.count,"standard-cell pin census mismatch");
                n_stdcells+=pins;
                emit("STD",c.name,c.order[i],group);
            }
        }
    }
    void memories() {
        std::vector<std::map<string,Group>> by_kind(d.kinds.size());
        uint64_t expected=0;
        for (const Ram& macro:d.rams) {
            auto& kind=d.kinds[macro.kind];
            bool dual=kind.role=="masks" || kind.role=="smem" || kind.role=="tmem";
            auto& slots=by_kind[macro.kind];
            const auto& bits=macro.bits;
            const Id wm=(kind.width+7)/8;
            check(bits.size()==3+2*kind.aw+wm+2*kind.width,"bad SRAM pin geometry");
            expected+=3+(dual?2:1)*kind.aw+wm+kind.width;
            // The compiler validated bits[0] as CLK and left it in raw wire space.
            clock(slots["clk"]);
            size_t p=1;
            auto bus=[&](const string& name,Id width) {
                auto& bucket=slots[name];
                for (Id j=0;j<width;++j) add(bucket,bits[p++]);
            };
            bus("re",1); bus("we",1);
            if (dual) { bus("ra",kind.aw); bus("wa",kind.aw); }
            else {
                bus("addr",kind.aw);
                for (Id j=0;j<kind.aw;++j)
                    check(bits[p+j]==bits[p+j-kind.aw],"different addresses on 1RW SRAM");
                p+=kind.aw;
            }
            bus("mask",wm); bus("wd",kind.width);
            check(p+kind.width==bits.size(),"unexpected trailing SRAM inputs");
        }
        for (size_t k=0;k<by_kind.size();++k) {
            for (const auto& item:by_kind[k]) {
                for (const auto& t:item.second) n_memory+=t.pins;
                emit("RAM",d.kinds[k].role,item.first,item.second);
            }
        }
        check(n_memory==expected,"SRAM pin census mismatch");
    }
    void outputs() {
        size_t cursor=0;
        for (auto it=d.ports.rbegin();it!=d.ports.rend();++it) {
            if (it->input) continue;
            for (Id bit=0;bit<it->width;++bit) {
                Group one{};
                add(one,d.po.at(cursor++));
                emit("OUT",it->name,std::to_string(bit),one);
                ++n_outputs;
            }
        }
        check(cursor==d.po.size(),"top-level output census mismatch");
    }
public:
    PinAudit(const Design& design,uint64_t intervals,const char* file)
      : d(design), steps(intervals),owner(d.nets,Unset),activity(d.nets) {
        check(steps>0 && steps<=UINT32_MAX,"invalid step count");
        define(0,Tie); define(1,Tie); define(Clock,CLK);
        for (Id n:d.pi) define(n,PI);
        for (const auto& f:d.ff) define(f.q,Digital);
        for (const auto& g:d.gates) define(g.y,Digital);
        for (const auto& m:d.rams) {
            Id width=d.kinds[m.kind].width;
            for (size_t i=m.bits.size()-width;i<m.bits.size();++i) define(m.bits[i],RAM);
        }
        check(std::find(owner.begin(),owner.end(),Unset)==owner.end(),"unclassified node");
        read(file);
    }
    void run() {
        std::cout<<"kind\treceiver\tpin\tsource\tpins\ttc\thigh\n";
        standard();
        memories();
        outputs();
        check(bool(std::cout.flush()),"TSV write failed");
        std::cerr<<"PASS steps "<<steps<<" std_pins "<<n_stdcells
                 <<" ram_pins "<<n_memory<<" output_bits "<<n_outputs<<'\n';
    }
};
} // namespace

int main(int argc,char** argv) try {
    check(argc==9,"usage: sinks netlist.v cells.txt pins.txt banks.txt TOP GRAPH_PATH TC_PATH STEPS");
    uint64_t steps=decimal(argv[8]);
    std::ios_base::sync_with_stdio(false);
    Source src(argv[1]);
    Design d;
    auto *original=std::cout.rdbuf(std::cerr.rdbuf());
    d.read_tables(argv[2],argv[3],argv[4]);
    d.index(src.view);
    d.expand(argv[5],{},true);
    d.finalize();
    d.write(argv[6]);
    std::cout.flush();
    std::cout.rdbuf(original);
    PinAudit audit(d,steps,argv[7]);
    audit.run();
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"sinks: "<<e.what()<<'\n';
    return 1;
}
