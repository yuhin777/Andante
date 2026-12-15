// Recover pre-repair compact activities only after proving a contraction
// of the repaired graph to the original sequential pin graph.
#include "design.hpp"
#include <cerrno>
#include <numeric>

namespace {
enum class Patch { None, Buffer, First, Last };
struct Inst { Str kind,name; };
struct Site {
    Patch op=Patch::None;
    Inst inst;
    string scope;
    Id index=0;
    Id post=Open, input=Open, pre=Open, sinks=0;
};
const char* label(Patch op) {
    switch(op) {
        case Patch::Buffer:return "root_buffer";
        case Patch::First:return "ddr_inv";
        case Patch::Last:return "ddr_out";
        default:fail("unexpected patch type");
    }
}
Patch marker(Str s,Id& ord) {
    constexpr std::pair<Str,Patch> tags[]={
        {"__ob4_root_iso_",Patch::Buffer},
        {"__ob4_ddr_inv_",Patch::First},
        {"__ob4_ddr_out_",Patch::Last}
    };
    for (auto tag:tags) {
        if (s.substr(0,tag.first.size())!=tag.first) continue;
        auto n=s.substr(tag.first.size());
        check(!n.empty(),"missing patch ordinal");
        uint64_t value=decimal(n);
        check(value<Direct,"oversized patch ordinal");
        ord=Id(value);
        return tag.second;
    }
    return Patch::None;
}

// Walk both module bodies in lockstep. The frozen graph compiler validates
// every expression and binds aliases. Here we recover instance identity and
// expansion order independently of compact numbering and LUT evaluation order.
struct Cursor {
    Lexer l;
    explicit Cursor(const Module& m):l(m.src,m.line) { l.need("module"); finish(); }
    void finish() {
        while (!l.take(";")) {
            check(!l.tok.empty() && l.tok!="endmodule","unterminated statement");
            l.advance();
        }
    }
    bool next(Inst& inst) {
        while (l.tok!="endmodule") {
            if (l.tok=="wire" || l.tok=="input" || l.tok=="output" || l.tok=="assign") {
                finish();
                continue;
            }
            inst.kind=l.name();
            inst.name=l.name();
            l.need("(");
            finish();
            return true;
        }
        return false;
    }
};

struct Step {
    const Design& d;
    Id node;
    size_t g=0,f=0,r=0;
    explicit Step(const Design& design):d(design),node(Id(3+d.pi.size())) {}
    void end() const {
        check(node==d.nets && g==d.gates.size() && f==d.ff.size() && r==d.rams.size(),
              "incomplete compact driver walk");
    }
    void leaf(Str kind) {
        auto it=d.cells_by_name.find(kind);
        if (it!=d.cells_by_name.end()) {
            if (d.cells[it->second].d>=0) {
                check(f<d.ff.size() && d.ff[f].q==node,"unexpected FF identity");
                ++f;
            } else {
                check(g<d.gates.size() && d.gates[g].y==node &&
                      d.gates[g].kind==it->second,"unexpected LUT identity");
                ++g;
            }
            ++node;
            return;
        }
        auto ram=d.rams_by_name.find(kind);
        check(ram!=d.rams_by_name.end() && r<d.rams.size() &&
              ram->second==d.rams[r].kind,"unexpected RAM identity");
        auto width=d.kinds[ram->second].width;
        const Bus& bits=d.rams[r++].bits;
        for (size_t i=bits.size()-width;i<bits.size();++i) {
            check(bits[i]==node,"unexpected RAM output ID");
            ++node;
        }
    }
};
struct Counter { Id tc,high; };

class Proof {
    Design& pre;
    Design& post;
    Step original,repaired;
    Bus retained;
    std::vector<Site> sites;
    std::unordered_map<Id,size_t> final_outputs;
    std::unordered_map<Id,size_t> inv_outputs;
    std::array<Id,64> ddr_ids{};
    std::array<unsigned,64> targeted{},ddr_receivers{};
    uint64_t endpoints=0,buffer_count=0,ddr_count=0;
    uint64_t macro_inputs=0,comb_inputs=0,source_moves=0;

    void insertion(Inst actual,Patch op,Id ordinal,const string& scope) {
        auto i=post.cells_by_name.find(actual.kind);
        check(i!=post.cells_by_name.end(),"marker is not on a standard cell");
        const auto& cell=post.cells[i->second];
        Str required=(op==Patch::Buffer ? "BUFx6f_ASAP7_75t_R" :
                      op==Patch::First ? "INVxp67_ASAP7_75t_R" : "INVx1_ASAP7_75t_R");
        check(actual.kind==required && cell.arity==1 && cell.order[0]=="A" &&
              cell.output=="Y" && cell.d<0 && cell.lut==(op==Patch::Buffer?2u:1u),
              "incorrect inserted type, pin order or truth table");
        if (op!=Patch::Buffer) check(ordinal<64,"DDR bit outside bus");
        auto n=repaired.g;
        repaired.leaf(actual.kind);
        const Gate& g=post.gates[n];
        sites.push_back(Site{op,actual,scope,ordinal,g.y,g.a[0]});
    }
    void walk(Str module,const string& scope) {
        Cursor a(pre.modules.at(module)), b(post.modules.at(module));
        Inst base,trial;
        while (b.next(trial)) {
            Id index=0;
            Patch op=marker(trial.name,index);
            if (op!=Patch::None) {
                insertion(trial,op,index,scope);
                continue;
            }
            if (!a.next(base) || base.kind!=trial.kind || base.name!=trial.name)
                fail("unexpected cell replacement, removal or order at "+scope+" "+string(trial.name));
            if (pre.modules.count(base.kind)) {
                check(post.modules.count(base.kind),"module was replaced");
                walk(base.kind,scope+"/"+std::to_string(base.name.size())+":"+string(base.name));
                continue;
            }
            Id old_first=original.node, new_first=repaired.node;
            original.leaf(base.kind);
            repaired.leaf(trial.kind);
            check(original.node-old_first==repaired.node-new_first,"driver width changed");
            while (old_first<original.node) retained[old_first++]=new_first++;
        }
        if (a.next(base)) fail("lost original instance in "+scope);
    }
    void census() {
        original.end();
        repaired.end();
        check(post.nets==pre.nets+sites.size() &&
              post.gates.size()==pre.gates.size()+sites.size(),"inserted node count mismatch");
        check(std::is_sorted(retained.begin(),retained.end()),"reordered direct map");
        std::vector<uint64_t> delta(pre.cells.size());
        for (auto& s:sites) ++delta[post.cells_by_name.at(s.inst.kind)];
        for (size_t i=0;i<pre.cells.size();++i)
            check(pre.cells[i].count+delta[i]==post.cells[i].count,"cell census mismatch");
        for (size_t i=0;i<pre.kinds.size();++i)
            check(pre.kinds[i].count==post.kinds[i].count,"bank census mismatch");
        size_t extra=0;
        for (Id n=0;n<post.nets;++n) {
            if (extra<sites.size() && n==sites[extra].post) ++extra;
            else check(n>=extra && n-extra<retained.size() && retained[n-extra]==n,
                       "nonbijective retained map");
        }
        check(extra==sites.size(),"lost patch witness");
    }
    void bind() {
        ddr_ids.fill(Open);
        size_t pos=0;
        for (auto i=pre.ports.rbegin();i!=pre.ports.rend();++i) {
            if (!i->input) continue;
            if (i->name=="ddr_bytes_i") {
                check(i->width==64,"DDR input must be 64 bits");
                for (size_t b=0;b<64;++b) ddr_ids[b]=pre.pi.at(pos+b);
            }
            pos+=i->width;
        }
        // Resolve root inputs while the retained map is still monotone.
        // A root genuinely redirects one original cell's complete fanout.
        for (size_t i=0;i<sites.size();++i) {
            Site& s=sites[i];
            if (s.op==Patch::Buffer) {
                auto old=std::lower_bound(retained.begin(),retained.end(),s.input);
                check(old!=retained.end() && *old==s.input,"buffer source is not a retained node");
                s.pre=Id(old-retained.begin());
                auto gate=std::lower_bound(pre.gates.begin(),pre.gates.end(),s.pre,
                    [](const Gate& g,Id y){return g.y<y;});
                check(gate!=pre.gates.end() && gate->y==s.pre,"buffer must isolate a combinational root");
                ++buffer_count;
            } else {
                s.pre=ddr_ids[s.index];
                check(s.pre!=Open,"DDR repair without ddr_bytes_i");
                if (s.op==Patch::First) {
                    check(s.input==retained[s.pre],"wrong DDR source bit");
                    check(inv_outputs.emplace(s.post,i).second,"duplicate intermediate inverter");
                    ++ddr_count;
                }
            }
        }
        for (size_t i=0;i<sites.size();++i) {
            Site& s=sites[i];
            if (s.op==Patch::First) continue;
            if (s.op==Patch::Last) {
                auto it=inv_outputs.find(s.input);
                check(it!=inv_outputs.end(),"second inverter missing first stage");
                Site& first=sites[it->second];
                check(first.index==s.index && first.scope==s.scope && first.sinks==0,
                      "incompatible DDR pairing or intermediate fanout");
                ++first.sinks;
                ++targeted[s.index];
            } else {
                check(!(retained[s.pre]&Direct),"multiple root buffers on one original driver");
            }
            retained[s.pre]|=Direct;
            check(final_outputs.emplace(s.post,i).second,"duplicate output stage");
        }
        for (const Site& s:sites) {
            if (s.op==Patch::First) check(s.sinks==1,"incomplete DDR pair");
        }
    }
    Id own(Id id) const { return retained[id]&~Direct; }
    void endpoint(Id old,Id now,bool ff=false) {
        ++endpoints;
        Id expected=retained[old];
        if (!(expected&Direct)) {
            if (expected!=now) fail("receiver mismatch on old driver "+std::to_string(old)+
                                   " expected post "+std::to_string(expected)+" got "+std::to_string(now));
            return;
        }
        auto target=final_outputs.find(now);
        check(target!=final_outputs.end(),"repair bypass or invalid polarity");
        Site& s=sites[target->second];
        check(s.pre==old,"redirected into a different original source");
        if (s.op==Patch::Last) {
            check(ff,"DDR repair affects a non-D sink");
            ++ddr_receivers[s.index];
        }
        ++source_moves;
        ++s.sinks;
    }
    void edges() {
        size_t j=0,extra=0;
        for (const Gate& g:post.gates) {
            if (extra<sites.size() && sites[extra].post==g.y) {++extra;continue;}
            const Gate& orig=pre.gates.at(j++);
            check(g.y==own(orig.y) && orig.kind==g.kind,"LUT output mismatch");
            unsigned width=pre.cells[orig.kind].arity;
            for (unsigned k=0;k<width;++k) endpoint(orig.a[k],g.a[k]);
            comb_inputs+=width;
        }
        check(extra==sites.size() && j==pre.gates.size(),"incomplete gate association");
        for (size_t k=0;k<pre.ff.size();++k) {
            check(own(pre.ff[k].q)==post.ff[k].q,"FF identity mismatch");
            endpoint(pre.ff[k].d,post.ff[k].d,true);
        }
        // Raw CLK IDs have already been resolved to the common clock by
        // each call to Design::finalize. Check every other bit explicitly.
        for (size_t k=0;k<pre.rams.size();++k) {
            auto& x=pre.rams[k];
            auto& y=post.rams[k];
            check(x.kind==y.kind && x.bits.size()==y.bits.size(),"RAM interface mismatch");
            size_t first=x.bits.size()-pre.kinds[x.kind].width;
            for (size_t m=1;m<first;++m) endpoint(x.bits[m],y.bits[m]);
            macro_inputs+=first-1;
            for (size_t m=first;m<x.bits.size();++m)
                check(own(x.bits[m])==y.bits[m],"RAM output identity changed");
        }
        for (size_t k=0;k<pre.po.size();++k) endpoint(pre.po[k],post.po[k]);
        for (auto& s:sites) check(s.sinks>0,"unused inserted cell");
        for (size_t i=0;i<64;++i) {
            if (targeted[i]) check(ddr_receivers[i]==2,"repaired DDR bit must feed two D pins");
        }
    }
public:
    Proof(Design& a,Design& b):
        pre(a),post(b),original(pre),repaired(post),retained(pre.nets,Open) {}
    void prove(Str top) {
        check(pre.pi==post.pi && pre.po.size()==post.po.size() &&
              pre.ff.size()==post.ff.size() && pre.rams.size()==post.rams.size(),
              "primary port, FF or RAM set changed");
        std::iota(retained.begin(),retained.begin()+original.node,0);
        walk(top,string(top));
        census();
        bind();
        edges();
        std::cout<<"PASS structural contraction "<<pre.nets<<" -> "<<post.nets
                 <<" buffers "<<buffer_count<<" DDR pairs "<<ddr_count
                 <<" endpoints "<<endpoints<<'\n';
    }

    void transfer(const char* path,uint64_t steps,const string& prefix) const {
        std::vector<Counter> counts(pre.nets);
        read_activity(path,steps,counts);
        pre.write(prefix+".pre.graph");
        post.write(prefix+".graph");
        Writer w(prefix+".tc");
        std::ofstream t(prefix+".map.tsv");
        t<<"post_id\tpre_id\tpost_input\tinverted\trole\tindex\tscope\tinstance\tcell\tloads\ttc\thigh\n";
        size_t extra=0;
        for (Id n=0;n<post.nets;++n) {
            if (extra<sites.size() && n==sites[extra].post) {
                const Site& s=sites[extra++];
                auto a=counts[s.pre];
                bool flip=s.op==Patch::First;
                if (flip) a.high=Id(steps-a.high);
                w.number(a.tc); w.number(a.high);
                t<<s.post<<'\t'<<s.pre<<'\t'<<s.input<<'\t'<<flip<<'\t'<<label(s.op)
                 <<'\t'<<s.index<<'\t'<<s.scope<<'\t'<<s.inst.name<<'\t'<<s.inst.kind
                 <<'\t'<<s.sinks<<'\t'<<a.tc<<'\t'<<a.high<<'\n';
            } else {
                auto a=counts[n-extra];
                w.number(a.tc); w.number(a.high);
            }
            w.end();
        }
        t.close();
        check(bool(t),"map write failed");
        w.finish();
        std::ofstream receipt(prefix+".proof.json");
        receipt<<"{\n  \"schema\": \"ob4-activity-contraction-v1\","
               <<"\n  \"steps\": "<<steps
               <<",\n  \"pre_nodes\": "<<pre.nets
               <<",\n  \"post_nodes\": "<<post.nets
               <<",\n  \"primary_inputs\": "<<pre.pi.size()
               <<",\n  \"primary_outputs\": "<<pre.po.size()
               <<",\n  \"flops\": "<<pre.ff.size()
               <<",\n  \"banks\": "<<pre.rams.size()
               <<",\n  \"clock_identities\": "<<pre.ff.size()+pre.rams.size()
               <<",\n  \"pre_comb\": "<<pre.gates.size()
               <<",\n  \"post_comb\": "<<post.gates.size()
               <<",\n  \"comb_input_pins\": "<<comb_inputs
               <<",\n  \"ram_graph_input_slots\": "<<macro_inputs
               <<",\n  \"endpoints\": "<<endpoints
               <<",\n  \"redirected_endpoints\": "<<source_moves
               <<",\n  \"root_buffers\": "<<buffer_count
               <<",\n  \"ddr_pairs\": "<<ddr_count
               <<",\n  \"ddr_d_pins\": "<<std::accumulate(ddr_receivers.begin(),ddr_receivers.end(),0u)
               <<",\n  \"ddr_bits\": [";
        bool first=true;
        for (size_t i=0;i<64;++i) if (targeted[i]) {
            if (!first) receipt<<", ";
            receipt<<i;
            first=false;
        }
        receipt<<"]\n}\n";
        receipt.close();
        check(bool(receipt),"proof receipt write failed");
    }
};
} // namespace

int main(int argc,char** argv) try {
    check(argc==10,"usage: transfer PRE.v POST.v cells.txt pins.txt banks.txt TOP PRE.tc STEPS prefix");
    std::ios_base::sync_with_stdio(false);
    string prefix=argv[9];
    for (const char* suffix:{".pre.graph",".pre.graph.counts",".graph",".graph.counts",
                             ".tc",".map.tsv",".proof.json"}) {
        struct stat buf{};
        if (lstat((prefix+suffix).c_str(),&buf)==0 || errno!=ENOENT)
            fail("require a fresh output prefix: "+prefix+suffix);
    }
    Source a(argv[1]),b(argv[2]);
    Design pre,post;
    auto compile=[&](Design& d,const Source& s) {
        d.read_tables(argv[3],argv[4],argv[5]);
        d.index(s.view);
        d.expand(argv[6],{},true);
        d.finalize();
    };
    compile(pre,a);
    compile(post,b);
    Proof p(pre,post);
    p.prove(argv[6]);
    p.transfer(argv[7],decimal(argv[8]),prefix);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"transfer: "<<e.what()<<'\n';
    return 1;
}
