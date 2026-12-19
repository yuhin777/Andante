// Reconstruct each chargeable gate with its combinational input cone and real receiver pins.
// Context cells are replicated only for electrical continuity. Charge each gate exactly once.
#include "design.hpp"
#include <filesystem>
#include <iomanip>
#include <cmath>
namespace fs=std::filesystem;
namespace {
struct Counts { uint64_t tc=0, high=0; };
struct Record { Id k=Open, scope=Open; Id x[6]{}; };
struct Projection {
    Design d;
    std::vector<Record> r;
    std::vector<Counts> a;
    std::vector<unsigned> ram,po;
    std::vector<std::array<double,6>> caps;
    uint64_t steps;
    bool ff_only = false;
    Projection(const char *v,const char *ports,const char* top,const char *tc,uint64_t intervals):
        steps(intervals) {
        check(steps>0 && steps<=UINT32_MAX,"unsupported interval count");
        d.record_owners=true;
        Source src(v);
        d.read_tables("cells.txt",ports,"banks.txt");
        d.index(src.view);d.expand(top,{},true);d.finalize();d.write("priced.graph");
        caps.resize(d.cells.size());
        std::ifstream cf("caps.txt");
        for (Id k=0;k<d.cells.size();++k) {
            const Cell& c=d.cells[k];
            string type;check(bool(cf>>type)&&type==c.name,"cell order");
            for(unsigned j=0;j<c.arity;++j) {
                string p;double cap;
                check(bool(cf>>p>>cap)&&p==c.order[j]&&cap>0,"pin load/order");
                caps[k][j]=cap;
            }
        }
        r.resize(d.nets);a.resize(d.nets);
        read_activity(tc,steps,a);
        a[Clock]={2*steps,0};
        auto ff=d.cells_by_name.at("DFFHQNx1_ASAP7_75t_R");
        for (const auto& g:d.gates) {
            r.at(g.y).k=g.kind;
            std::copy_n(g.a,d.cells[g.kind].arity,r[g.y].x);
        }
        for (const auto& b:d.ff) {
            int dp=d.cells[ff].d;
            r[b.q].k=ff;r[b.q].x[dp]=b.d;r[b.q].x[1-dp]=Clock;
        }
        for (auto [n,idx]:d.owners) {
            check(n<r.size()&&r[n].k!=Open&&r[n].scope==Open,"owner");
            r[n].scope=idx;
        }
        check(d.owners.size()==d.gates.size()+d.ff.size(),"owner count");
        std::ofstream scopes("scopes.tsv");
        for(Id i=0;i<d.scopes.size();++i) scopes<<i<<'\t'<<d.scopes[i].second<<'\n';
        ram.resize(d.nets);po.resize(d.nets);
        for(auto n:d.po)++po.at(n);
        for(const auto& m:d.rams) {
            auto& k=d.kinds[m.kind];
            bool dual=k.role=="masks"||k.role=="smem"||k.role=="tmem";
            for(Id j=1;j<m.bits.size()-k.width;++j) {
                if(!dual&&j>=3+k.aw&&j<3+2*k.aw) { check(m.bits[j]==m.bits[j-k.aw],"1RW alias");continue; }
                ++ram.at(m.bits[j]);
            }
        }
        // The source string_views are no longer needed after the scope ledger.
    }
    void target_flops() {
        ff_only = true;
        std::ofstream pins("flops.tsv");
        for (const auto& b : d.ff)
            pins << b.q << '\t' << b.d << '\t' << r.at(b.q).scope << '\n';
        check(bool(pins.flush()), "flop inventory");
    }
    size_t emit(Id lo,Id hi,const string& folder) {
        enum { None, Listener, Cone, Target };
        std::vector<unsigned char> included(r.size());
        Bus todo;
        size_t targets=0;
        for(Id i=lo;i<hi;++i) {
            if(r[i].k==Open || (ff_only && d.cells[r[i].k].d<0))continue;
            included[i]=Target;todo.push_back(i);++targets;
        }
        if(!targets)return 0;
        // Bring in the full fanin to a flip-flop Q, a top input, or a RAM output.
        while(!todo.empty()) {
            Id n=todo.back();todo.pop_back();
            const auto& g=r[n];const auto& c=d.cells[g.k];
            if(c.d>=0&&included[n]!=Target)continue;
            for(unsigned j=0;j<c.arity;++j) {
                Id p=g.x[j];
                if(r[p].k!=Open&&!included[p]) {included[p]=Cone;todo.push_back(p);}
            }
        }
        // Represent *all* off-cone standard input loads with the actual RVT cell and pin.
        for(Id i=3;i<r.size();++i)if(r[i].k!=Open&&!included[i]) {
            const auto& g=r[i];const auto& c=d.cells[g.k];
            for(unsigned j=0;j<c.arity;++j)if(included[g.x[j]]>=Cone) {included[i]=Listener;break;}
        }
        if(folder.empty())
            return r.size()-std::count(included.begin(),included.end(),None)+targets/12;
        check(fs::create_directory(folder),"stale output folder");
        std::ofstream v(folder+"/rx.v"),s(folder+"/pins.saif"),p(folder+"/loads.tcl"),
            m(folder+"/charge.tsv"),ids(folder+"/coverage.txt");
        uint64_t duration=3333*steps,annotations=0;
        std::vector<bool> input(r.size());input[Clock]=true;
        Bus bodies,ports;
        for(Id i=3;i<r.size();++i)if(included[i]) {
            bodies.push_back(i);
            const auto& g=r[i];const auto& c=d.cells[g.k];
            for(unsigned j=0;j<c.arity;++j)if(g.x[j]>=2&&!included[g.x[j]])input[g.x[j]]=true;
        }
        auto bit=[](Id i)->string {return i<2?"1'b"+std::to_string(i):i==Clock?"clk":"n"+std::to_string(i);};
        auto annot=[&](const string& key,Id i) {
            auto t=i==Clock?duration/2:a[i].high*3333;
            s<<"("<<key<<" (T0 "<<duration-t<<")(T1 "<<t<<")(TX 0)(TC "<<a[i].tc<<")(IG 0))";
            ++annotations;
        };
        v<<"module receiver(";
        for(Id i=2;i<r.size();++i) {
            if(!input[i] && !(included[i]>=Cone&&(po[i]||ram[i])))continue;
            if(!ports.empty())v<<',';
            ports.push_back(i);v<<bit(i);
        }
        v<<");\n";s<<"(SAIFILE\n(SAIFVERSION \"2.0\")\n(DIRECTION \"backward\")\n(DESIGN )\n"
            "(DIVIDER /)\n(TIMESCALE 1 ps)\n(DURATION "<<duration<<")\n(INSTANCE dut\n(NET\n";
        for(Id i:ports) {
            v<<(input[i]?"input ":"output ")<<bit(i)<<";\n";
            if(!input[i])p<<"set_load "<<std::setprecision(14)<<po[i]*3.898+ram[i]
                            <<" [get_ports "<<bit(i)<<"]\n";
            annot(bit(i),i);s<<'\n';
        }
        s<<")\n";
        for(Id i:bodies)if(included[i]<Cone||(!po[i]&&!ram[i]))v<<"wire n"<<i<<";\n";
        for(Id i:bodies) {
            char mark=included[i]==Target?'g':'z';
            const auto& g=r[i];const auto& c=d.cells[g.k];
            v<<c.name<<" "<<mark<<i<<" (."<<c.output<<"(n"<<i<<")";
            s<<"(INSTANCE "<<mark<<i<<" (NET ";
            annot(c.output,i);
            double work=0;
            for(unsigned j=0;j<c.arity;++j) {
                Id x=g.x[j];v<<", ."<<c.order[j]<<"("<<bit(x)<<")";
                s<<' ';annot(c.order[j],x);
                if(x!=Clock)work+=caps[g.k][j]*a[x].tc;
            }
            v<<");\n";s<<"))\n";
            if(mark=='g') m<<i<<'\t'<<g.scope<<'\t'<<g.k<<'\t'<<std::setprecision(15)<<work<<'\n';
        }
        v<<"endmodule\n";s<<"))\n";
        ids<<lo<<' '<<hi<<' '<<targets<<' '<<bodies.size()<<' '<<ports.size()<<' '<<annotations<<'\n';
        check(v.flush()&&p.flush()&&m.flush()&&s.flush()&&ids.flush(),"disk error");
        std::cout<<folder<<" target "<<targets<<" incl. context "<<bodies.size()<<std::endl;
        return bodies.size();
    }
    void bounded(Id limit) {
        // Budget only changes the cut. The selected gates retain the same fanin
        // and loads. Both the envelope and target count grow monotonically.
        const Id block=32768;
        Id begin=0;
        while(begin<d.nets) {
            Id pass=0, fail=(std::min(d.nets-begin,limit)+block-1)/block+1;
            while(pass+1<fail) {
                Id mid=pass+(fail-pass)/2;
                Id end=std::min(d.nets,begin+mid*block);
                if(emit(begin,end,{})<=limit)pass=mid;
                else fail=mid;
            }
            Id end=std::min(d.nets,begin+pass*block);
            // A coarse block may combine several large but independent cones.
            // Refine only an overflowing first block, never the electrical cone.
            if (!pass) {
                Id bad=std::min(d.nets,begin+block);
                while (end+1<bad) {
                    Id mid=end+(bad-end)/2;
                    if (emit(begin,mid,{})<=limit) end=mid;
                    else bad=mid;
                }
                if (end==begin) {
                    std::cerr<<"target "<<begin<<" needs "<<emit(begin,begin+1,{})
                             <<" weighted cells for budget "<<limit<<'\n';
                    check(false,"budget below one target's electrical cone");
                }
            }
            emit(begin,end,"part-"+std::to_string(begin));
            begin=end;
        }
    }
};
}
int main(int argc,char** argv)try{
    check(argc==7 || (argc==8 && Str(argv[7])=="--ff-only"),
          "project NETLIST PORTS TOP TC STEPS WIDTH_OR_@BUDGET [--ff-only]");
    std::ios::sync_with_stdio(false);
    Projection view(argv[1],argv[2],argv[3],argv[4],decimal(argv[5]));
    if(argc==8)view.target_flops();
    string arg=argv[6];
    check(!arg.empty(),"empty budget");
    bool adaptive=arg[0]=='@';
    auto budget=decimal(adaptive?arg.substr(1):arg);
    check(budget>=1000&&budget<50000000,"width");
    Id width=Id(budget);
    if(adaptive)view.bounded(width);
    else for(Id i=0;i<view.d.nets;i+=width)view.emit(i,std::min(view.d.nets,i+width),"part-"+std::to_string(i));
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
