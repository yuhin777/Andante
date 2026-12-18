#pragma once
// Compile the pinned Yosys write_verilog -noattr -noexpr -nohex -nodec
// -simple-lhs format to the settled replay graph. This is a deliberately
// narrow parser. Escaped names terminate only at Verilog whitespace.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using Id = uint32_t;
using Bus = std::vector<Id>;
using Str = std::string_view;
using Pins = std::unordered_map<Str,Bus>;
using std::string;
[[noreturn]] void fail(const string& msg) { throw std::runtime_error(msg); }
inline void check(bool ok, const char* msg) { if (!ok) fail(msg); }
constexpr Id Unknown=2, Direct=1u<<31, Open=Direct-1, Visiting=Direct-2;
constexpr Id Clock=2; // Compact ID. Raw ID 2 denotes X before resolution.

struct Source {
    Str view;
    explicit Source(const char* name) {
        int fd = open(name,O_RDONLY);
        check(fd>=0,"cannot open netlist");
        struct stat sb{};
        check(fstat(fd,&sb)==0 && sb.st_size>0,"empty netlist");
        auto p = mmap(nullptr,sb.st_size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        check(p!=MAP_FAILED,"mmap failed");
        view = Str(static_cast<char*>(p),sb.st_size);
    }
    ~Source() { munmap(const_cast<char*>(view.data()), view.size()); }
};

uint64_t decimal(Str s) {
    uint64_t n=0;
    auto end=s.data()+s.size();
    auto r=std::from_chars(s.data(),end,n);
    if (s.empty() || r.ec!=std::errc{} || r.ptr!=end) fail("bad unsigned number "+string(s));
    return n;
}
// Use the same canonical format for sink checks, transfer and projection.
// The first charged sample may differ from the last uncharged sample.
template<class Record>
void read_activity(const char* file,uint64_t steps,std::vector<Record>& activity) {
    check(steps>0 && steps<=UINT32_MAX && activity.size()>Clock,"invalid activity dimensions");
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

bool space(char c) { return c==' ' || c=='\n' || c=='\t' || c=='\r' || c=='\f'; }
bool digit(char c) { return c>='0' && c<='9'; }
bool ident(char c) {
    return (c>='a' && c<='z') || (c>='A' && c<='Z') || c=='_' || c=='$';
}

struct Lexer {
    Str text,tok;
    size_t i=0, at=0;
    size_t line=1;
    explicit Lexer(Str s, size_t first=1) : text(s),line(first) { advance(); }
    void advance() {
        const size_t len=text.size();
        for (;;) {
            while (i<len && space(text[i])) { line+=text[i]=='\n'; ++i; }
            if (i==len) { at=i; tok={}; return; }
            if (i+1<len && text[i]=='/' && text[i+1]=='/') {
                i+=2;
                while (i<len && text[i]!='\n') ++i;
                continue;
            }
            if (i+1<len && text[i]=='/' && text[i+1]=='*') {
                i+=2;
                while (i+1<len && !(text[i]=='*' && text[i+1]=='/')) {line+=text[i]=='\n'; ++i;}
                check(i+1<len,"unclosed comment");
                i+=2;
                continue;
            }
            break;
        }
        at=i;
        char c=text[i++];
        if (c=='\\') {
            while (i<len && !space(text[i])) ++i;
            check(i<len && i>at+1,"malformed escaped identifier");
        } else if (ident(c) || digit(c)) {
            while (i<len && (ident(text[i]) || digit(text[i]) || text[i]=='\'')) ++i;
        }
        tok=text.substr(at,i-at);
    }
    bool take(Str s) {
        if (tok!=s) return false;
        advance();
        return true;
    }
    void need(Str s) {
        if (!take(s)) fail("expected "+string(s)+" found "+string(tok.substr(0,80)));
    }
    Str name() {
        Str s=tok;
        check(!s.empty() && (ident(s.front()) || s.front()=='\\'),"expected identifier");
        if (s.front()=='\\') s.remove_prefix(1);
        advance();
        return s;
    }
    int integer() {
        bool neg=take("-");
        auto v=decimal(tok);
        check(v<(1u<<29),"index too large");
        advance();
        return neg ? -int(v) : int(v);
    }
};

struct Cell {
    string name,output;
    std::array<string,6> order;
    unsigned arity=0;
    int d=-1;
    uint64_t lut=0,count=0;
};
struct RamType {
    string role;
    Id depth,width,aw;
    uint64_t count=0;
    Id mask_pins() const { return role=="l2tag" ? 4 : (width+7)/8; }
};
struct Gate { Id y,kind,a[6]; };
struct Flop { Id d,q,clk; };
struct Ram { Id kind; Bus bits; };
struct Module { Str src; size_t line; bool active=false; uint64_t instances=0; };
struct Port { string name; bool input; Id width; Bus bits; };
struct Wire {
    Id base;
    int left,right;
    char direction=0;
    bool declared=false;
    Id width() const { return Id(std::abs(left-right)+1); }
    Id bit(int i) const {
        if (i<std::min(left,right) || i>std::max(left,right)) fail("bit select out of range");
        return base+Id(std::abs(i-right));
    }
};

template<class F> void table(const char* path,F use) {
    std::ifstream f(path);
    if (!f) fail("cannot open "+string(path));
    string row;
    size_t line=0;
    while (std::getline(f,row)) {
        ++line;
        std::istringstream in(row);
        string key,extra;
        if (!(in>>key)) continue;
        try {
            use(key,in);
            check(!(in>>extra),"extra table field");
        } catch (const std::exception& e) {
            fail(string(path)+":"+std::to_string(line)+" "+e.what());
        }
    }
    check(f.eof(),"table read error");
}

// Local solver consumes unsigned ASCII fields. Buffer the larger diagrams
// without constructing a string for every individual gate.
struct Writer {
    std::ofstream file;
    std::array<char,1<<16> buf;
    size_t count=0;
    explicit Writer(const string& name) : file(name) {
        check(bool(file),"cannot open graph for writing");
    }
    void flush() { file.write(buf.data(),count); count=0; check(bool(file),"graph write error"); }
    void number(uint64_t n) {
        if (count+32>buf.size()) flush();
        auto r=std::to_chars(buf.data()+count,buf.data()+buf.size(),n);
        check(r.ec==std::errc{},"number conversion failed");
        count=size_t(r.ptr-buf.data());
        buf[count++]=' ';
    }
    void end() { check(count>0,"empty graph row"); buf[count-1]='\n'; }
    void text(const string& s) { flush(); file<<s<<' '; }
    void finish() { flush(); file.close(); check(bool(file),"graph close failed"); }
};

struct Design {
    // Only power projection needs one ownership record per standard cell.
    bool record_owners=false;
    std::vector<std::pair<Id,Id>> owners;
    std::unordered_map<Str,Module> modules;
    std::unordered_map<Str,Id> cells_by_name, rams_by_name, ports_by_name;
    std::vector<Cell> cells;
    std::vector<RamType> kinds;
    std::vector<string> ram_names;
    std::vector<Port> ports;
    Bus links{Direct,Direct|1,Open};
    Id nets=3;
    Bus pi,po,order,path;
    std::vector<std::pair<Id,Str>> scopes;
    std::vector<Gate> gates;
    std::vector<Flop> ff;
    std::vector<Ram> rams;
    uint64_t sentinels=0;
    bool connected_clock=false;

    void read_tables(const char* lib,const char* names,const char* banks) {
        table(lib,[&](const string& key,std::istream& s) {
            Cell c;
            c.name=key;
            string fn;
            check(bool(s>>c.output>>fn>>c.arity) && c.arity>=1 && c.arity<=6,"bad cell");
            std::set<string> used{c.output};
            for (unsigned i=0;i<c.arity;++i) {
                check(bool(s>>c.order[i]) && used.insert(c.order[i]).second,"bad pin list");
            }
            if (fn=="DFF") {
                check(c.arity==2 && c.output=="QN" && used.count("D") && used.count("CLK"),
                      "DFF must expose QN from D and CLK");
                c.d=c.order[0]=="D" ? 0 : 1;
            } else {
                c.lut=decimal(fn);
                check(c.arity==6 || (c.lut>>(1u<<c.arity))==0,"LUT overflow");
            }
            cells.push_back(c);
        });
        table(names,[&](const string& key,std::istream& s) {
            Port p{};
            p.input=key=="i";
            check((p.input || key=="o") && bool(s>>p.name>>p.width) &&
                  p.width>0 && p.width<(1u<<28) && p.name!="clk","bad port");
            ports.push_back(p);
        });
        table(banks,[&](const string& key,std::istream& s) {
            RamType ram{};
            ram.role=key;
            check(bool(s>>ram.depth>>ram.width) && ram.depth>=2 && ram.depth<=65536 &&
                  ram.width>=1 && ram.width<=65536,"bad SRAM dimensions");
            if (key=="l2tag")
                check(ram.depth==512 && ram.width==196,"bad l2tag geometry");
            while ((1u<<ram.aw)<ram.depth) ++ram.aw;
            kinds.push_back(ram);
            ram_names.emplace_back("OB4RAM_"+key);
        });
        check(!cells.empty() && !ports.empty(),"empty cell or port specification");
        for (Id i=0;i<cells.size();++i)
            check(cells_by_name.emplace(cells[i].name,i).second,"duplicate cell");
        for (Id i=0;i<kinds.size();++i)
            check(!cells_by_name.count(ram_names[i]) && rams_by_name.emplace(ram_names[i],i).second,
                  "ambiguous SRAM type");
        for (Id i=0;i<ports.size();++i)
            check(ports_by_name.emplace(ports[i].name,i).second,"duplicate port");
    }
    void index(Str src) {
        Lexer l(src);
        while (!l.tok.empty()) {
            size_t begin=l.at,line=l.line;
            l.need("module");
            Str name=l.name();
            check(!cells_by_name.count(name) && !rams_by_name.count(name),"leaf name redefined");
            while (l.tok!="endmodule") {
                check(!l.tok.empty() && l.tok!="module","missing endmodule");
                l.advance();
            }
            Module def{src.substr(begin,l.i-begin),line};
            check(modules.emplace(name,def).second,"duplicate module");
            l.advance();
        }
        // These are storage reservations only. New or repeated instances
        // are expanded in call order without relying on a module census.
        gates.reserve(src.size()/128);
        ff.reserve(src.size()/1400);
        links.reserve(src.size()/72);
    }
    Id allocate(Id w) {
        check(links.size()+w<Visiting,"wire index overflow");
        Id first=Id(links.size());
        links.resize(first+w,Open);
        return first;
    }
    void alias(Id dst,Id src) {
        check(dst>Unknown && dst<links.size(),"constant or invalid destination");
        if (links[dst]!=Open) fail("multiple drivers for raw wire "+std::to_string(dst));
        links[dst]=src;
    }
    Id driver(Id raw) {
        check(nets<Visiting,"net ID overflow");
        Id n=nets++;
        alias(raw,Direct|n);
        return n;
    }
    string context(Id raw) const {
        string s="raw wire "+std::to_string(raw);
        auto it=std::upper_bound(scopes.begin(),scopes.end(),raw,
            [](Id i,const auto& scope){return i<scope.first;});
        if (it!=scopes.begin()) {
            --it;
            s+=" in "+string(it->second)+" at declaration bit "+std::to_string(raw-it->first);
        }
        return s;
    }
    Id resolve(Id raw,bool clock=false) {
        Id p=raw;
        path.clear();
        while (p<Direct) {
            if (p==Visiting) fail("cyclic alias at "+context(raw));
            if (p==Open || p==Unknown)
                fail(string(p==Open ? "orphan" : "X/Z")+" source for "+context(raw)+
                     (path.size()>1 ? " via "+context(path.back()) : ""));
            check(p<links.size(),"bad wire ID");
            Id next=links[p];
            if (next<Direct) {
                path.push_back(p);
                links[p]=Visiting;
            }
            p=next;
        }
        for (Id k:path) links[k]=p;
        p^=Direct;
        if ((p==Clock)!=clock) fail("unexpected clock on "+context(raw));
        return p;
    }
    void expand(Str name,const Pins& bound,bool top,unsigned level=0);
    void place_ram(Id kind,const Pins& bound);
    void finalize();
    void write(const string& filename);
};

// A scope's strings point directly into the mapped file. Only active
// scopes keep symbol tables, while the full graph stores only integer IDs.
struct Scope {
    Design& d;
    const Id scope=Id(d.scopes.size()-1);
    Lexer l;
    std::unordered_map<Str,Wire> wires;
    std::unordered_set<Str> header,instances;
    Bus first,second;
    explicit Scope(Design& design,const Module& m):d(design),l(m.src,m.line) {}
    void part(Bus& bits,unsigned depth) {
        check(depth<128,"expression too deep");
        if (l.take("{")) {
            do { part(bits,depth+1); } while (l.take(","));
            l.need("}");
            return;
        }
        if (!l.tok.empty() && digit(l.tok.front())) {
            Str val=l.tok;
            size_t sep=val.find("'b");
            check(sep!=Str::npos && sep>0,"expected sized binary literal");
            uint64_t w=decimal(val.substr(0,sep));
            val.remove_prefix(sep+2);
            check(w>0 && w==val.size(),"truncated binary literal");
            for (char b:val) {
                if (b=='0'||b=='1') bits.push_back(Id(b-'0'));
                else {
                    check(b=='x'||b=='X'||b=='z'||b=='Z',"unsupported literal");
                    ++d.sentinels;
                    bits.push_back(Unknown);
                }
            }
            l.advance();
            return;
        }
        Str nm=l.name();
        auto it=wires.find(nm);
        if (it==wires.end()) fail("unknown wire "+string(nm));
        const Wire& wire=it->second;
        int a=wire.left,b=wire.right;
        if (l.take("[")) {
            a=l.integer();
            b=l.take(":")?l.integer():a;
            l.need("]");
            check(a==b || ((a>b)==(wire.left>wire.right)),"reversed part select");
        }
        Id hi=wire.bit(a),lo=wire.bit(b);
        for (Id p=hi;;--p) {
            bits.push_back(p);
            if (p==lo) break;
        }
    }
    void expr(Bus& bits) {
        bits.clear();
        part(bits,0);
        std::reverse(bits.begin(),bits.end());
    }
    void declare(char dir) {
        l.advance();
        l.take("signed");
        int a=0,b=0;
        if (l.take("[")) { a=l.integer(); l.need(":"); b=l.integer(); l.need("]"); }
        do {
            Str nm=l.name();
            auto result=wires.emplace(nm,Wire{0,a,b});
            Wire& w=result.first->second;
            if (result.second) w.base=d.allocate(w.width());
            check(w.left==a && w.right==b,"conflicting wire shape");
            if (dir) {
                check(!w.direction && header.erase(nm)==1,"bad module port declaration");
                w.direction=dir;
            } else {
                check(!w.declared,"duplicate wire declaration");
                w.declared=true;
            }
        } while (l.take(","));
        l.need(";");
    }
    void connect(Str name,const Pins& bound,bool top) {
        l.need("module");
        check(l.name()==name,"module index mismatch");
        l.need("(");
        if (!l.take(")")) {
            do { check(header.insert(l.name()).second,"duplicate header port"); }
            while (l.take(","));
            l.need(")");
        }
        l.need(";");
        if (top) check(header.size()==d.ports.size()+1,"top port count mismatch");
        else for (const auto& p:bound)
            if (!header.count(p.first)) fail("unknown child port "+string(p.first));
        while (l.tok=="input" || l.tok=="output" || l.tok=="wire")
            declare(l.tok=="input"?'i':l.tok=="output"?'o':0);
        check(header.empty(),"missing I/O declaration");
        // Iterate the declared ports in source order so direct driver IDs
        // are reproducible across standard library implementations.
        std::vector<std::pair<Str,Wire>> io;
        for (auto& p:wires) if (p.second.direction) io.emplace_back(p.first,p.second);
        std::sort(io.begin(),io.end(),[](const auto& x,const auto& y){return x.second.base<y.second.base;});
        for (auto& p:io) {
            Str key=p.first;
            const Wire& w=p.second;
            if (top) {
                if (key=="clk") {
                    check(w.direction=='i' && w.width()==1 && !d.connected_clock,"bad clock port");
                    d.connected_clock=true;
                    d.alias(w.base,Direct|Clock);
                    continue;
                }
                auto port=d.ports_by_name.find(key);
                if (port==d.ports_by_name.end()) fail("unknown top port "+string(key));
                auto& spec=d.ports[port->second];
                if (spec.input!=(w.direction=='i') || spec.width!=w.width() || !spec.bits.empty())
                    fail("top pin mismatch "+string(key));
                for (Id j=0;j<w.width();++j) {
                    Id raw=w.base+j;
                    spec.bits.push_back(raw);
                    if (spec.input) d.driver(raw);
                }
            } else {
                auto it=bound.find(key);
                if (it==bound.end()) {
                    if (w.direction=='o') continue; // Omitted child observer.
                    fail("missing child input "+string(key));
                }
                const Bus& actual=it->second;
                if (w.direction=='o' && actual.empty()) continue;
                if (actual.size()!=w.width()) fail("width mismatch for "+string(key));
                for (Id j=0;j<w.width();++j) {
                    if (w.direction=='i') d.alias(w.base+j,actual[j]);
                    else d.alias(actual[j],w.base+j);
                }
            }
        }
    }
    void standard(Id kind) {
        Cell& c=d.cells[kind];
        Gate gate{};
        gate.kind=kind;
        unsigned seen=0;
        do {
            l.need(".");
            Str pin=l.name();
            l.need("(");
            expr(first);
            l.need(")");
            check(first.size()==1,"standard cell pin must be scalar");
            unsigned j=0;
            if (pin==c.output) gate.y=first[0];
            else {
                while (j<c.arity && c.order[j]!=pin) ++j;
                if (j>=c.arity) fail("unknown pin "+c.name+"."+string(pin));
                gate.a[j++]=first[0];
            }
            check((seen&(1u<<j))==0,"duplicate standard cell pin");
            seen|=1u<<j;
        } while (l.take(","));
        check(seen==(2u<<c.arity)-1,"incomplete standard cell");
        l.need(")");
        l.need(";");
        gate.y=d.driver(gate.y);
        if(d.record_owners)d.owners.emplace_back(gate.y,scope);
        if (c.d>=0) d.ff.push_back({gate.a[c.d],gate.y,gate.a[1-c.d]});
        else d.gates.push_back(gate);
        ++c.count;
    }
    void body(unsigned level) {
        while (!l.take("endmodule")) {
            if (l.take("assign")) {
                expr(first);
                l.need("=");
                expr(second);
                l.need(";");
                check(first.size()==second.size(),"assign width mismatch");
                for (size_t i=0;i<first.size();++i) d.alias(first[i],second[i]);
                continue;
            }
            if (l.tok=="wire") { declare(0); continue; }
            Str kind=l.name(),ins=l.name();
            if (!instances.insert(ins).second) fail("duplicate instance "+string(ins));
            l.need("(");
            auto cell=d.cells_by_name.find(kind);
            if (cell!=d.cells_by_name.end()) {
                standard(cell->second);
                continue;
            }
            Pins actual;
            if (!l.take(")")) {
                do {
                    l.need(".");
                    auto key=l.name();
                    auto pin=actual.emplace(key,Bus{});
                    check(pin.second,"duplicate submodule port");
                    l.need("(");
                    if (!l.take(")")) { expr(pin.first->second); l.need(")"); }
                } while (l.take(","));
                l.need(")");
            }
            l.need(";");
            auto bank=d.rams_by_name.find(kind);
            if (bank!=d.rams_by_name.end()) d.place_ram(bank->second,actual);
            else d.expand(kind,actual,false,level+1);
        }
        check(l.tok.empty(),"trailing module data");
    }
};

void Design::expand(Str name,const Pins& bound,bool top,unsigned level) {
    auto it=modules.find(name);
    if (it==modules.end()) fail("unsupported module "+string(name));
    auto& m=it->second;
    check(level<256 && !m.active,"recursive or excessive hierarchy");
    m.active=true;
    ++m.instances;
    scopes.emplace_back(Id(links.size()),name);
    Scope sc(*this,m);
    try {
        sc.connect(name,bound,top);
        sc.body(level);
    } catch (const std::exception& e) {
        fail(string(name)+":"+std::to_string(sc.l.line)+": "+e.what());
    }
    m.active=false;
}

void Design::place_ram(Id kind,const Pins& bound) {
    auto& k=kinds[kind];
    bool dual=k.role=="masks" || k.role=="smem" || k.role=="tmem";
    check(bound.size()==(dual?8u:7u),"unexpected bank interface");
    auto get=[&](const string& name,Id width)->const Bus& {
        auto it=bound.find(name);
        if (it==bound.end() || it->second.size()!=width) fail(k.role+" bad SRAM port "+name);
        return it->second;
    };
    Ram bank{kind,{}};
    auto& b=bank.bits;
    auto add=[&](const string& name,Id w) {
        const auto& src=get(name,w);
        b.insert(b.end(),src.begin(),src.end());
    };
    add("clk",1);
    add("re",1);
    add("we",1);
    add(dual?"ra":"addr",k.aw);
    add(dual?"wa":"addr",k.aw);
    add("mask",k.mask_pins());
    add("wd",k.width);
    for (Id raw:get("rd",k.width)) b.push_back(driver(raw));
    rams.emplace_back(std::move(bank));
    ++k.count;
}

void Design::finalize() {
    check(connected_clock,"no top clk");
    // Packed wire vectors are low bit first. The last named pin is
    // the least significant part in each projection.
    for (auto p=ports.rbegin();p!=ports.rend();++p) {
        check(p->bits.size()==p->width,"missing top pin");
        Bus& dst=p->input?pi:po;
        for (Id raw:p->bits) dst.push_back(resolve(raw));
    }
    for (auto& f:ff) {
        f.d=resolve(f.d);
        resolve(f.clk,true);
    }
    for (auto& g:gates)
        for (Id i=0;i<cells[g.kind].arity;++i)
            g.a[i]=resolve(g.a[i]);
    for (auto& ram:rams) {
        resolve(ram.bits[0],true);
        for (size_t i=1;i<ram.bits.size()-kinds[ram.kind].width;++i)
            ram.bits[i]=resolve(ram.bits[i]);
    }
    check(!pi.empty() && !po.empty(),"empty external interface");
    size_t bank_bits=0;
    for (auto& ram:rams) bank_bits+=kinds[ram.kind].width;
    check(nets==3+pi.size()+ff.size()+gates.size()+bank_bits,"driver census mismatch");
    auto wire_count=links.size()-3;
    Bus{}.swap(links);

    Bus producer(nets,Open);
    for (Id i=0;i<gates.size();++i) producer[gates[i].y]=i;
    std::vector<uint8_t> state(gates.size());
    struct Frame { Id gate,index; };
    std::vector<Frame> stack;
    order.reserve(gates.size());
    for (Id start=0;start<gates.size();++start) {
        if (state[start]) continue;
        stack.push_back({start,0});
        state[start]=1;
        while (!stack.empty()) {
            auto& f=stack.back();
            const auto& g=gates[f.gate];
            if (f.index==cells[g.kind].arity) {
                state[f.gate]=2;
                order.push_back(f.gate);
                stack.pop_back();
            } else {
                Id src=producer[g.a[f.index++]];
                if (src==Open || state[src]==2) continue;
                if (state[src]==1) fail("combinational cycle at net "+std::to_string(gates[src].y));
                state[src]=1;
                stack.push_back({src,0});
            }
        }
    }
    check(order.size()==gates.size(),"incomplete topology");
    size_t instances=0,unused=0;
    for (const auto& m:modules) {
        instances+=m.second.instances;
        unused+=m.second.instances==0;
    }
    std::cout<<"wire bits "<<wire_count<<" modules "<<modules.size()<<" instances "<<instances
             <<" unused modules "<<unused<<" dead X/Z literals "<<sentinels<<'\n';
}

void Design::write(const string& filename) {
    Writer w(filename);
    w.number(nets); w.number(pi.size()); w.number(po.size());
    w.number(ff.size()); w.number(gates.size()); w.number(rams.size()); w.end();
    for (auto p:{&pi,&po}) { for (auto n:*p) w.number(n); w.end(); }
    for (const auto& f:ff) { w.number(f.d); w.number(f.q); w.end(); }
    for (Id idx:order) {
        const auto& g=gates[idx];
        const auto& c=cells[g.kind];
        w.number(g.y); w.number(c.lut); w.number(c.arity);
        for (Id j=0;j<c.arity;++j) w.number(g.a[j]);
        w.end();
    }
    for (const auto& ram:rams) {
        const auto& t=kinds[ram.kind];
        w.text(t.role);
        w.number(t.depth); w.number(t.width); w.number(t.aw);
        for (size_t j=1;j<ram.bits.size();++j) w.number(ram.bits[j]);
        w.end();
    }
    w.finish();
    std::map<string,uint64_t> census;
    for (auto& c:cells) if (c.count) census[c.name]=c.count;
    for (Id i=0;i<kinds.size();++i) if (kinds[i].count) census[ram_names[i]]=kinds[i].count;
    std::ofstream out(filename+".counts");
    for (const auto& p:census) out<<p.first<<' '<<p.second<<'\n';
    out.close();
    check(bool(out),"count file write failed");
    std::cout<<"nets "<<nets<<" pi "<<pi.size()<<" po "<<po.size()<<" dff "<<ff.size()
             <<" comb "<<gates.size()<<" banks "<<rams.size()<<" types "<<census.size()<<'\n';
}
} // namespace
