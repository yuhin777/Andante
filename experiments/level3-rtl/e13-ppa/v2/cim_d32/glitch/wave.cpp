// Evaluate a mapped one-output gate graph in stable and delayed modes.
// Input times are hundredths of ps. State changes only on rising edges.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
constexpr int period=333300, Q=128, primary=2+2*Q, widths=5;

struct Pin {
    int id, wire[2], path[32];
};
struct Event {
    int t, pin;
    bool operator<(const Event &b) const {
        return t!=b.t?t<b.t:pin<b.pin;
    }
};
struct Signal {
    string name;
    int value=0, start=0, arity=0;
    uint64_t table=0;
    Pin in[widths]{};
    int launch[2]{}, d=-1;
    vector<int> crossings;
    int toggles=0, stable=0, cycles1=0, rejected=0, latest=0;
    int64_t duration1=0;
    int pulses[5]{};

    void measure(bool measure_activity) {
        if(!measure_activity) { start=value; crossings.clear(); }
        assert(int(crossings.size()%2)==(start^value));
        int t0=0, v=start;
        stable+=start^value;
        cycles1+=value;
        toggles+=crossings.size();
        for(unsigned j=0;j<crossings.size();j++) {
            int t=crossings[j];
            assert(t>=t0 && t<period);
            duration1+=v*(t-t0);
            v^=1;
            if(j%2) {
                int width=t-t0;
                pulses[width<1000 ? 0 : width<2000 ? 1 : width<4000 ? 2 : width<8000 ? 3 : 4]++;
            }
            latest=max(latest,t);
            t0=t;
        }
        duration1+=v*(period-t0);
    }
};

void combinational(Signal &g,const vector<Signal>& nodes,bool first,int rejection) {
    g.start=g.value;
    g.crossings.clear();
    static vector<Event> inputs;
    inputs.clear();
    int code=0;
    for(int j=0;j<g.arity;j++) {
        auto &p=g.in[j];
        auto &src=nodes[p.id];
        int v=src.start;
        code|=v<<j;
        int last=-1;
        for(int edge:src.crossings) {
            v^=1;
            int t=edge+p.wire[v];
            // At a pin, suppress an inverted edge pair if asymmetric wire
            // delay reverses its time order.
            if(t<=last) {
                assert(inputs.size() && inputs.back().pin==j);
                inputs.pop_back();
                last=inputs.empty() || inputs.back().pin!=j ? -1 : inputs.back().t;
            } else {
                inputs.push_back({t,j});
                last=t;
            }
        }
    }
    int expected=(g.table>>code)&1;
    if(first) { g.start=g.value=expected; return; }
    assert(g.start==expected);
    if(inputs.empty()) return;
    sort(inputs.begin(),inputs.end());
    int pending=-1;
    for(unsigned i=0;i<inputs.size();) {
        int t=inputs[i].t;
        unsigned from=i;
        do { code^=1<<inputs[i++].pin; } while(i<inputs.size() && inputs[i].t==t);
        int dest=(g.table>>code)&1;
        if(dest==g.value) continue;
        int delay=1;
        for(unsigned k=from;k<i;k++) delay=max(delay,g.in[inputs[k].pin].path[code]);
        g.value=dest;
        if(!g.crossings.empty() && (t<pending || t+delay<=g.crossings.back())) {
            g.crossings.pop_back();
            ++g.rejected;
            pending=-1;
        } else {
            g.crossings.push_back(t+delay);
            pending=t+(delay*rejection+50)/100;
        }
    }
    assert(((g.table>>code)&1)==uint64_t(g.value));
}

void launch(Signal& g,int value,int time,bool first) {
    g.start=g.value;
    g.value=value;
    g.crossings.clear();
    if(first) g.start=value;
    else if(g.value!=g.start) g.crossings.push_back(time);
}

int main(int argc,char**argv) {
    assert(argc==6 || argc==7);
    array<array<int,2>,Q> qarrival{};
    if(argc==7) {
        ifstream f(argv[6]);
        for(auto &pair:qarrival) for(int &d:pair) {
            f>>d;
            assert(f && d>0 && d<=120000);
        }
    }
    ifstream graph(argv[1]), input(argv[2]);
    ofstream out(argv[3]);
    int skew=stoi(argv[4])*100, rejection=stoi(argv[5]);
    int n, nf;
    graph>>n>>nf;
    assert(graph && n>primary && n<50000 && nf>0 && nf<n-primary);
    vector<Signal> nodes(n);
    array<int,27> outputs;
    for(int &id:outputs) graph>>id;
    for(int i=0;i<n;i++) {
        auto &g=nodes[i];
        graph>>g.name;
        if(i<primary) continue;
        if(i<primary+nf) {
            graph>>g.d>>g.launch[0]>>g.launch[1];
            assert(g.d>=0 && g.d<n);
        } else {
            graph>>g.arity>>g.table;
            assert(g.arity>0 && g.arity<=widths);
            for(int j=0;j<g.arity;j++) {
                auto &p=g.in[j];
                graph>>p.id>>p.wire[0]>>p.wire[1];
                for(int k=0;k<(1<<g.arity);k++) graph>>p.path[k];
                assert(p.id>=0 && p.id<i);
                assert(p.wire[0]>=0 && p.wire[1]>=0);
            }
        }
        assert(graph);
    }
    vector<int> next(nf);
    int live=0;
    for(int stream=0;stream<16;stream++) {
        fill(next.begin(),next.end(),1);
        for(int t=0;t<586;t++) {
            bool first=t==0;
            int load,read,answer;
            string k,q;
            input>>load>>read>>k>>q>>answer;
            assert(input && k.size()==32 && q.size()==32);
            launch(nodes[0],load,10000,first);
            launch(nodes[1],read,10000,first);
            for(int j=0;j<2*Q;j++) {
                int bit=j%Q;
                int c=(j<Q?k:q)[31-bit/4];
                int v=((c<='9'?c-'0':10+c-'a')>>(bit%4))&1;
                // An affine permutation keeps the scalar skew envelope
                // independent of operand values, stream, cycle and graph.
                int arrival=j<Q?10000:120000-skew*((bit*73+11)%128)/127;
                if(argc==7 && j>=Q) arrival=qarrival[bit][v];
                launch(nodes[2+j],v,arrival,first);
            }
            for(int j=0;j<nf;j++) {
                auto &g=nodes[primary+j];
                launch(g,next[j],g.launch[next[j]],first);
            }
            for(int i=primary+nf;i<n;i++) combinational(nodes[i],nodes,first,rejection);
            if(answer>>27) {
                ++live;
                for(int j=0;j<27;j++) {
                    if(nodes[outputs[j]].value!=((answer>>j)&1)) {
                        cerr<<"bad output "<<stream<<" "<<t<<" "<<j<<"\n";
                        return 1;
                    }
                }
            }
            for(int j=0;j<nf;j++) next[j]=1^nodes[nodes[primary+j].d].value;
            for(auto &g:nodes) g.measure(!first);
        }
    }
    assert(live==8192);
    for(auto &g:nodes) {
        out<<g.name<<" "<<g.stable<<" "<<g.cycles1<<" "<<g.toggles<<" "<<g.duration1
           <<" "<<g.rejected<<" "<<g.latest;
        for(int i:g.pulses) out<<" "<<i;
        out<<"\n";
    }
    cout<<live<<" live\n";
}
