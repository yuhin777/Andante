// Standalone post-hoc diagnostic on the first real panel. Replicate the
// isolated reread intervention without inspecting its measured traffic.
#define main real_pair_entry
#include "real.cpp"
#undef main

int main() {
  for (;;) {
    Run p;
    if(!(std::cin>>p.name)) return std::cin.eof()?0:2;
    auto &aux=p.aux;
    check(bool(std::cin>>p.path>>p.length>>p.fan>>p.local>>p.ratio>>p.p>>p.ni>>p.na
       >>p.stride>>p.logical>>p.ti>>p.ta>>aux.read>>aux.write>>aux.external>>aux.cold),"input");
    p.tc=p.ti; p.n=1; p.l2=p.dram=1; p.variant="M5"; p.config();
    Layout layout(p.c);
    MainTemplate m(layout,p.path.c_str(),p.na,false);
    Trace tr(1);
    emit_main(layout,m,tr,0,aux,[](double t){return t;});
    auto &a=tr.bucket[0];
    std::sort(a.begin(),a.end());
    auto k=p.keys(layout);
    for(char target : {'I','A'}) {
      for(int other=0;other<2;other++) {
        Cache state(p.c);
        double now=0;
        auto visit=[&](char which) {
          Stats ks,ids,other_stats;
          std::array<Stats,bins> bybin{};
          double duration=which=='I'?p.ti:p.ta;
          for(auto &e:(which=='I'?k:a)) {
            Stats &s=e.kind==Key?ks:e.kind==Index?ids:e.kind==Kv?bybin[e.bin]:other_stats;
            for(int i=0;i<e.copies;i++)
              state.access(now+duration*e.time,e.line,e.mask,e.kind==Write,s);
          }
          now=std::max(now+duration,state.now)+5000;
          if(which=='I') return p.logical*ks.miss();
          double dr=aux.cold+m.ids*ids.miss();
          for(int j=0;j<bins;j++) dr+=m.bytes[j]*bybin[j].miss();
          return dr;
        };
        double cold=visit(target);
        if(other) visit(target=='I'?'A':'I');
        else now+=target=='I'?p.ta:p.ti;
        double dr=visit(target);
        std::cout<<std::setprecision(15)<<p.name<<','<<target<<','<<other<<','<<cold<<','<<dr<<'\n';
      }
    }
  }
}
