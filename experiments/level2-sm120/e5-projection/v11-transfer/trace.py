"""Instrument the frozen projection in a scratch tree. No changes to the grants."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ORIGIN=HERE.parent/"v11-contention"
sys.path.insert(0,str(ORIGIN))
from stage import stage,once

OBSERVER=r'''
struct Observer: Coupled {
  using Coupled::Coupled;
  std::ofstream log;
  int blocks=0, passes=0;
  void start(const std::string &path, const std::string &map) {
    u32 hdr[8]{};
    std::ifstream file(map,std::ios::binary);
    file.read(reinterpret_cast<char*>(hdr),sizeof(hdr));
    check(bool(file),"map header");
    blocks=hdr[3]==584?2048:1024;
    passes=blocks==2048?1:hdr[4];
    log.open(path);
    check(bool(log),"pressure log");
    log<<std::setprecision(16)
       <<"start,cycles,both,request,active,kl,kd,query,store,al,ad,f,g,l2,dram\n";
  }
  pf::Step step(pf::Load load,double to_ack) {
    const auto begin=main.now;
    const auto n=load.active-pending-loading;
    const auto m=load.gathers, k=load.reads, spill=std::clamp(demand,0.,k);
    const auto q=loading?loading*query/preload:0.;
    const double w=2.*writing;
    const auto s=Coupled::step(load,to_ack);
    if (!log.is_open() || s.dt<=0) return s;
    const double f=1/scan_scale,g=1/main_scale;
    double both=0,a=0,b=0;
    if(load.computing){
      double l=(begin-grids[current].start)/grids[current].cycles;
      double r=(main.now-grids[current].start)/grids[current].cycles;
      int bin=std::clamp(int(l*bins+1.e-8),0,bins-1);
      a=m*rate[bin];
      b=a*prev.attention[current*bins+bin];
      // Match the original Inspector's full-CTA-wave convention.
      if(n==170 && r>l && k>0) {
        double span=double(blocks/170)/((blocks+169)/170)/passes;
        for(int j=0;j<passes;j++){
          double origin=double(j)/passes;
          both+=s.dt*std::max(0.,std::min(r,origin+span)-std::max(l,origin))/(r-l);
        }
      }
    }
    log<<now<<','<<s.dt<<','<<both<<','<<(load.computing?current:-1)<<','<<n
       <<','<<k<<','<<spill<<','<<q<<','<<w<<','<<a<<','<<b<<','<<f<<','<<g
       <<','<<load.l2<<','<<load.dram<<'\n';
    return s;
  }
};
'''


def build(path):
    stage(path)
    source=path/"project.cpp"
    text=once(source.read_text(),"struct Trial {",OBSERVER+"\nstruct Trial {")
    text=once(text,"Coupled service(previous,main_work,aux);",
              '''Observer service(previous,main_work,aux);
        if (pass==3) service.start(std::string(argv[8])+"-"+key+".csv",argv[2]);''')
    source.write_text(once(text,"argc==8","argc==9"))
    runner=once((ORIGIN/"project.py").read_text(),"*aux,\",\".join(options)",
                '''*aux,",".join(options),args.out.parent/f"{name}-{length}-{offset}"''')
    runner=once(runner,'HERE=Path(__file__).resolve().parent',
                'HERE=Path("experiments/level2-sm120/e5-projection/v11-contention").resolve()')
    (path/"driver.py").write_text(runner)


if __name__=="__main__":
    build(Path(sys.argv[1]))
