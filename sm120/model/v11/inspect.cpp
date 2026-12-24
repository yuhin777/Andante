// Post-freeze audit of the nominal replay. Counterfactuals hold selected
// fractions fixed. Their timing never feeds the predictor or its calibration.
#include "feedback.hpp"
#include <sstream>
#include <iostream>
using namespace andante::v11;

struct Inspector : Coupled {
  std::ostream &log;
  int blocks,passes;
  double both=0;
  Inspector(const Feedback &p,const MainTemplate &m,Footprint aux,std::ostream &out,
            int ctas,int launches) : Coupled(p,m,aux),log(out),blocks(ctas),passes(launches) {}
  pf::Step step(pf::Load load,double to_ack) {
    double start=main.now,sl=scan_l2,sd=scan_dram,ml=main_l2,md=main_dram;
    auto s=Coupled::step(load,to_ack);
    if (!load.computing || s.dt<1.e-6 || load.active-pending-loading!=load.sms) return s;
    // Exclude the final partial CTA wave of each launch from full occupancy.
    double a=(start-grids[current].start)/grids[current].cycles;
    double b=(main.now-grids[current].start)/grids[current].cycles;
    double complete=0;
    for (int pass=0;pass<passes;pass++) {
      double begin=double(pass)/passes;
      double end=begin+double(blocks/load.sms)/((blocks+load.sms-1)/load.sms)/passes;
      complete+=std::max(0.,std::min(b,end)-std::max(a,begin));
    }
    double common=s.dt*complete/(b-a);
    both+=common;
    log<<std::setprecision(16)<<now<<','<<s.dt<<','<<common<<','<<current<<','
       <<a<<','<<b<<','<<load.active-pending-loading<<','<<(scan_l2-sl)/s.dt<<','
       <<(scan_dram-sd)/s.dt<<','<<(main_l2-ml)/s.dt<<','<<(main_dram-md)/s.dt<<','
       <<1/scan_scale<<','<<1/main_scale<<'\n';
    return s;
  }
};

int main(int argc,char **argv) {
  try {
    check(argc==8 && std::string(argv[1])=="prefill","usage: prefill map rd wr wb cold csv");
    std::ostringstream data,history;
    data<<std::cin.rdbuf();
    std::istringstream header(data.str());
    int version=0,sms=0,batch=0;
    check(bool(header>>version>>sms>>batch) && version==10 && sms==170 && batch>=1 && batch<=8,
          "unexpected study shape");
    Config c;
    c.stride=256;
    Layout layout(c);
    MainTemplate m(layout,argv[2],sms,false);
    Footprint aux{std::stod(argv[3]),std::stod(argv[4]),std::stod(argv[5]),std::stod(argv[6])};
    u32 geometry[8]{};
    std::ifstream file(argv[2],std::ios::binary);
    file.read(reinterpret_cast<char*>(geometry),sizeof(geometry));
    int blocks=geometry[3]==584?2048:1024;
    int launches=blocks==2048?1:geometry[4];
    std::ofstream log(argv[7]);
    check(bool(log),"no trace output");
    log<<"start_cycle,duration,full_both_cycles,request,begin,end,indexers,"
         "scan_l2_B_cycle,scan_dram_B_cycle,main_l2_B_cycle,main_dram_B_cycle,f,g\n";
    for (std::string scenario:{"base","fixed_half","k_cold","main_cold","cold"}) {
      Feedback current(batch);
      for (int pass=0;pass<=3;pass++) {
        std::ostringstream out,discard;
        bool save=scenario=="base" && pass==3;
        std::ostream &target=save?static_cast<std::ostream&>(log):static_cast<std::ostream&>(discard);
        Inspector service(current,m,aux,target,blocks,launches);
        std::istringstream in(data.str());
        pf::run(in,out,service);
        if (pass==3 || scenario=="cold") {
          auto raw=out.str();
          if (save) std::cout<<raw.substr(0,raw.rfind('}'))<<",\"both\":"<<std::setprecision(16)
                             <<service.both;
          std::cout<<",\""<<scenario<<"_cycles\":"<<service.now;
          break;
        }
        Feedback next(batch);
        replay(service,layout,m,aux,next,false,false);
        if (scenario=="fixed_half" || scenario=="k_cold")
          std::fill(next.key.begin(),next.key.end(),scenario=="fixed_half"?.5:1.);
        if (scenario=="main_cold")
          std::fill(next.attention.begin(),next.attention.end(),1.);
        current=std::move(next);
      }
    }
    std::cout<<"}\n";
  } catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
  }
}
