// Isolated build using the original heap, preparation boundary and trace replay.
#include <utility>
#include "sm120/model/v11/feedback.hpp"
#include <sstream>
#include <iostream>
#include <iomanip>

using namespace andante::v11;

struct Trial {
  const char *name;
  double cross=0, stalled=0, extra=0, min_key=0;
  int port=0;
};

int main(int argc,char **argv) {
  try {
    check(argc==8 && std::string(argv[1])=="prefill","prefill map rd wr wb cold scenarios");
    std::ostringstream input;
    input<<std::cin.rdbuf();
    std::istringstream header(input.str());
    int version,sms,batch;
    check(bool(header>>version>>sms>>batch)&&version==10&&sms==170&&batch==8,"scope");
    Config config;
    config.stride=256;
    Layout map(config);
    MainTemplate main_work(map,argv[2],sms,false);
    Footprint aux{std::stod(argv[3]),std::stod(argv[4]),std::stod(argv[5]),std::stod(argv[6])};
    const Trial settings[]={
      {"base"},{"ports",.5},{"l2_only",.5,0,0,0,1},{"dram_only",.5,0,0,0,2},
      {"strong",1},{"loss10",0,.10},{"loss15",0,.15},{"loss30",0,.30},
      {"i15",0,0},{"a15",0,0},{"traffic",.5,0,.05,.05},
      {"adverse",0,.15,.05,.05}
    };
    std::string request=std::string(",")+argv[7]+",";
    std::ostringstream payload;
    payload<<std::setprecision(15);
    for(auto t:settings) {
      std::string key=t.name;
      if(key!="base" && request.find(","+key+",")==std::string::npos) continue;
      Feedback previous(batch);
      double last=0;
      for (int pass=0;pass<=3;pass++) {
        Coupled service(previous,main_work,aux);
        service.cross=t.cross; service.port=t.port;
        service.stalled=t.stalled;
        service.slow_i=key=="i15"?.15:0;
        service.slow_a=key=="a15"?.15:0;
        service.dram_boost=t.extra;
        std::istringstream in(input.str());
        std::ostringstream out;
        pf::run(in,out,service);
        if(pass==3) {
          if(key=="base") {
            const auto text=out.str();
            payload<<text.substr(0,text.rfind('}'));
          }
          payload<<",\""<<key<<"_cycles\":"<<service.now
                 <<",\""<<key<<"_mixed\":"<<service.common_cycles
                 <<",\""<<key<<"_dram\":"<<service.scan_dram+service.main_dram+service.stores
                 <<",\""<<key<<"_l2\":"<<service.scan_l2+service.main_l2+service.stores
                 <<",\""<<key<<"_di\":"<<service.scan_joint
                 <<",\""<<key<<"_da\":"<<service.main_joint
                 <<",\""<<key<<"_iterate\":"<<std::abs(service.now/last-1);
          continue;
        }
        Feedback next(batch);
        replay(service,map,main_work,aux,next,false,false);
        for(auto &k:next.key) k=std::max(k,t.min_key);
        last=service.now;
        previous=std::move(next);
      }
    }
    std::cout<<payload.str()<<"}\n";
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
