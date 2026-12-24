// Rate-matched two-client service test. L2 requests are independent 128-bit CG loads.
// The A reader is a cold/replay stream. It does not implement attention math.
#include "green.cu"
#include <cuda_profiler_api.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <set>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#define CALL(cmd) do{cudaError_t e_=(cmd); if(e_!=cudaSuccess)throw std::runtime_error(#cmd+std::string(": ")+cudaGetErrorString(e_));}while(0)

constexpr int threads=256;
constexpr u64 unit=threads*16*16;
struct Stamp { u64 first,last,cycles,sm,checksum; };
struct Task { int blocks,steps,unique,fan; u64 ns; };
__device__ __forceinline__ uint4 fetch(const uint4 *p){
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
  return v;
}
__global__ void setup(uint4* p, unsigned n) {
  for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
    unsigned v=i*2654435761u;
    p[i]=make_uint4(v^0x5ba33b29u, __brev(v), v*8191, __brev(i)^v);
  }
}
__global__ void wait_for(u64 usec_ns) {
  u64 end=timer()+usec_ns;
  while(timer()<end) __nanosleep(64);
}
__global__ void clear_l2(const uint4* p,unsigned n,unsigned* out) {
  unsigned x=0;
  for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
    x+=fetch(p+i).x;
  out[threadIdx.x+blockIdx.x*blockDim.x]=x;
}

template<bool Key>
__global__ __launch_bounds__(threads,4)
void drive(Task t,const uint4* p,Stamp* trace){
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;":"=r"(s));
  __syncthreads();
  u64 start=timer(), c0=clock64();
  unsigned x=0;
  // Eight CTA cohorts share a slot. Across fan/8 rounds all cohorts
  // rotate over the same compact working set. Each unit has fan reads.
  int width=t.blocks/8, rounds=t.fan/8;
  for(int j=0;j<t.steps;j++){
    if(t.ns) while(timer()<start+u64(j)*t.ns) {}
    int stripe;
    if(Key){
      int cycle=j/rounds;
      int idx=(blockIdx.x+17*j+3*(blockIdx.x/width))%width;
      stripe=(cycle*width+idx)*16;
    } else {
      stripe=(j*t.blocks+blockIdx.x)*t.unique;
    }
    // Repeated A reads hit recently fetched sectors. Avoid accidental
    // striding across an allocation boundary for small unique counts.
    #pragma unroll
    for(int h=0;h<16;h++){
      int q=Key?h:(h<t.unique?h:h%t.unique);
      uint4 v=fetch(p+u64(stripe+q)*threads+threadIdx.x);
      x+=(v.x^v.y)+(v.z^v.w);
    }
  }
  // Retire all loads before the final block stamp.
  __shared__ volatile unsigned sink[threads];
  sink[threadIdx.x]=x;
  __syncthreads();
  if(threadIdx.x==0)trace[blockIdx.x]={start,timer(),clock64()-c0,s,sink[0]};
}
struct Gpu {
  cudaDeviceProp prop{};
  cudaStream_t i{},a{},gate{};
  cudaEvent_t mark,ib,ie,ab,ae;
  void* pair[4]{};
  bool green=false;
  std::set<int> zones[2];
  uint4 *keys{}, *data{},*flush{};
  unsigned *junk{};
  Stamp *ti{}, *ta{};
  static constexpr unsigned sweep=(384u<<20)/16;
  Gpu(int cut){
    CALL(cudaGetDeviceProperties(&prop,0));CALL(cudaFree(nullptr));
    if(cut){
      int n[2]={};
      if(create_pair(cut,pair,n)!=0 || n[0]!=cut || n[0]+n[1]!=prop.multiProcessorCount)
        throw std::runtime_error("green allocation unavailable");
      green=true;i=(cudaStream_t)pair[0];a=(cudaStream_t)pair[2];
    } else {
      CALL(cudaStreamCreateWithFlags(&i,cudaStreamNonBlocking));
      CALL(cudaStreamCreateWithFlags(&a,cudaStreamNonBlocking));
    }
    CALL(cudaStreamCreateWithFlags(&gate,cudaStreamNonBlocking));
    for(auto e:{&mark,&ib,&ie,&ab,&ae})CALL(cudaEventCreate(e));
    for(int k=0;k<2;k++){
      std::vector<u64> host(4*prop.multiProcessorCount*4);
      u64 *arr=nullptr;CALL(cudaMalloc(&arr,host.size()*sizeof(u64)));
      for(int q=0;q<3;q++){
        CALL(cudaError_t(probe(k?a:i,arr,host.size()/4,120000)));
        CALL(cudaDeviceSynchronize());
        CALL(cudaMemcpy(host.data(),arr,host.size()*8,cudaMemcpyDeviceToHost));
        for(size_t j=0;j<host.size();j+=4) zones[k].insert(host[j]);
      }
      CALL(cudaFree(arr));
    }
    std::set<int> both=zones[0];both.insert(zones[1].begin(),zones[1].end());
    if(int(zones[0].size())!=(cut?cut:prop.multiProcessorCount) ||
       int(zones[1].size())!=prop.multiProcessorCount-cut ||
       int(both.size())!=prop.multiProcessorCount) throw std::runtime_error("bad stream zones");
    std::cout<<"device,"<<prop.name<<','<<prop.multiProcessorCount<<','<<prop.l2CacheSize;
    for(auto &mask:zones){std::cout<<',';for(auto sm:mask)std::cout<<sm<<' ';}
    std::cout<<std::endl;
  }
  static u64 storage(Task t,bool key){
    return key?u64(t.blocks)*t.steps*unit/t.fan:u64(t.blocks)*t.steps*unit*t.unique/16;
  }
  void alloc(uint4 **p,u64 bytes){
    if(bytes>(u64(8)<<30))throw std::runtime_error("allocation bound");
    CALL(cudaMalloc(p,bytes));
    setup<<<2048,256>>>(*p,bytes/16);
  }
  void init(){
    alloc(&keys,u64(512)<<20);alloc(&data,u64(3)<<30);alloc(&flush,sweep*16);
    CALL(cudaMalloc(&junk,2048*256*4));
    CALL(cudaMalloc(&ti,2048*sizeof(Stamp))); CALL(cudaMalloc(&ta,2048*sizeof(Stamp)));
    CALL(cudaDeviceSynchronize());
  }
  u64 elapsed(cudaEvent_t e){
    float ms;
    CALL(cudaEventElapsedTime(&ms,mark,e));
    return llround(ms*1e6);
  }
  void stats(int k,int n){
    if(!n){std::cout<<",0,0,0,0,0,0";return;}
    std::vector<Stamp> records(n);
    CALL(cudaMemcpy(records.data(),k?ta:ti,n*sizeof(Stamp),cudaMemcpyDeviceToHost));
    std::set<int> sms;
    u64 first=~0ull,end=0,late=0,sum=0;
    double mhz=0;
    for(auto s:records){
      if(!zones[k].count(s.sm) || s.last<=s.first) throw std::runtime_error("invalid SM or time");
      sms.insert(s.sm);
      first=std::min(first,s.first);late=std::max(late,s.first);end=std::max(end,s.last);
      mhz+=1000.*s.cycles/(s.last-s.first);
      sum+=s.checksum;
    }
    std::cout<<','<<first<<','<<end<<','<<late-first<<','<<sms.size()<<','<<mhz/n<<','<<sum;
  }
  void run(const std::string &id,int rep,const std::string &mode,long long lag,Task x,Task y,bool profile){
    if(!x.blocks || x.blocks%8 || !x.fan || x.fan%8 || x.steps%(x.fan/8) ||
       !y.blocks || x.blocks>2048 || y.blocks>2048 || y.unique<1 || y.unique>16 ||
       storage(x,true)>(512ull<<20) || storage(y,false)>(3ull<<30))
       throw std::runtime_error("invalid grid geometry");
    bool ii=mode!="A",aa=mode!="I";
    clear_l2<<<2048,256,0,gate>>>(flush,sweep,junk);
    CALL(cudaStreamSynchronize(gate));
    if(profile && rep>=0) CALL(cudaProfilerStart());
    wait_for<<<1,1,0,gate>>>(250000);
    CALL(cudaEventRecord(mark,gate));
    CALL(cudaStreamWaitEvent(i,mark,0));CALL(cudaStreamWaitEvent(a,mark,0));
    auto I=[&](){
      if(lag<0)wait_for<<<1,1,0,i>>>(-lag);
      CALL(cudaEventRecord(ib,i));
      drive<true><<<x.blocks,threads,0,i>>>(x,keys,ti);
      CALL(cudaEventRecord(ie,i));
    };
    auto A=[&](){
      if(lag>0)wait_for<<<1,1,0,a>>>(lag);
      CALL(cudaEventRecord(ab,a));
      drive<false><<<y.blocks,threads,0,a>>>(y,data,ta);
      CALL(cudaEventRecord(ae,a));
    };
    if(mode=="AI" || lag<0){
      A();if(mode=="AI")CALL(cudaStreamWaitEvent(i,ae,0));I();
    }else{
      if(ii)I();
      if(mode=="IA")CALL(cudaStreamWaitEvent(a,ie,0));
      if(aa)A();
    }
    CALL(cudaDeviceSynchronize());
    if(profile && rep>=0) CALL(cudaProfilerStop());
    std::cout<<id<<','<<rep<<','<<mode<<','<<lag
             <<','<<(ii?elapsed(ib):0)<<','<<(ii?elapsed(ie):0)
             <<','<<(aa?elapsed(ab):0)<<','<<(aa?elapsed(ae):0);
    stats(0,ii?x.blocks:0);stats(1,aa?y.blocks:0);std::cout<<std::endl;
  }
};
int main(int argc,char **argv){
  try{
    if(argc!=4)throw std::runtime_error("cut mode schedule");
    Gpu d(std::stoi(argv[1]));
    if(std::string(argv[2])=="check")return 0;
    d.init();
    std::ifstream input(argv[3]);
    if(!input)throw std::runtime_error("missing schedule");
    std::string id,op; int rep;long long lag;Task x{},y{};
    while(input>>id>>rep>>op>>lag>>x.blocks>>x.steps>>x.fan>>x.ns
               >>y.blocks>>y.steps>>y.unique>>y.ns)
      d.run(id,rep,op,lag,x,y,std::string(argv[2])=="profile");
    if(!input.eof())throw std::runtime_error("bad schedule");
  }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
