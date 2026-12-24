// Timing-only K-sector reuse probe. No profiler or external headers.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#define CHECK(call) do{auto e=(call);if(e!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__, cudaGetErrorString(e)); exit(2);}}while(0)
void require(bool ok,const char *why){if(!ok){fprintf(stderr,"%s\n",why);exit(3);}}
using U=unsigned;
using Tick=unsigned long long;
constexpr U chains=32, reserve=65536, period=10240;
struct Sector {U word[8];};
struct Trace {Tick first,last,end,busy,span,slip; U sm,late,node;};

__device__ __forceinline__ Tick ns(){
  Tick t;
  asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");
  return t;
}
__device__ __forceinline__ Tick clk(){
  Tick t;
  asm volatile("mov.u64 %0, %%clock64;":"=l"(t)::"memory");
  return t;
}
// Force the final dependent load to resolve before timestamping.
__device__ __forceinline__ Tick finish(U node){
  Tick t;
  asm volatile("{ .reg .pred bad; setp.eq.u32 bad,%1,0xffffffff; @bad trap; mov.u64 %0, %%clock64; }"
                :"=l"(t):"r"(node):"memory");
  return t;
}
__global__ void fill(Sector *a,U count){
  for(U i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x){
    U v=(i^0x102345u)*2654435761u;
    for(int j=0;j<8;++j){v=(v^(v>>13))*16807u+j;a[i].word[j]=v;}
  }
}
__global__ void link_ring(Sector *a,U n,U stride,const U *next){
  for(U i=blockIdx.x*blockDim.x+threadIdx.x;i<2*n;i+=gridDim.x*blockDim.x){
    U b=(i/n)*stride,j=i%n,g=j/34,k=j%34;
    U dest=k==15?32:k==32?16:k==31?33:k+1;
    U z=k==33?(next[g/chains]*chains+g%chains)*34:g*34+dest;
    a[b+j].word[0]=b+z;
  }
}
__global__ void displace(const Sector *a,U n){
  __shared__ volatile U sink[256];
  U sum=0;
  for(U j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x){
    U x;
    asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(x):"l"(a+j):"memory");
    sum+=x;
  }
  sink[threadIdx.x]=sum;
}
// Pairs at a specified global time difference. The two unpaced passes
// instead have a grid barrier and use the same 32 SMs.
__global__ void walk(const Sector *a,U halves,U stride,U gate,U lag,bool distinct,
                     Tick *epoch,Trace *out){
  auto grid=cooperative_groups::this_grid();
  grid.sync();
  if(!blockIdx.x&&!threadIdx.x)*epoch=ns()+30000;
  grid.sync();
  const Tick origin=*epoch;
  for(U stage=0;stage<(gate?1u:2u);++stage){
    if(stage)grid.sync();
    if(threadIdx.x)continue;
    U c=blockIdx.x%chains;
    U cohort=gate?blockIdx.x/chains:stage;
    U node=c*34+((distinct&&cohort)?stride:0);
    Tick target=origin+(cohort?lag:0),first=0,last=0,busy=0,slip=0,begin=0;
    U late=0;
    for(U h=0;h<halves;h++){
      Tick t;
      do{t=ns();}while(t<target);
      if(!h){first=t;begin=clk();}
      last=t;
      if(gate){late+=(t-target>=gate);slip+=t-target;}
      Tick start=clk();
      #pragma unroll
      for(int j=0;j<17;j++){
        U addr;
        asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(addr):"l"(a+node):"memory");
        node=addr;
      }
      busy+=finish(node)-start;
      target+=gate;
    }
    Tick span=clk()-begin;
    Tick end=ns();
    U sm;
    asm volatile("mov.u32 %0, %%smid;":"=r"(sm));
    out[c+cohort*chains]={first-origin,last-origin,end-origin,busy,span,slip,sm,late,node};
  }
}

struct Job { U scale,shift; bool scrambled,distinct; };
int main(int argc,char **argv){
  require(argc==5,"cache device expected-name repeats quick");
  int dev=std::stoi(argv[1]),reps=std::stoi(argv[3]),quick=std::stoi(argv[4]);
  CHECK(cudaSetDevice(dev));
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop,dev));
  require(std::string(prop.name).find(argv[2])!=std::string::npos,"device mismatch");
  CHECK(cudaFuncSetAttribute(walk,cudaFuncAttributeMaxDynamicSharedMemorySize,reserve));
  int resident;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,walk,32,reserve));
  require(prop.cooperativeLaunch&&resident==1&&prop.multiProcessorCount>=64,"need 64 disjoint SMs");
  U cap=prop.l2CacheSize;
  require(cap>=16u<<20 && cap<=256u<<20,"L2 size out of range");
  U stride=cap/32*3,flush=cap/32*6,total=2*stride+flush;
  int driver=0,runtime=0;
  CHECK(cudaDriverGetVersion(&driver));
  CHECK(cudaRuntimeGetVersion(&runtime));
  fprintf(stderr,"name=%s sms=%d l2=%u resident=%d driver=%d runtime=%d\n",prop.name,
          prop.multiProcessorCount,cap,resident,driver,runtime);
  Sector *data; U *mapping; Tick *epoch; Trace *results;
  CHECK(cudaMalloc(&data,size_t(total)*32));
  CHECK(cudaMalloc(&mapping,stride/(chains*34)*sizeof(U)));
  CHECK(cudaMalloc(&epoch,sizeof(Tick)));
  CHECK(cudaMalloc(&results,2*chains*sizeof(Trace)));
  fill<<<1024,256>>>(data,total);
  for(int i=0;i<20;i++)displace<<<1024,256>>>(data+2*stride,flush);
  CHECK(cudaDeviceSynchronize());
  std::vector<Job> jobs;
  for(U scale:{32u,48u,56u,60u,63u,64u,65u,68u,72u,80u,96u,128u}){
    if(quick&&scale!=48&&scale!=80)continue;
    for(U shift:{0u,1u,24u,40u})for(bool distinct:{false,true})
      jobs.push_back({scale,shift,false,distinct});
    for(bool scrambled:{false,true})jobs.push_back({scale,99,scrambled,false});
  }
  // Unpaced jobs use sentinel 99 instead of a time offset.
  std::mt19937 rng(122407);
  puts("index,rep,scale,l2_bytes,groups_per_chain,order,control,lag_32,gate_ns,cohort,chain,sm,first_ns,last_ns,end_ns,busy_cycles,span_cycles,slip_ns,late,node");
  U idx=0;
  for(int rep=0;rep<reps;++rep){
    std::shuffle(jobs.begin(),jobs.end(),rng);
    for(auto job:jobs){
      U groups=U((Tick(cap)*job.scale+64*chains*1088/2)/(64*chains*1088));
      U sectors=groups*chains*34;
      require(sectors<=stride,"pool overflow");
      std::vector<U> order(groups),next(groups);
      std::iota(order.begin(),order.end(),0u);
      if(job.scrambled){
        std::mt19937 gen(3271+job.scale);
        std::shuffle(order.begin()+1,order.end(),gen);
      }
      for(U i=0;i<groups;i++)next[order[i]]=order[(i+1)%groups];
      CHECK(cudaMemcpy(mapping,next.data(),groups*sizeof(U),cudaMemcpyHostToDevice));
      link_ring<<<1024,256>>>(data,sectors,stride,mapping);
      displace<<<1024,256>>>(data+2*stride,flush);
      U halves=groups*2,gate=job.shift==99?0:period;
      Tick delay=Tick(halves)*gate*job.shift/32;
      require(delay<=0xffffffffu,"lag overflow");
      U lag=U(delay),blocks=gate?2*chains:chains;
      void *args[]={&data,&halves,&stride,&gate,&lag,&job.distinct,&epoch,&results};
      CHECK(cudaLaunchCooperativeKernel((void*)walk,blocks,32,args,reserve));
      std::array<Trace,2*chains> raw;
      CHECK(cudaMemcpy(raw.data(),results,sizeof(raw),cudaMemcpyDeviceToHost));
      std::vector<U> used;
      for(U i=0;i<raw.size();++i){
        auto &r=raw[i];
        U c=i%chains,cohort=i/chains;
        require(r.first<r.last&&r.last<=r.end&&r.busy&&r.busy<=r.span,"clock order");
        require(r.node==c*34+((job.distinct&&cohort)?stride:0),"chain failed to close");
        if(i<blocks)used.push_back(r.sm);
        else require(r.sm==raw[c].sm,"SM migrated");
        printf("%u,%d,%u,%u,%u,%s,%s,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u\n",
               idx,rep,job.scale,cap,groups,job.scrambled?"permuted":"linear",
               gate?(job.distinct?"private":"shared"):"immediate",gate?job.shift:0,gate,
               cohort,c,r.sm,r.first,r.last,r.end,r.busy,r.span,r.slip,r.late,r.node);
      }
      std::sort(used.begin(),used.end());
      require(std::adjacent_find(used.begin(),used.end())==used.end(),"placement mismatch");
      ++idx;fflush(stdout);
    }
  }
  CHECK(cudaFree(data));CHECK(cudaFree(mapping));CHECK(cudaFree(results));CHECK(cudaFree(epoch));
}
