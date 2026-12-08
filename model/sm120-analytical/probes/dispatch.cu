// Device-side graph intervals for a fixed CTA body, separate from the operator.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#define CHECK(call) do { auto rc=(call); if(rc!=cudaSuccess) { \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(rc));exit(2);}} while(0)
using U=unsigned;
using Tick=unsigned long long;
constexpr U sm=170, replay=32;

__global__ void mark(U* p) {
    if (!threadIdx.x) p[blockIdx.x]=blockIdx.x+1;
}
__global__ void ratio(Tick* out) {
    Tick a,t,begin=clock64();
    asm volatile("mov.u64 %0,%%globaltimer;":"=l"(a));
    do { asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t)); } while(t-a<300000);
    out[0]=clock64()-begin;
    out[1]=t-a;
}

void run(cudaStream_t s,U* p,Tick* device,int threads,int blocks) {
    std::vector<U> result(blocks);
    cudaGraph_t g;
    cudaGraphExec_t exe;
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    CHECK(cudaMemset(p,0,blocks*4));
    CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
    for(int k=0;k<replay;k++) mark<<<blocks,threads,0,s>>>(p);
    CHECK(cudaStreamEndCapture(s,&g));
    CHECK(cudaGraphInstantiate(&exe,g,0));
    for(int rep=-3;rep<13;rep++) {
        Tick h[2];
        ratio<<<1,1,0,s>>>(device);
        CHECK(cudaEventRecord(a,s));
        CHECK(cudaGraphLaunch(exe,s));
        CHECK(cudaEventRecord(b,s));
        CHECK(cudaEventSynchronize(b));
        CHECK(cudaMemcpy(h,device,16,cudaMemcpyDeviceToHost));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,a,b));
        if(rep>=0) printf("%d,%d,%d,%.7f,%.5f\n",threads,blocks,rep,ms*1000./replay,double(h[0])*1000/h[1]);
    }
    CHECK(cudaMemcpy(result.data(),p,4*blocks,cudaMemcpyDeviceToHost));
    for(int j=0;j<blocks;j++) if(result[j]!=j+1) exit(4);
    CHECK(cudaGraphExecDestroy(exe));
    CHECK(cudaGraphDestroy(g));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
}
int main(){
    cudaDeviceProp d{};
    CHECK(cudaGetDeviceProperties(&d,0));
    if(strcmp(d.name,"NVIDIA GeForce RTX 5090") || d.multiProcessorCount!=sm) return 3;
    U *p; Tick *t;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaMalloc(&p,sm*256*4));
    CHECK(cudaMalloc(&t,16));
    puts("threads,blocks,rep,microseconds,mhz");
    for(int threads:{32,128,384,1024}) for(int blocks:{1,85,170,680,5440,43520})
        run(stream,p,t,threads,blocks);
    fprintf(stderr,"PASS %s uniform CTA stores\n",d.name);
}
