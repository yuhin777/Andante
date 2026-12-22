// Only the host protocol changes relative to the V8 ordered-address kernel.
// Idle serial partners wait on a device timer. Check disjointness for every trial.
    static uint4* reset=nullptr;
    static unsigned* sink=nullptr;
    if (!reset) {
      CHECK(cudaMalloc(&reset, sms*cold));
      CHECK(cudaMalloc(&sink, 1024*threads*sizeof(unsigned)));
      init<<<1024,threads>>>(reset);
    }
    for (int warm : {0,1}) {
      e.name = e.name.substr(0,e.name.find('.')) + (warm ? ".warm" : ".cold");
      std::array<int,5> modes{0,1,2,3,4};
#ifdef PROFILE
      reps=2;
#endif
      for (int j=0;j<reps;++j) {
        std::shuffle(modes.begin(),modes.end(),rng);
        for (int choice : modes) {
          displace<<<1024,threads>>>(reset,sink);
          if (warm) e.launch(2,0,0,-10);
          CHECK(cudaDeviceSynchronize());
          int m=std::min(3,choice+1);
          int lag=choice==3?3000000:choice==4?-3000000:0;
#ifdef PROFILE
          CHECK(cudaProfilerStart());
#endif
          auto v=e.launch(m,lag,0,j);
#ifdef PROFILE
          CHECK(cudaProfilerStop());
#endif
          if (lag>0) check(v[0].finish < v[1].first,"I-first contamination");
          if (lag<0) check(v[1].finish < v[0].first,"A-first contamination");
        }
      }
    }
    fflush(stdout);
