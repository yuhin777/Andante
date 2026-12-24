#pragma once
#include <algorithm>
#include <utility>

// All arguments are fractions of the residual port rates after stores.
// The two clients each keep their solo service floor. A collision is a
// simultaneous offer on the same link, not the sum across the hierarchy.
struct Coincidence {
  static double exposure(double x, double y, double a, double b, int port=0) {
    const double i=1/std::max({1.,x,y}), j=1/std::max({1.,a,b});
    const double l2=(x*i)*(a*j), dram=(y*i)*(b*j);
    return port==1 ? l2 : port==2 ? dram : std::max(l2,dram);
  }
  static std::pair<double,double> bound(std::pair<double,double> grant,
        double x,double y,double a,double b,double strength,int port=0) {
    if(strength==0) return grant;
    const double time=1+strength*exposure(x,y,a,b,port);
    return {std::min(grant.first,1/(time*std::max({1.,x,y}))),
            std::min(grant.second,1/(time*std::max({1.,a,b})))};
  }
};
