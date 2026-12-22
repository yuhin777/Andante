// Replay two solo services with a prescribed release separation.
// Use the runtime arbiter and advance to each release or completion.
#include "sm120/model/runtime/prefill.hpp"

#include <array>
#include <iostream>

using andante::sm120::prefill::GridService;
using andante::sm120::prefill::require;
int main() {
  double ti, ta, lag, x, y, a, b;
  int ni, na;
  std::cout << std::setprecision(17);
  while (std::cin >> ti >> ta >> lag >> x >> y >> a >> b >> ni >> na) {
    require(ti > 0 && ta > 0 && ni >= 0 && na >= 0);
    for (double rate : {x, y, a, b}) require(rate >= 0 && rate <= 1);
    std::array<double, 2> start{std::max(0., -lag), std::max(0., lag)};
    std::array<double, 2> left{ti, ta}, end{};
    double now = 0;
    while (left[0] || left[1]) {
      const bool i = now >= start[0] && left[0], m = now >= start[1] && left[1];
      auto [f, g] = GridService::grants(i ? x : 0, i ? y : 0, m ? a : 0, m ? b : 0, 0, ni, na);
      std::array<double, 2> rate{i ? f : 0, m ? g : 0};
      require(x * rate[0] + a * rate[1] <= 1 + 1e-9 && y * rate[0] + b * rate[1] <= 1 + 1e-9);
      double dt = INFINITY;
      for (int j : {0, 1}) {
        if (rate[j]) dt = std::min(dt, left[j] / rate[j]);
        if (start[j] > now) dt = std::min(dt, start[j] - now);
      }
      require(dt > 0 && std::isfinite(dt));
      for (int j : {0, 1}) {
        if (!rate[j]) continue;
        if (left[j] / rate[j] <= dt) {
          left[j] = 0;
          end[j] = now + dt;
        } else {
          left[j] -= rate[j] * dt;
          require(left[j] > 0);
        }
      }
      now += dt;
    }
    std::cout << end[0] - start[0] << ' ' << end[1] - start[1] << ' ' << now << '\n';
  }
  return !std::cin.eof();
}
