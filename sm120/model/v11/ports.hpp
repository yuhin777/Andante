#pragma once
#include <algorithm>
#include <utility>

namespace andante::v11 {

// Offers are fractions of the two link rates remaining after ID stores.
// Bound each client's collision exposure by its independently attainable
// progress. Only simultaneous requests on the same link contribute.
constexpr double port_strength = 0.5;

inline std::pair<double, double> ports(std::pair<double, double> hard,
                                       double x, double y, double a, double b) {
  const double index = std::max({1., x, y});
  const double main = std::max({1., a, b});
  const double i = 1 / index, j = 1 / main;
  const double collision = std::max((x * i) * (a * j), (y * i) * (b * j));
  if (collision == 0) return hard;
  const double scale = 1 + port_strength * collision;
  return {std::min(hard.first, 1 / (scale * index)),
          std::min(hard.second, 1 / (scale * main))};
}

}  // namespace andante::v11
