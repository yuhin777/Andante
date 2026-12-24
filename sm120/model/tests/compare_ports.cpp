// Evaluate the production grants on the archived device conditions.
#include "sm120/model/v11/ports.hpp"
#include "sm120/model/runtime/prefill.hpp"
#include <iostream>

int main() {
    using Grid = andante::sm120::prefill::GridService;
    double x, y, a, b;
    int ni, na;
    std::cout << std::setprecision(17);
    while (std::cin >> x >> y >> a >> b >> ni >> na) {
        auto hard = Grid::grants(x, y, a, b, 0, ni, na);
        auto now = andante::v11::ports(hard, x, y, a, b);
        std::cout << hard.first << ' ' << hard.second << ' '
                  << now.first << ' ' << now.second << '\n';
    }
    return std::cin.eof() ? 0 : 1;
}
