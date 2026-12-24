// Test oracle only. Compile against the original, hash-checked staged headers.
// The old projection CSV kept client waits but omitted per-request timestamps.
#include "sm120/model/v11/feedback.hpp"
#include <iostream>
#include <sstream>

using namespace andante::v11;

int main(int argc, char **argv) {
  try {
    check(argc == 7 && std::string(argv[1]) == "prefill", "prefill map read write wb cold");
    Config config;
    config.stride = 256;
    Layout layout(config);
    MainTemplate main_work(layout, argv[2], 170, false);
    Footprint aux{std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]), std::stod(argv[6])};
    std::ostringstream buffer;
    buffer << std::cin.rdbuf();
    Feedback prior(8);
    for (int pass = 0; pass <= 3; ++pass) {
      Coupled work(prior, main_work, aux);
      work.cross = .5;
      std::istringstream input(buffer.str());
      std::ostringstream result;
      pf::run(input, result, work);
      if (pass == 3) {
        const auto out = result.str();
        std::cout << out.substr(0, out.rfind('}')) << ",\"mixed_cycles\":"
                  << std::setprecision(16) << work.common_cycles << "}\n";
        return 0;
      }
      Feedback next(8);
      replay(work, layout, main_work, aux, next, false, false);
      prior = std::move(next);
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
