#include "../model/runtime/prefill.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
std::string schedule(const std::string& record) {
  std::istringstream in(record);
  std::ostringstream out;
  andante::sm120::prefill::run(in, out);
  return out.str();
}

void reject(const std::string& record) {
  try {
    schedule(record);
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("accepted invalid record " + record);
}

void check(const std::string& result, const std::string& field, int expected) {
  const auto key = "\"" + field + "\":";
  const auto pos = result.find(key);
  if (pos == std::string::npos || std::stod(result.substr(pos + key.size())) != expected)
    throw std::runtime_error("unexpected " + field + " in " + result);
}
}  // namespace

int main() {
  try {
    // Preparation ends at 2. The scan runs at half speed for 8 wall cycles.
    // Retirement and the request join add 2 and 3, then four two-cycle CTA waves run.
    const std::string input = "4 4 1 1 8 2 1 0 1 2 10 10 1 1 1 2 20 4 3\n4 2 80 0\n";
    const auto cold = schedule(input);
    check(cold, "first_consume", 15);
    check(cold, "cycles", 23);
    check(cold, "completed_rows", 8);
    check(cold, "joins", 1);
    check(cold, "pressure_cycles", 4);
    check(cold, "scan_cycles", 8);

    // One SM must retire both tiles before joining. The request cannot recycle
    // until all eight consumers finish. Each population costs 6 + 3 + 8 cycles.
    const auto steady = schedule("4 1 1 2 4 1 0 1 2 1 10 10 1 1 2 0 0 1 3\n"
                                 "2 1 0 0\n2 1 0 0\n");
    check(steady, "start_cycle", 17);
    check(steady, "cycles", 34);
    check(steady, "completed_rows", 16);
    check(steady, "joins", 3);
    check(steady, "reused", 4);
    check(steady, "concurrent_cycles", 0);

    // These three records each have a complete header for the indicated version.
    reject("1 4 1 1 8 2 1 0 1 2 10 10 1\n4 2 80 0\n");
    reject("2 4 1 1 8 2 1 0 1 2 10 10 1 1 1\n4 2 80 0\n");
    reject("3 4 1 1 8 2 1 0 1 2 10 10 1 1 1 2 20 4\n4 2 80 0\n");
    reject("5" + input.substr(1));
    reject(input + "extra");
    reject(input.substr(0, input.find('\n')));
    reject("4 4 1 1 8 2 1 0 1 2 10 10 1 1 1 2 20 4 0\n4 2 80 0\n");
    std::cout << "all SM120 prefill runtime tests passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
