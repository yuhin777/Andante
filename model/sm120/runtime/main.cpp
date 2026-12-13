#include "prefill.hpp"

#include <exception>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2 || std::string_view(argv[1]) != "prefill") {
    std::cerr << "usage: sm120-engine prefill < tile-record.txt\n";
    return 2;
  }
  try {
    andante::sm120::prefill::run(std::cin, std::cout);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
