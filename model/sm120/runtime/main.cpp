#include "engine.hpp"
#include "lowered.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: sm120-engine <run|occupancy> <lowered.txt>\n";
    return 2;
  }

  const std::string cmd = argv[1];
  const std::string path = argv[2];
  if (cmd != "run" && cmd != "occupancy") {
    std::cerr << "unknown subcommand '" << cmd << "': expected run or occupancy\n";
    return 2;
  }

  andante::sm120::LoweredPlan plan;
  std::string err;
  if (!andante::sm120::parse_lowered_file(path, plan, err)) {
    std::cerr << err << '\n';
    return 2;
  }

  if (cmd == "occupancy") {
    std::cout << andante::sm120::format_occupancy_json(plan) << '\n';
    return 0;
  }

  andante::sm120::EngineOutput output;
  if (!andante::sm120::run_engine(plan, output, err)) {
    std::cerr << err << '\n';
    return 2;
  }

  std::cout << andante::sm120::format_run_json(output) << '\n';
  return 0;
}
