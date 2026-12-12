#include "engine.hpp"
#include "lowered.hpp"
#include "prefill.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "prefill") {
    try {
      andante::sm120::prefill::run(std::cin, std::cout);
      return 0;
    } catch (const std::exception& e) {
      std::cerr << e.what() << '\n';
      return 2;
    }
  }
  if (argc < 3) {
    std::cerr << "usage: sm120-engine <run|occupancy> <lowered.txt> [--arrays-dir <dir>]\n"
              << "       sm120-engine prefill < tile-record.txt\n";
    return 2;
  }

  const std::string cmd = argv[1];
  if (cmd != "run" && cmd != "occupancy") {
    std::cerr << "unknown subcommand '" << cmd << "': expected run or occupancy\n";
    return 2;
  }

  bool has_path = false;
  std::string path;
  bool has_arrays_dir = false;
  std::string arrays_dir;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--arrays-dir") {
      if (has_arrays_dir) {
        std::cerr << "duplicate --arrays-dir flag\n";
        return 2;
      }
      if (i + 1 >= argc) {
        std::cerr << "--arrays-dir requires a directory argument\n";
        return 2;
      }
      arrays_dir = argv[++i];
      if (arrays_dir.empty()) {
        std::cerr << "--arrays-dir requires a non-empty directory argument\n";
        return 2;
      }
      has_arrays_dir = true;
    } else if (!arg.empty() && arg[0] == '-') {
      std::cerr << "unknown option '" << arg << "'\n";
      return 2;
    } else {
      if (has_path) {
        std::cerr << "unexpected extra argument '" << arg << "'\n";
        return 2;
      }
      if (arg.empty()) {
        std::cerr << "empty lowered plan path\n";
        return 2;
      }
      path = arg;
      has_path = true;
    }
  }

  if (!has_path) {
    std::cerr << "missing lowered plan file path\n";
    return 2;
  }

  const std::string effective_arrays_dir =
      has_arrays_dir ? arrays_dir : andante::sm120::default_arrays_dir(path);

  andante::sm120::LoweredPlan plan;
  std::string err;
  if (!andante::sm120::parse_lowered_file(path, effective_arrays_dir, plan, err)) {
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
