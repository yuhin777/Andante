#pragma once
#include <cuda_runtime.h>
#include <sys/stat.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check_cuda(cudaError_t err, const char* op) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error during %s: %s\n", op, cudaGetErrorString(err));
    std::exit(2);
  }
}

void mkdir_p(const std::string& dir) {
  if (dir.empty()) return;
  std::string cur;
  for (size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && cur.size() > 1) {
      ::mkdir(cur.c_str(), 0755);
    }
  }
  ::mkdir(dir.c_str(), 0755);
}

std::string read_text_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Cannot open text file: " + path);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

template <typename T>
std::vector<T> read_bin_file(const std::string& path, size_t expected_elems) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("Cannot open binary file: " + path);
  }
  const std::streamsize bytes = in.tellg();
  const size_t expected_bytes = expected_elems * sizeof(T);
  if (static_cast<size_t>(bytes) != expected_bytes) {
    throw std::runtime_error("Binary size mismatch for " + path + ": got " +
                             std::to_string(bytes) + " bytes, expected " +
                             std::to_string(expected_bytes));
  }
  in.seekg(0, std::ios::beg);
  std::vector<T> out(expected_elems);
  if (expected_elems > 0 &&
      !in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes))) {
    throw std::runtime_error("Short read on binary file: " + path);
  }
  return out;
}

template <typename T>
void write_bin_file(const std::string& path, const std::vector<T>& data) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("Cannot open output file for writing: " + path);
  }
  if (!data.empty()) {
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(T)));
  }
  if (!out) {
    throw std::runtime_error("Failed writing binary file: " + path);
  }
}

template <typename T>
T* alloc_and_upload(const std::vector<T>& host_vec, const char* label) {
  const size_t elems = host_vec.empty() ? 1 : host_vec.size();
  T* d_ptr = nullptr;
  check_cuda(cudaMalloc(&d_ptr, elems * sizeof(T)), label);
  if (!host_vec.empty()) {
    check_cuda(cudaMemcpy(d_ptr, host_vec.data(), host_vec.size() * sizeof(T),
                          cudaMemcpyHostToDevice),
               label);
  } else {
    check_cuda(cudaMemset(d_ptr, 0, elems * sizeof(T)), label);
  }
  return d_ptr;
}

// Minimal parser for flat top-level keys in meta.json.
std::string json_raw_value(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) {
    throw std::runtime_error("Missing key in meta.json: " + key);
  }
  pos = json.find(':', pos + needle.size());
  if (pos == std::string::npos) {
    throw std::runtime_error("Malformed key in meta.json: " + key);
  }
  ++pos;
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) {
    ++pos;
  }
  if (pos < json.size() && json[pos] == '"') {
    const size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) throw std::runtime_error("Unterminated string for key: " + key);
    return json.substr(pos + 1, end - (pos + 1));
  }
  size_t end = pos;
  while (end < json.size() && json[end] != ',' && json[end] != '\n' && json[end] != '\r' && json[end] != '}') {
    ++end;
  }
  return json.substr(pos, end - pos);
}

int json_int(const std::string& json, const std::string& key, int fallback = 0, bool required = true) {
  try {
    return std::stoi(json_raw_value(json, key));
  } catch (...) {
    if (required) throw;
    return fallback;
  }
}

float json_float(const std::string& json, const std::string& key) {
  return std::stof(json_raw_value(json, key));
}

std::string json_str(const std::string& json, const std::string& key, const std::string& fallback = "") {
  try {
    return json_raw_value(json, key);
  } catch (...) {
    return fallback;
  }
}

float bf16_bits_to_f32_host(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

}  // namespace
