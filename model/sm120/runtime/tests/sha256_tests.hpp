#ifndef ANDANTE_SM120_RUNTIME_TESTS_SHA256_TESTS_HPP
#define ANDANTE_SM120_RUNTIME_TESTS_SHA256_TESTS_HPP

#include "../sha256.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace andante::sm120::tests {

inline std::string sha256_str(const std::string& s) {
  Sha256 h;
  h.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
  return h.final_hex();
}

inline void run_sha256_tests(int& failures) {
  auto eq = [&](const std::string& actual, const std::string& expected, const std::string& label) {
    if (actual != expected) {
      std::cerr << "FAIL: " << label << " (actual=" << actual << ", expected=" << expected << ")\n";
      ++failures;
    }
  };

  // FIPS 180-4 / NIST CAVP standard test vectors.
  eq(sha256_str(""),
     "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
     "sha256 empty string");

  eq(sha256_str("abc"),
     "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
     "sha256 abc");

  eq(sha256_str("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
     "sha256 448-bit 2-block boundary");

  eq(sha256_str("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
                "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
     "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
     "sha256 896-bit 2-block message");

  // Incremental byte-by-byte / mixed-chunk hashing matches single-shot across block boundaries.
  for (std::size_t len : {std::size_t{55}, std::size_t{56}, std::size_t{63},
                           std::size_t{64}, std::size_t{65}, std::size_t{256},
                           std::size_t{1025}}) {
    std::vector<uint8_t> data(len);
    for (std::size_t i = 0; i < len; ++i) {
      data[i] = static_cast<uint8_t>((i * std::size_t{131} + std::size_t{17}) & std::size_t{0xff});
    }
    Sha256 one_shot;
    one_shot.update(data.data(), data.size());
    const std::string exp = one_shot.final_hex();

    Sha256 byte_by_byte;
    for (std::size_t i = 0; i < len; ++i) {
      byte_by_byte.update(&data[i], std::size_t{1});
    }
    eq(byte_by_byte.final_hex(), exp, "sha256 incremental len=" + std::to_string(len));

    Sha256 chunk13;
    std::size_t off = 0;
    while (off < len) {
      const std::size_t take = (len - off < std::size_t{13}) ? (len - off) : std::size_t{13};
      chunk13.update(data.data() + off, take);
      off += take;
    }
    eq(chunk13.final_hex(), exp, "sha256 13B chunks len=" + std::to_string(len));
  }

  // Non-mutating final_bytes()/final_hex(): repeated calls and mid-stream snapshots stay valid.
  {
    Sha256 h;
    const std::string p1 = "ab";
    const std::string p2 = "c";
    h.update(reinterpret_cast<const uint8_t*>(p1.data()), p1.size());
    const std::string snap1 = h.final_hex();
    const std::string snap2 = h.final_hex();
    eq(snap1, sha256_str("ab"), "sha256 snapshot 1");
    eq(snap2, snap1, "sha256 snapshot repeatable");
    h.update(reinterpret_cast<const uint8_t*>(p2.data()), p2.size());
    eq(h.final_hex(),
       "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
       "sha256 continues accurately after intermediate final_hex()");
    eq(h.final_hex(),
       "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
       "sha256 final_hex idempotent at end");
  }
}

}  // namespace andante::sm120::tests

#endif  // ANDANTE_SM120_RUNTIME_TESTS_SHA256_TESTS_HPP
