#ifndef ANDANTE_SM120_RUNTIME_SHA256_HPP
#define ANDANTE_SM120_RUNTIME_SHA256_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace andante::sm120 {

// Dependency-free FIPS 180-4 SHA-256 incremental hasher.
class Sha256 {
 public:
  Sha256() { reset(); }

  void reset() {
    state_[0] = uint32_t{0x6a09e667u};
    state_[1] = uint32_t{0xbb67ae85u};
    state_[2] = uint32_t{0x3c6ef372u};
    state_[3] = uint32_t{0xa54ff53au};
    state_[4] = uint32_t{0x510e527fu};
    state_[5] = uint32_t{0x9b05688cu};
    state_[6] = uint32_t{0x1f83d9abu};
    state_[7] = uint32_t{0x5be0cd19u};
    total_bytes_ = uint64_t{0};
    buf_len_ = std::size_t{0};
  }

  void update(const uint8_t* data, std::size_t len) {
    if (len == std::size_t{0}) {
      return;
    }
    total_bytes_ += static_cast<uint64_t>(len);
    std::size_t offset = 0;

    if (buf_len_ > std::size_t{0}) {
      const std::size_t need = std::size_t{64} - buf_len_;
      const std::size_t take = (len < need) ? len : need;
      for (std::size_t i = 0; i < take; ++i) {
        buf_[buf_len_ + i] = data[i];
      }
      buf_len_ += take;
      offset += take;
      if (buf_len_ == std::size_t{64}) {
        compress_block(state_, buf_.data());
        buf_len_ = std::size_t{0};
      }
    }

    while (offset + std::size_t{64} <= len) {
      compress_block(state_, data + offset);
      offset += std::size_t{64};
    }

    while (offset < len) {
      buf_[buf_len_++] = data[offset++];
    }
  }

  std::array<uint8_t, 32> final_bytes() const {
    std::array<uint32_t, 8> state = state_;
    std::array<uint8_t, 64> buf = buf_;
    std::size_t buf_len = buf_len_;
    const uint64_t total_bits = total_bytes_ << 3;

    buf[buf_len++] = uint8_t{0x80u};
    if (buf_len > std::size_t{56}) {
      while (buf_len < std::size_t{64}) {
        buf[buf_len++] = uint8_t{0};
      }
      compress_block(state, buf.data());
      buf_len = std::size_t{0};
    }
    while (buf_len < std::size_t{56}) {
      buf[buf_len++] = uint8_t{0};
    }

    // Append 64-bit big-endian bit length.
    for (int i = 0; i < 8; ++i) {
      const unsigned shift = static_cast<unsigned>(56 - 8 * i);
      buf[std::size_t{56} + static_cast<std::size_t>(i)] =
          static_cast<uint8_t>((total_bits >> shift) & uint64_t{0xff});
    }
    compress_block(state, buf.data());

    std::array<uint8_t, 32> digest{};
    for (std::size_t i = 0; i < std::size_t{8}; ++i) {
      const uint32_t w = state[i];
      digest[i * 4 + 0] = static_cast<uint8_t>((w >> 24) & uint32_t{0xff});
      digest[i * 4 + 1] = static_cast<uint8_t>((w >> 16) & uint32_t{0xff});
      digest[i * 4 + 2] = static_cast<uint8_t>((w >> 8) & uint32_t{0xff});
      digest[i * 4 + 3] = static_cast<uint8_t>(w & uint32_t{0xff});
    }
    return digest;
  }

  std::string final_hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    const std::array<uint8_t, 32> digest = final_bytes();
    std::string out(std::size_t{64}, '0');
    for (std::size_t i = 0; i < digest.size(); ++i) {
      const uint8_t b = digest[i];
      out[i * 2 + 0] = kHex[(b >> 4) & 0x0f];
      out[i * 2 + 1] = kHex[b & 0x0f];
    }
    return out;
  }

 private:
  static inline uint32_t rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
  }

  static void compress_block(std::array<uint32_t, 8>& state, const uint8_t* block) {
    static constexpr uint32_t kRoundK[64] = {
        uint32_t{0x428a2f98u}, uint32_t{0x71374491u}, uint32_t{0xb5c0fbcfu}, uint32_t{0xe9b5dba5u},
        uint32_t{0x3956c25bu}, uint32_t{0x59f111f1u}, uint32_t{0x923f82a4u}, uint32_t{0xab1c5ed5u},
        uint32_t{0xd807aa98u}, uint32_t{0x12835b01u}, uint32_t{0x243185beu}, uint32_t{0x550c7dc3u},
        uint32_t{0x72be5d74u}, uint32_t{0x80deb1feu}, uint32_t{0x9bdc06a7u}, uint32_t{0xc19bf174u},
        uint32_t{0xe49b69c1u}, uint32_t{0xefbe4786u}, uint32_t{0x0fc19dc6u}, uint32_t{0x240ca1ccu},
        uint32_t{0x2de92c6fu}, uint32_t{0x4a7484aau}, uint32_t{0x5cb0a9dcu}, uint32_t{0x76f988dau},
        uint32_t{0x983e5152u}, uint32_t{0xa831c66du}, uint32_t{0xb00327c8u}, uint32_t{0xbf597fc7u},
        uint32_t{0xc6e00bf3u}, uint32_t{0xd5a79147u}, uint32_t{0x06ca6351u}, uint32_t{0x14292967u},
        uint32_t{0x27b70a85u}, uint32_t{0x2e1b2138u}, uint32_t{0x4d2c6dfcu}, uint32_t{0x53380d13u},
        uint32_t{0x650a7354u}, uint32_t{0x766a0abbu}, uint32_t{0x81c2c92eu}, uint32_t{0x92722c85u},
        uint32_t{0xa2bfe8a1u}, uint32_t{0xa81a664bu}, uint32_t{0xc24b8b70u}, uint32_t{0xc76c51a3u},
        uint32_t{0xd192e819u}, uint32_t{0xd6990624u}, uint32_t{0xf40e3585u}, uint32_t{0x106aa070u},
        uint32_t{0x19a4c116u}, uint32_t{0x1e376c08u}, uint32_t{0x2748774cu}, uint32_t{0x34b0bcb5u},
        uint32_t{0x391c0cb3u}, uint32_t{0x4ed8aa4au}, uint32_t{0x5b9cca4fu}, uint32_t{0x682e6ff3u},
        uint32_t{0x748f82eeu}, uint32_t{0x78a5636fu}, uint32_t{0x84c87814u}, uint32_t{0x8cc70208u},
        uint32_t{0x90befffau}, uint32_t{0xa4506cebu}, uint32_t{0xbef9a3f7u}, uint32_t{0xc67178f2u},
    };

    uint32_t w[64]{};
    for (std::size_t i = 0; i < std::size_t{16}; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (std::size_t i = 16; i < std::size_t{64}; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];

    for (std::size_t i = 0; i < std::size_t{64}; ++i) {
      const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = h + S1 + ch + kRoundK[i] + w[i];
      const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  uint64_t total_bytes_ = 0;
  std::array<uint8_t, 64> buf_{};
  std::size_t buf_len_ = 0;
};

}  // namespace andante::sm120

#endif  // ANDANTE_SM120_RUNTIME_SHA256_HPP
