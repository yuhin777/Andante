// Exact 128 Ki selector. Pass 1 identifies the high radix digit. Pass 2
// histograms the middle digit and stages matching keys in a bounded buffer.
// Only an overflowing bin has to reread global memory for the low digit.
// The final pass keeps two ballots for each consecutive group of 32 scores.
__global__ __launch_bounds__(1024, 1) void bucket_ids(const float* __restrict__ scores,
                                                      int* __restrict__ out, int len, int valid) {
  using Scan = cub::BlockScan<int, 1024>;
  constexpr int N = 131072, CAP = 8192;
  __shared__ typename Scan::TempStorage scratch;
  __shared__ int hist[2048], digit, left, neq, used;
  __shared__ u32 keys[CAP];
  const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int end = valid - len + row % len + 1;
  scores += row * N;
  out += row * 2048;
  if (end <= 2048) {
    for (int k = t; k < 2048; k += 1024) out[k] = k < end ? k : -1;
    return;
  }
  if (t == 0) {
    left = 2048;
    used = 0;
    neq = 0;
  }
  __syncthreads();
  u32 hi = 0, mask = 0;
  bool cached = false;
#pragma unroll
  for (int pass = 0; pass < 3; pass++) {
    hist[t] = hist[t + 1024] = 0;
    if (pass == 1) cached = neq <= CAP;
    __syncthreads();
    const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
    const u32 bits = pass == 2 ? 1023 : 2047;
    if (pass == 2 && cached) {
      for (int i = t; i < used; i += 1024) {
        const u32 a = keys[i];
        if ((a & mask) == hi) atomicAdd(&hist[a & 1023], 1);
      }
    } else {
      // Keep the rank transform consistent with the full streaming method.
      // Two consecutive passes read each visible score exactly once each.
      for (int i = t; i < end; i += 1024) {
        const u32 a = rank_of(scores[i]);
        if ((a & mask) == hi) {
          atomicAdd(&hist[(a >> shift) & bits], 1);
          if (pass == 1 && cached) keys[atomicAdd(&used, 1)] = a;
        }
      }
    }
    __syncthreads();
    const int goal = left, h = 2047 - 2 * t, a = hist[h], b = hist[h - 1];
    int greater;
    Scan(scratch).ExclusiveSum(a + b, greater);
    __syncthreads();
    if (greater < goal && greater + a + b >= goal) {
      const bool first = greater + a >= goal;
      digit = h - !first;
      left = goal - greater - (first ? 0 : a);
      neq = first ? a : b;
    }
    __syncthreads();
    hi |= u32(digit) << shift;
    mask |= bits << shift;
    __syncthreads();
  }
  const int skip = neq - left;
  // One warp owns 4096 consecutive IDs. Lane t holds four winning and
  // four equal ballots for the 128 IDs beginning at 128*t. This allows
  // a single scan in chronological order with no shared offset table.
  u32 larger[4] = {}, equal[4] = {};
#pragma unroll 2
  for (int block = 0; block < 32; block++) {
    const int start = warp * 4096 + block * 128 + lane;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = start + j * 32;
      const u32 a = i < end ? rank_of(scores[i]) : 0;
      const u32 more = __ballot_sync(0xffffffff, a > hi);
      const u32 same = __ballot_sync(0xffffffff, a == hi);
      if (lane == block) {
        larger[j] = more;
        equal[j] = same;
      }
    }
  }
  // The pack fits signed INT32. At most 2047 are strictly greater and
  // there can be at most 131072 ties, so neither field can carry.
  int count[4], offsets[4];
#pragma unroll
  for (int j = 0; j < 4; j++) count[j] = (__popc(larger[j]) << 18) + __popc(equal[j]);
  Scan(scratch).ExclusiveSum(count, offsets);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int gt = offsets[j] >> 18, eq = offsets[j] & ((1 << 18) - 1);
    int offset = gt + max(0, eq - skip);
    u32 tied = equal[j];
    if (eq < skip) {
      int drop = skip - eq;
      if (drop >= __popc(tied))
        tied = 0;
      else
        while (drop-- > 0) tied &= tied - 1;
    }
    u32 winners = larger[j] | tied;
    while (winners) {
      out[offset++] = t * 128 + j * 32 + __ffs(winners) - 1;
      winners &= winners - 1;
    }
  }
}
