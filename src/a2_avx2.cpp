// AVX2+FMA A2-Full (8 channels).
//
// Layout: one frame = 8 floats = one 256-bit register. A block of n frames is processed layer by layer:
//   1. Dilated convolution in tiles of up to kConvTile (8) frames with bit-exact two-level accumulation
//      (part[0..7] in 8 YMM registers, acc[0..7] in a 64B-aligned L1D scratchpad), fused directly with
//      LeakyReLU and head-sum accumulation in the final tap epilogue (eliminating Z_).
//   2. 1x1 + residual update reading X_in directly from states_[l].ring (hot in L1D from tap K-1) and
//      writing X_out directly into states_[l+1].ring + mirror fixup (eliminating X_ and 24 ring_write copies).
//   3. Layer 22 writes the final head sum directly into head_ring_ + mirror fixup, followed by head conv.
// Each output frame's arithmetic is independent of the tile it falls in, so the output is bit-identical
// for any split of the input into blocks.
#include "a2_avx2.h"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

#include "cpu_features.h"
#include "engine_util.h"

#ifdef NAMTURBO_PROFILE
  #include <cstdio>
  #if defined(_MSC_VER) && !defined(__clang__)
    #include <intrin.h>
  #else
    #include <x86intrin.h>
  #endif
#endif

namespace namturbo
{
#ifdef NAMTURBO_PROFILE
// Opt-in build (cmake -DNAMTURBO_PROFILE=ON): per-section time stamp counter totals, to see where a block's time goes.
namespace
{
enum { kProfRing, kProfConv, kProfAct, kProfResidual, kProfHead, kProfInput, kProfTotal, kProfBlocks, kProfCount };
uint64_t g_prof[kProfCount];
struct ProfScope
{
  explicit ProfScope(int i) : id(i), t0(__rdtsc()) {}
  ~ProfScope() { g_prof[id] += __rdtsc() - t0; }
  int id;
  uint64_t t0;
};
} // namespace
  #define NAMTURBO_CAT2(a, b) a##b
  #define NAMTURBO_CAT(a, b) NAMTURBO_CAT2(a, b)
  #define NAMTURBO_PROF(id) ProfScope NAMTURBO_CAT(prof_scope_, __LINE__)(id)
void a2_avx2_profile_dump()
{
  const double b = double(g_prof[kProfBlocks]);
  const char* names[] = {"ring mirror", "dilated conv + act", "activation + head sum", "1x1 + residual", "head conv", "input scaling", "TOTAL"};
  std::printf("   profile (TSC cycles per block, %.0f blocks):\n", b);
  for (int i = 0; i < kProfTotal + 1; ++i)
    std::printf("     %-24s %9.0f  (%4.1f%%)\n", names[i], double(g_prof[i]) / b, 100.0 * double(g_prof[i]) / double(g_prof[kProfTotal]));
}
#else
  #define NAMTURBO_PROF(id) ((void)0)
#endif

namespace
{
constexpr int C = 8;
constexpr float kLeakySlope = 0.01f;

using engine_util::AlignedFloats;
using engine_util::next_pow2;

struct LayerState
{
  int R = 0;
  uint32_t mask = 0;
  AlignedFloats ring; // (R + M) columns of 8, 64-byte aligned
};

// Inline AVX2 copy of `cols` 8-float columns between 32B-aligned ring positions.
NAMTURBO_FORCEINLINE void copy_cols_avx2(float* NAMTURBO_RESTRICT dst, const float* NAMTURBO_RESTRICT src, int cols) noexcept
{
  for (int i = 0; i < cols; ++i)
    _mm256_store_ps(dst + size_t(i) * C, _mm256_load_ps(src + size_t(i) * C));
}

// Maintain the power-of-two ring + mirrored tail after `n` contiguous columns were written directly at
// `ring + (pos & mask) * C` (always in-bounds because ring has size (R + M) * C and n <= M).
// Zero copies occur when `wp >= M && wp + n <= R`.
NAMTURBO_FORCEINLINE void ring_mirror_fixup(float* ring, int R, uint32_t mask, int M, uint32_t pos, int n) noexcept
{
  const int wp = static_cast<int>(pos & mask);
  if (wp + n > R)
  {
    const int wrap = wp + n - R;
    copy_cols_avx2(ring, ring + size_t(R) * C, wrap);
  }
  if (wp < M)
  {
    const int end = std::min(std::min(wp + n, R), M);
    if (end > wp)
      copy_cols_avx2(ring + size_t(R + wp) * C, ring + size_t(wp) * C, end - wp);
  }
}

#ifndef NAMTURBO_TWO_LEVEL
  #define NAMTURBO_TWO_LEVEL 1
#endif
// With T = 6, BOTH acc (a0..a5) and tap partial sums (p0..p5) stay 100% in YMM registers
// (12 accumulators + wj + bcast = 14 YMM <= 16): zero L1D acc_buf traffic, zero MSVC array spills,
// fused LeakyReLU + HS epilogue, and bit-exact two-level rounding.
constexpr int kConvTile = NAMTURBO_TWO_LEVEL ? 6 : 8;

// One tile of T frames of the dilated convolution + fused LeakyReLU + head-sum accumulation.
// Preserves bit-exact two-level accumulation (NAMTURBO_TWO_LEVEL) on every frame.
template <int T, int K, bool First, bool Last>
NAMTURBO_FORCEINLINE void conv_tile_fused(const PackedA2FullLayer& L, const float* const* NAMTURBO_RESTRICT H, int t0,
                                          const float* const* NAMTURBO_RESTRICT in, int in_ch,
                                          float* NAMTURBO_RESTRICT A, float* NAMTURBO_RESTRICT HS,
                                          float* NAMTURBO_RESTRICT head_dst, __m256 bias, __m256 mixin0) noexcept
{
  const float* NAMTURBO_RESTRICT W = L.W.data();
  const float* NAMTURBO_RESTRICT in0 = in[0] + t0;
  const __m256 slope = _mm256_set1_ps(kLeakySlope);
  (void)A;
  (void)head_dst;

  auto init_frame = [&](int u) -> __m256
  {
    __m256 v = _mm256_fmadd_ps(mixin0, _mm256_broadcast_ss(in0 + u), bias);
    if (in_ch > 1)
    {
      for (int ic = 1; ic < in_ch; ++ic)
        v = _mm256_fmadd_ps(_mm256_load_ps(L.mixin[ic]), _mm256_broadcast_ss(in[ic] + t0 + u), v);
    }
    return v;
  };

  __m256 a0 = init_frame(0);
  [[maybe_unused]] __m256 a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
  if constexpr (T > 1) a1 = init_frame(1);
  if constexpr (T > 2) a2 = init_frame(2);
  if constexpr (T > 3) a3 = init_frame(3);
  if constexpr (T > 4) a4 = init_frame(4);
  if constexpr (T > 5) a5 = init_frame(5);
  if constexpr (T > 6) a6 = init_frame(6);
  if constexpr (T > 7) a7 = init_frame(7);

#if NAMTURBO_TWO_LEVEL
  for (int k = 0; k < K; ++k)
  {
    const float* NAMTURBO_RESTRICT h = H[k] + size_t(t0) * C;
    const float* NAMTURBO_RESTRICT w = W + size_t(k) * 64;
    const __m256 w0 = _mm256_load_ps(w);
    __m256 p0 = _mm256_mul_ps(w0, _mm256_broadcast_ss(h + 0 * C));
    [[maybe_unused]] __m256 p1 = p0, p2 = p0, p3 = p0, p4 = p0, p5 = p0, p6 = p0, p7 = p0;
    if constexpr (T > 1) p1 = _mm256_mul_ps(w0, _mm256_broadcast_ss(h + 1 * C));
    if constexpr (T > 2) p2 = _mm256_mul_ps(w0, _mm256_broadcast_ss(h + 2 * C));
    if constexpr (T > 3) p3 = _mm256_mul_ps(w0, _mm256_broadcast_ss(h + 3 * C));
    if constexpr (T > 4) p4 = _mm256_mul_ps(w0, _mm256_broadcast_ss(h + 4 * C));
    if constexpr (T > 5) p5 = _mm256_mul_ps(w0, _mm256_broadcast_ss(h + 5 * C));
    if constexpr (T > 6) p6 = _mm256_mul_ps(w0, _mm256_broadcast_ss(h + 6 * C));
    if constexpr (T > 7) p7 = _mm256_mul_ps(w0, _mm256_broadcast_ss(h + 7 * C));
    for (int j = 1; j < C; ++j)
    {
      const __m256 wj = _mm256_load_ps(w + j * C);
      p0 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 0 * C + j), p0);
      if constexpr (T > 1) p1 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 1 * C + j), p1);
      if constexpr (T > 2) p2 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 2 * C + j), p2);
      if constexpr (T > 3) p3 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 3 * C + j), p3);
      if constexpr (T > 4) p4 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 4 * C + j), p4);
      if constexpr (T > 5) p5 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 5 * C + j), p5);
      if constexpr (T > 6) p6 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 6 * C + j), p6);
      if constexpr (T > 7) p7 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 7 * C + j), p7);
    }
    a0 = _mm256_add_ps(a0, p0);
    if constexpr (T > 1) a1 = _mm256_add_ps(a1, p1);
    if constexpr (T > 2) a2 = _mm256_add_ps(a2, p2);
    if constexpr (T > 3) a3 = _mm256_add_ps(a3, p3);
    if constexpr (T > 4) a4 = _mm256_add_ps(a4, p4);
    if constexpr (T > 5) a5 = _mm256_add_ps(a5, p5);
    if constexpr (T > 6) a6 = _mm256_add_ps(a6, p6);
    if constexpr (T > 7) a7 = _mm256_add_ps(a7, p7);
  }
#else
  for (int k = 0; k < K; ++k)
  {
    const float* NAMTURBO_RESTRICT h = H[k] + size_t(t0) * C;
    const float* NAMTURBO_RESTRICT w = W + size_t(k) * 64;
    for (int j = 0; j < C; ++j)
    {
      const __m256 wj = _mm256_load_ps(w + j * C);
      a0 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 0 * C + j), a0);
      if constexpr (T > 1) a1 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 1 * C + j), a1);
      if constexpr (T > 2) a2 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 2 * C + j), a2);
      if constexpr (T > 3) a3 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 3 * C + j), a3);
      if constexpr (T > 4) a4 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 4 * C + j), a4);
      if constexpr (T > 5) a5 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 5 * C + j), a5);
      if constexpr (T > 6) a6 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 6 * C + j), a6);
      if constexpr (T > 7) a7 = _mm256_fmadd_ps(wj, _mm256_broadcast_ss(h + 7 * C + j), a7);
    }
  }
#endif

  auto finish = [&](int u, __m256 z)
  {
    const __m256 a = _mm256_max_ps(z, _mm256_mul_ps(slope, z));
    if constexpr (!Last)
      _mm256_store_ps(A + size_t(t0 + u) * C, a);
    if constexpr (First)
      _mm256_store_ps(HS + size_t(t0 + u) * C, a);
    else if constexpr (Last)
      _mm256_store_ps(head_dst + size_t(t0 + u) * C, _mm256_add_ps(_mm256_load_ps(HS + size_t(t0 + u) * C), a));
    else
    {
      float* hs = HS + size_t(t0 + u) * C;
      _mm256_store_ps(hs, _mm256_add_ps(_mm256_load_ps(hs), a));
    }
  };
  finish(0, a0);
  if constexpr (T > 1) finish(1, a1);
  if constexpr (T > 2) finish(2, a2);
  if constexpr (T > 3) finish(3, a3);
  if constexpr (T > 4) finish(4, a4);
  if constexpr (T > 5) finish(5, a5);
  if constexpr (T > 6) finish(6, a6);
  if constexpr (T > 7) finish(7, a7);
}

// Sum of the 8 lanes.
NAMTURBO_FORCEINLINE float hsum(__m256 v) noexcept
{
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
  return _mm_cvtss_f32(s);
}

// Head convolution for T frames: per frame, 16 taps of (head weights . head_sum frame), accumulated
// lane-wise, then reduced. Streaming hw[k] from L1D keeps live YMMs <= 10 (avoiding 24-YMM stack spills).
template <int T>
NAMTURBO_FORCEINLINE void head_tile(const float (* NAMTURBO_RESTRICT hw)[8], const float* const* NAMTURBO_RESTRICT Hh,
                                    int t0, float* NAMTURBO_RESTRICT Y) noexcept
{
  const __m256 z = _mm256_setzero_ps();
  __m256 a0 = z;
  [[maybe_unused]] __m256 a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z;
  for (int k = 0; k < kHeadK; ++k)
  {
    const __m256 wk = _mm256_load_ps(hw[k]);
    const float* NAMTURBO_RESTRICT hk = Hh[k] + size_t(t0) * C;
    a0 = _mm256_fmadd_ps(wk, _mm256_load_ps(hk + 0 * C), a0);
    if constexpr (T > 1) a1 = _mm256_fmadd_ps(wk, _mm256_load_ps(hk + 1 * C), a1);
    if constexpr (T > 2) a2 = _mm256_fmadd_ps(wk, _mm256_load_ps(hk + 2 * C), a2);
    if constexpr (T > 3) a3 = _mm256_fmadd_ps(wk, _mm256_load_ps(hk + 3 * C), a3);
    if constexpr (T > 4) a4 = _mm256_fmadd_ps(wk, _mm256_load_ps(hk + 4 * C), a4);
    if constexpr (T > 5) a5 = _mm256_fmadd_ps(wk, _mm256_load_ps(hk + 5 * C), a5);
    if constexpr (T > 6) a6 = _mm256_fmadd_ps(wk, _mm256_load_ps(hk + 6 * C), a6);
    if constexpr (T > 7) a7 = _mm256_fmadd_ps(wk, _mm256_load_ps(hk + 7 * C), a7);
  }
  Y[t0 + 0] = hsum(a0);
  if constexpr (T > 1) Y[t0 + 1] = hsum(a1);
  if constexpr (T > 2) Y[t0 + 2] = hsum(a2);
  if constexpr (T > 3) Y[t0 + 3] = hsum(a3);
  if constexpr (T > 4) Y[t0 + 4] = hsum(a4);
  if constexpr (T > 5) Y[t0 + 5] = hsum(a5);
  if constexpr (T > 6) Y[t0 + 6] = hsum(a6);
  if constexpr (T > 7) Y[t0 + 7] = hsum(a7);
}

using engine_util::ScopedNoDenormals;

// True iff every float in in[0..n) has exact bit pattern +0.0f (0x00000000).
// Early-exits on the first sample so active audio skips the full scan.
NAMTURBO_FORCEINLINE bool is_all_pos_zero(const float* in, int n) noexcept
{
  if (n > 0)
  {
    uint32_t first = 0;
    std::memcpy(&first, in, sizeof(first));
    if (first != 0)
      return false;
  }
  int i = 0;
  __m256i acc = _mm256_setzero_si256();
  for (; i + 8 <= n; i += 8)
    acc = _mm256_or_si256(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i)));
  if (!_mm256_testz_si256(acc, acc))
    return false;
  uint32_t tail = 0;
  for (; i < n; ++i)
  {
    uint32_t bits = 0;
    std::memcpy(&bits, in + i, sizeof(bits));
    tail |= bits;
  }
  return tail == 0;
}

inline int trailing_pos_zeros(const float* in, int n) noexcept
{
  int z = 0;
  for (int i = n - 1; i >= 0; --i)
  {
    uint32_t bits = 0;
    std::memcpy(&bits, in + i, sizeof(bits));
    if (bits != 0)
      break;
    ++z;
  }
  return z;
}

class A2Avx2 final : public A2Engine
{
public:
  explicit A2Avx2(std::shared_ptr<const PackedA2Full> packed, uint32_t initial_position = 0)
    : packed_(std::move(packed))
    , initial_pos_(initial_position)
  {
    if (!packed_)
      throw std::invalid_argument("make_a2_avx2: packed weights are null");
    if (!cpu_supports_avx2_fma())
      throw std::runtime_error("make_a2_avx2: this CPU or OS does not support AVX2+FMA");
  }

  void reset(int max_block) override { reset(max_block, true); }

  void reset(int max_block, bool prewarm) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("A2Avx2::reset: max_block must be in 1..kMaxEngineBlock");
    M_ = max_block;
    pos_ = initial_pos_;
    silent_count_ = 0;
    idle_ready_ = false;
    std::fill(std::begin(idle_output_), std::end(idle_output_), 0.0f);
    for (int l = 0; l < kLayers; ++l)
    {
      const PackedA2FullLayer& L = packed_->layers[l];
      LayerState& S = states_[l];
      S.R = next_pow2(L.lookback + M_);
      S.mask = static_cast<uint32_t>(S.R - 1);
      S.ring.assign_zero(size_t(S.R + M_) * C);
    }
    head_R_ = next_pow2(kHeadK - 1 + M_);
    head_mask_ = static_cast<uint32_t>(head_R_ - 1);
    head_ring_.assign_zero(size_t(head_R_ + M_) * C);
    HS_.assign_zero(size_t(M_) * C);
    A_.assign_zero(size_t(M_) * C);
    Y_.assign_zero(size_t(M_));

    if (prewarm)
    {
      std::vector<float> zeros(static_cast<size_t>(M_), 0.0f), sink(static_cast<size_t>(M_));
      const float* in_ptrs[kMaxIoChannels] = {};
      float* out_ptrs[kMaxIoChannels] = {};
      for (int c = 0; c < packed_->in_channels; ++c)
        in_ptrs[c] = zeros.data();
      for (int c = 0; c < packed_->out_channels; ++c)
        out_ptrs[c] = sink.data();
      for (int left = a2_receptive_field(); left > 0;)
      {
        const int n = std::min(left, M_);
        process_multi(in_ptrs, out_ptrs, n);
        left -= n;
      }
    }
  }

  int in_channels() const override { return packed_->in_channels; }
  int out_channels() const override { return packed_->out_channels; }

  void process(const float* in, float* out, int n) override
  {
    if (packed_->in_channels != 1 || packed_->out_channels != 1)
      throw std::invalid_argument("A2Avx2::process: mono process() requires a 1->1 model");
    const float* in_ptrs[kMaxIoChannels] = {in};
    float* out_ptrs[kMaxIoChannels] = {out};
    process_multi(in_ptrs, out_ptrs, n);
  }

  void process_multi(const float* const* in, float* const* out, int n) override
  {
    if (n < 1 || n > M_)
      throw std::invalid_argument("A2Avx2::process: n outside 1..max_block (was reset() called?)");
    ScopedNoDenormals no_denormals;
    process_multi_inner(in, out, n);
  }

  void process_multi_inner(const float* const* in, float* const* out, int n) override
  {
    if (n < 1 || n > M_)
      throw std::invalid_argument("A2Avx2::process: n outside 1..max_block (was reset() called?)");
    NAMTURBO_PROF(kProfTotal);
#ifdef NAMTURBO_PROFILE
    ++g_prof[kProfBlocks];
#endif
    const PackedA2Full& P = *packed_;
    const int in_ch = P.in_channels;
    const int out_ch = P.out_channels;

    bool all_zero = true;
    for (int ic = 0; ic < in_ch; ++ic)
    {
      if (!is_all_pos_zero(in[ic], n))
      {
        all_zero = false;
        break;
      }
    }
    if (all_zero && idle_ready_)
    {
      for (int oc = 0; oc < out_ch; ++oc)
        std::fill(out[oc], out[oc] + n, idle_output_[oc]);
      return;
    }
    int tz = n;
    if (!all_zero)
    {
      for (int ic = 0; ic < in_ch; ++ic)
        tz = std::min(tz, trailing_pos_zeros(in[ic], n));
    }

    // Write rechannel output directly into states_[0].ring + mirror fixup (no X_ bounce buffer).
    {
      NAMTURBO_PROF(kProfInput);
      LayerState& S0 = states_[0];
      float* NAMTURBO_RESTRICT dst0 = S0.ring.data() + size_t(pos_ & S0.mask) * C;
      const __m256 rech0 = _mm256_load_ps(P.rechannel[0]);
      if (in_ch == 1)
      {
        const float* NAMTURBO_RESTRICT in0 = in[0];
        for (int t = 0; t < n; ++t)
          _mm256_store_ps(dst0 + size_t(t) * C, _mm256_mul_ps(rech0, _mm256_broadcast_ss(in0 + t)));
      }
      else if (in_ch == 2)
      {
        const __m256 rech1 = _mm256_load_ps(P.rechannel[1]);
        const float* NAMTURBO_RESTRICT in0 = in[0];
        const float* NAMTURBO_RESTRICT in1 = in[1];
        for (int t = 0; t < n; ++t)
        {
          __m256 acc = _mm256_mul_ps(rech0, _mm256_broadcast_ss(in0 + t));
          acc = _mm256_fmadd_ps(rech1, _mm256_broadcast_ss(in1 + t), acc);
          _mm256_store_ps(dst0 + size_t(t) * C, acc);
        }
      }
      else
      {
        for (int t = 0; t < n; ++t)
        {
          __m256 acc = _mm256_mul_ps(rech0, _mm256_broadcast_ss(in[0] + t));
          for (int ic = 1; ic < in_ch; ++ic)
            acc = _mm256_fmadd_ps(_mm256_load_ps(P.rechannel[ic]), _mm256_broadcast_ss(in[ic] + t), acc);
          _mm256_store_ps(dst0 + size_t(t) * C, acc);
        }
      }
      ring_mirror_fixup(S0.ring.data(), S0.R, S0.mask, M_, pos_, n);
    }

    // Layer 0 (First=true, Last=false)
    run_layer<true, false>(P.layers[0], states_[0], &states_[1], in, in_ch, n);
    // Middle layers 1..kLayers-2
    for (int l = 1; l < kLayers - 1; ++l)
      run_layer<false, false>(P.layers[l], states_[l], &states_[l + 1], in, in_ch, n);
    // Final layer kLayers-1 (First=false, Last=true): writes final head sum directly to head_ring_
    run_layer<false, true>(P.layers[kLayers - 1], states_[kLayers - 1], nullptr, in, in_ch, n);

    run_head(P, out, n);
    pos_ += static_cast<uint32_t>(n);

    constexpr int kRF = a2_receptive_field();
    silent_count_ = all_zero ? std::min(silent_count_ + n, kRF) : std::min(tz, kRF);
    idle_ready_ = (silent_count_ >= kRF);
    if (idle_ready_)
    {
      for (int oc = 0; oc < out_ch; ++oc)
        idle_output_[oc] = out[oc][n - 1];
    }
  }

  int prewarm_samples() const override { return a2_receptive_field(); }

private:
  template <bool First, bool Last>
  void run_layer(const PackedA2FullLayer& L, const LayerState& S, LayerState* S_next,
                 const float* const* in, int in_ch, int n) noexcept
  {
    (void)S_next;
    float* head_dst = Last ? (head_ring_.data() + size_t(pos_ & head_mask_) * C) : nullptr;
    {
      NAMTURBO_PROF(kProfConv);
      if (L.K == 6)
        conv_block<6, First, Last>(L, S, in, in_ch, head_dst, n);
      else
        conv_block<15, First, Last>(L, S, in, in_ch, head_dst, n);
    }

    if constexpr (Last)
    {
      NAMTURBO_PROF(kProfRing);
      ring_mirror_fixup(head_ring_.data(), head_R_, head_mask_, M_, pos_, n);
      return;
    }

    // Direct ring-to-ring 1x1 + residual: reads X_in from S.ring (hot in L1D from tap K-1),
    // writes X_out directly into S_next->ring + mirror fixup.
    {
      NAMTURBO_PROF(kProfResidual);
      const float* NAMTURBO_RESTRICT A = A_.data();
      const float* NAMTURBO_RESTRICT X_in = S.ring.data() + size_t(pos_ & S.mask) * C;
      float* NAMTURBO_RESTRICT X_out = S_next->ring.data() + size_t(pos_ & S_next->mask) * C;
      const __m256 bias = _mm256_load_ps(L.l1x1_b);
      int t = 0;
      for (; t + 8 <= n; t += 8)
        residual_tile<8>(L.l1x1, bias, A, X_in, X_out, t);
      switch (n - t)
      {
        case 7: residual_tile<7>(L.l1x1, bias, A, X_in, X_out, t); break;
        case 6: residual_tile<6>(L.l1x1, bias, A, X_in, X_out, t); break;
        case 5: residual_tile<5>(L.l1x1, bias, A, X_in, X_out, t); break;
        case 4: residual_tile<4>(L.l1x1, bias, A, X_in, X_out, t); break;
        case 3: residual_tile<3>(L.l1x1, bias, A, X_in, X_out, t); break;
        case 2: residual_tile<2>(L.l1x1, bias, A, X_in, X_out, t); break;
        case 1: residual_tile<1>(L.l1x1, bias, A, X_in, X_out, t); break;
        default: break;
      }
    }
    {
      NAMTURBO_PROF(kProfRing);
      ring_mirror_fixup(S_next->ring.data(), S_next->R, S_next->mask, M_, pos_, n);
    }
  }

  template <int K, bool First, bool Last>
  void conv_block(const PackedA2FullLayer& L, const LayerState& S, const float* const* in, int in_ch,
                  float* head_dst, int n) noexcept
  {
    const float* H[K];
    for (int k = 0; k < K; ++k)
      H[k] = S.ring.data() + size_t((pos_ - uint32_t((K - 1 - k) * L.D)) & S.mask) * C;
    const __m256 bias = _mm256_load_ps(L.conv_b), mixin0 = _mm256_load_ps(L.mixin[0]);
    float* A = A_.data();
    float* HS = HS_.data();
    int t = 0;
    for (; t + kConvTile <= n; t += kConvTile)
      conv_tile_fused<kConvTile, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias, mixin0);
    switch (n - t)
    {
      case 7: if constexpr (kConvTile > 7) conv_tile_fused<7, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias, mixin0); break;
      case 6: if constexpr (kConvTile > 6) conv_tile_fused<6, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias, mixin0); break;
      case 5: conv_tile_fused<5, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias, mixin0); break;
      case 4: conv_tile_fused<4, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias, mixin0); break;
      case 3: conv_tile_fused<3, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias, mixin0); break;
      case 2: conv_tile_fused<2, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias, mixin0); break;
      case 1: conv_tile_fused<1, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias, mixin0); break;
      default: break;
    }
  }

  // Residual update for T frames: X_out[u] = X_in[u] + l1x1_b + sum_i W1_i * a_i.
  // Streaming w1 from L1D keeps live YMMs <= 11 (avoiding 18-YMM stack spills).
  template <int T>
  static NAMTURBO_FORCEINLINE void residual_tile(const float* NAMTURBO_RESTRICT w1, __m256 bias,
                                                 const float* NAMTURBO_RESTRICT A,
                                                 const float* NAMTURBO_RESTRICT X_in,
                                                 float* NAMTURBO_RESTRICT X_out, int t0) noexcept
  {
    __m256 a0 = bias;
    [[maybe_unused]] __m256 a1 = bias, a2 = bias, a3 = bias, a4 = bias, a5 = bias, a6 = bias, a7 = bias;
    const float* NAMTURBO_RESTRICT At = A + size_t(t0) * C;
    for (int i = 0; i < C; ++i)
    {
      const __m256 wi = _mm256_load_ps(w1 + i * C);
      a0 = _mm256_fmadd_ps(wi, _mm256_broadcast_ss(At + 0 * C + i), a0);
      if constexpr (T > 1) a1 = _mm256_fmadd_ps(wi, _mm256_broadcast_ss(At + 1 * C + i), a1);
      if constexpr (T > 2) a2 = _mm256_fmadd_ps(wi, _mm256_broadcast_ss(At + 2 * C + i), a2);
      if constexpr (T > 3) a3 = _mm256_fmadd_ps(wi, _mm256_broadcast_ss(At + 3 * C + i), a3);
      if constexpr (T > 4) a4 = _mm256_fmadd_ps(wi, _mm256_broadcast_ss(At + 4 * C + i), a4);
      if constexpr (T > 5) a5 = _mm256_fmadd_ps(wi, _mm256_broadcast_ss(At + 5 * C + i), a5);
      if constexpr (T > 6) a6 = _mm256_fmadd_ps(wi, _mm256_broadcast_ss(At + 6 * C + i), a6);
      if constexpr (T > 7) a7 = _mm256_fmadd_ps(wi, _mm256_broadcast_ss(At + 7 * C + i), a7);
    }
    const float* NAMTURBO_RESTRICT xi = X_in + size_t(t0) * C;
    float* NAMTURBO_RESTRICT xo = X_out + size_t(t0) * C;
    _mm256_store_ps(xo + 0 * C, _mm256_add_ps(_mm256_load_ps(xi + 0 * C), a0));
    if constexpr (T > 1) _mm256_store_ps(xo + 1 * C, _mm256_add_ps(_mm256_load_ps(xi + 1 * C), a1));
    if constexpr (T > 2) _mm256_store_ps(xo + 2 * C, _mm256_add_ps(_mm256_load_ps(xi + 2 * C), a2));
    if constexpr (T > 3) _mm256_store_ps(xo + 3 * C, _mm256_add_ps(_mm256_load_ps(xi + 3 * C), a3));
    if constexpr (T > 4) _mm256_store_ps(xo + 4 * C, _mm256_add_ps(_mm256_load_ps(xi + 4 * C), a4));
    if constexpr (T > 5) _mm256_store_ps(xo + 5 * C, _mm256_add_ps(_mm256_load_ps(xi + 5 * C), a5));
    if constexpr (T > 6) _mm256_store_ps(xo + 6 * C, _mm256_add_ps(_mm256_load_ps(xi + 6 * C), a6));
    if constexpr (T > 7) _mm256_store_ps(xo + 7 * C, _mm256_add_ps(_mm256_load_ps(xi + 7 * C), a7));
  }

  void run_head(const PackedA2Full& P, float* const* out, int n) noexcept
  {
    NAMTURBO_PROF(kProfHead);
    const float* Hh[kHeadK];
    for (int k = 0; k < kHeadK; ++k)
      Hh[k] = head_ring_.data() + size_t((pos_ - uint32_t(kHeadK - 1 - k)) & head_mask_) * C;

    float* Y = Y_.data();
    for (int oc = 0; oc < P.out_channels; ++oc)
    {
      int t = 0;
      for (; t + 8 <= n; t += 8)
        head_tile<8>(P.head_w[oc], Hh, t, Y);
      switch (n - t)
      {
        case 7: head_tile<7>(P.head_w[oc], Hh, t, Y); break;
        case 6: head_tile<6>(P.head_w[oc], Hh, t, Y); break;
        case 5: head_tile<5>(P.head_w[oc], Hh, t, Y); break;
        case 4: head_tile<4>(P.head_w[oc], Hh, t, Y); break;
        case 3: head_tile<3>(P.head_w[oc], Hh, t, Y); break;
        case 2: head_tile<2>(P.head_w[oc], Hh, t, Y); break;
        case 1: head_tile<1>(P.head_w[oc], Hh, t, Y); break;
        default: break;
      }
      const float hb = P.head_b[oc];
      float* out_c = out[oc];
      const __m256 vscale = _mm256_set1_ps(P.head_scale);
      const __m256 vhb = _mm256_set1_ps(hb);
      int i = 0;
      for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out_c + i, _mm256_mul_ps(vscale, _mm256_add_ps(_mm256_load_ps(Y + i), vhb)));
      for (; i < n; ++i)
        out_c[i] = P.head_scale * (Y[i] + hb);
    }
  }

  std::shared_ptr<const PackedA2Full> packed_;
  LayerState states_[kLayers];

  int M_ = 0;
  uint32_t initial_pos_ = 0;
  uint32_t pos_ = 0; // logical index of the first frame of the next block; wraps harmlessly (rings are powers of two)
  int silent_count_ = 0;
  bool idle_ready_ = false;
  float idle_output_[kMaxIoChannels] = {};
  int head_R_ = 0;
  uint32_t head_mask_ = 0;
  AlignedFloats head_ring_, HS_, A_, Y_;
};
} // namespace

std::unique_ptr<A2Engine> make_a2_avx2_packed(std::shared_ptr<const PackedA2Full> packed, uint32_t initial_position)
{
  return std::make_unique<A2Avx2>(std::move(packed), initial_position);
}

std::unique_ptr<A2Engine> make_a2_avx2(const A2Weights& weights)
{
  return make_a2_avx2_packed(pack_a2_full(weights), 0);
}

std::unique_ptr<A2Engine> make_a2_avx2_at_position(const A2Weights& weights, uint32_t initial_position)
{
  return make_a2_avx2_packed(pack_a2_full(weights), initial_position);
}
} // namespace namturbo
