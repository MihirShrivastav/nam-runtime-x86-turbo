// AVX2+FMA A2-Lite (3 channels).
//
// Layout: each 256-bit register holds 8 consecutive frames of ONE channel (channel-major).
// Optimizations:
//   - Direct ring-to-ring residual: rechannel writes directly into states_[0].ring, each layer reads
//     x_old from states_[l].ring (hot in L1D from tap K-1) and writes x_new directly into
//     states_[l+1].ring + 3-channel mirror fixup (eliminates X_ and 72 bulk ring_write copies).
//   - Layer 22 writes the final head sum directly into head_ring_ + mirror fixup.
//   - Hoisted l1x1/l1x1_b broadcasts across all FV vectors in a tile, templated <First, Last>.
//   - Named __m256 registers throughout (zero MSVC array spills), fused 2-output-channel head_tile_2oc
//     for stereo (1->2, 2->2), and direct store to out[oc] (eliminating Y_ bounce buffer).
// Every lane executes the exact same FMA sequence regardless of block boundaries (bit-exact invariance).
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
namespace
{
enum { kProfRing, kProfTiles, kProfHead, kProfInput, kProfTotal, kProfBlocks, kProfCount };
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
void a2_lite_avx2_profile_dump()
{
  const double b = double(g_prof[kProfBlocks]);
  const char* names[] = {"ring mirror", "layer tiles", "head conv", "input copy + scale", "TOTAL"};
  std::printf("   lite profile (TSC cycles per block, %.0f blocks):\n", b);
  for (int i = 0; i < kProfTotal + 1; ++i)
    std::printf("     %-24s %9.0f  (%4.1f%%)\n", names[i], double(g_prof[i]) / b, 100.0 * double(g_prof[i]) / double(g_prof[kProfTotal]));
}
#else
  #define NAMTURBO_PROF(id) ((void)0)
#endif

namespace
{
using engine_util::AlignedFloats;
using engine_util::next_pow2;
using engine_util::ScopedNoDenormals;

constexpr int C = 3;
constexpr float kLeakySlope = 0.01f;

struct LayerState
{
  int R = 0, stride = 0; // stride: floats between one channel's ring and the next (multiple of 8)
  uint32_t mask = 0;
  AlignedFloats ring; // C channels of `stride` floats: R slots, then Mp mirrored, then 8 spare
};

inline int round_up8(int v) noexcept { return (v + 7) & ~7; }

NAMTURBO_FORCEINLINE void copy_floats(float* NAMTURBO_RESTRICT dst, const float* NAMTURBO_RESTRICT src, int count) noexcept
{
  int i = 0;
  for (; i + 8 <= count; i += 8)
    _mm256_storeu_ps(dst + i, _mm256_loadu_ps(src + i));
  for (; i < count; ++i)
    dst[i] = src[i];
}

// Maintain the 3-channel power-of-two ring + mirrored tail after `n` samples (padded up to nv*8)
// were written directly at `ring + c * stride + (pos & mask)`.
// Zero copies occur when `wp >= M && wp + n <= R`.
NAMTURBO_FORCEINLINE void ring_mirror_fixup_3ch(float* ring, int R, int stride, uint32_t mask, int M, uint32_t pos, int n) noexcept
{
  const int wp = static_cast<int>(pos & mask);
  if (wp + n > R)
  {
    const int wrap = wp + n - R;
    copy_floats(ring + 0 * stride, ring + 0 * stride + R, wrap);
    copy_floats(ring + 1 * stride, ring + 1 * stride + R, wrap);
    copy_floats(ring + 2 * stride, ring + 2 * stride + R, wrap);
  }
  if (wp < M)
  {
    const int end = std::min(std::min(wp + n, R), M);
    if (end > wp)
    {
      const int cnt = end - wp;
      copy_floats(ring + 0 * stride + R + wp, ring + 0 * stride + wp, cnt);
      copy_floats(ring + 1 * stride + R + wp, ring + 1 * stride + wp, cnt);
      copy_floats(ring + 2 * stride + R + wp, ring + 2 * stride + wp, cnt);
    }
  }
}

// Named-register tile step macro: 3 output channels x FV frame vectors.
#define NAMTURBO_LITE_STEP(j)                                                             \
  {                                                                                       \
    const __m256 h0 = _mm256_loadu_ps(h + (j) * stride);                                  \
    [[maybe_unused]] __m256 h1 = h0, h2 = h0;                                             \
    if constexpr (FV > 1) h1 = _mm256_loadu_ps(h + (j) * stride + 8);                     \
    if constexpr (FV > 2) h2 = _mm256_loadu_ps(h + (j) * stride + 16);                    \
    __m256 wb = _mm256_broadcast_ss(w + (j) * C + 0);                                     \
    a00 = _mm256_fmadd_ps(wb, h0, a00);                                                   \
    if constexpr (FV > 1) a01 = _mm256_fmadd_ps(wb, h1, a01);                             \
    if constexpr (FV > 2) a02 = _mm256_fmadd_ps(wb, h2, a02);                             \
    wb = _mm256_broadcast_ss(w + (j) * C + 1);                                            \
    a10 = _mm256_fmadd_ps(wb, h0, a10);                                                   \
    if constexpr (FV > 1) a11 = _mm256_fmadd_ps(wb, h1, a11);                             \
    if constexpr (FV > 2) a12 = _mm256_fmadd_ps(wb, h2, a12);                             \
    wb = _mm256_broadcast_ss(w + (j) * C + 2);                                            \
    a20 = _mm256_fmadd_ps(wb, h0, a20);                                                   \
    if constexpr (FV > 1) a21 = _mm256_fmadd_ps(wb, h1, a21);                             \
    if constexpr (FV > 2) a22 = _mm256_fmadd_ps(wb, h2, a22);                             \
  }

// One tile of FV vectors (8*FV frames) of one layer, starting at vector v0 of the block.
// Reads x_old directly from x_in (states_[l].ring + wp_cur) and writes x_new directly into
// x_out (states_[l+1].ring + wp_next), or writes final head sum directly into head_dst on Last.
template <int FV, int K, bool First, bool Last>
NAMTURBO_FORCEINLINE void layer_tile(const PackedA2LiteLayer& L, int stride, const float* const* NAMTURBO_RESTRICT base,
                                     int v0, const float* NAMTURBO_RESTRICT IN, int in_ch,
                                     const float* NAMTURBO_RESTRICT x_in, int x_in_stride,
                                     float* NAMTURBO_RESTRICT x_out, int x_out_stride,
                                     float* NAMTURBO_RESTRICT HS, int Mp,
                                     float* NAMTURBO_RESTRICT head_dst, int head_stride) noexcept
{
  (void)x_in;
  (void)x_in_stride;
  (void)x_out;
  (void)x_out_stride;
  (void)head_dst;
  (void)head_stride;

  const __m256 mx0 = _mm256_broadcast_ss(&L.mixin[0][0]);
  const __m256 mx1 = _mm256_broadcast_ss(&L.mixin[0][1]);
  const __m256 mx2 = _mm256_broadcast_ss(&L.mixin[0][2]);
  const __m256 b0 = _mm256_broadcast_ss(&L.conv_b[0]);
  const __m256 b1 = _mm256_broadcast_ss(&L.conv_b[1]);
  const __m256 b2 = _mm256_broadcast_ss(&L.conv_b[2]);
  const __m256 in0 = _mm256_load_ps(IN + v0 * 8);
  [[maybe_unused]] __m256 in1 = in0, in2 = in0;
  if constexpr (FV > 1) in1 = _mm256_load_ps(IN + (v0 + 1) * 8);
  if constexpr (FV > 2) in2 = _mm256_load_ps(IN + (v0 + 2) * 8);

  __m256 a00 = _mm256_fmadd_ps(mx0, in0, b0), a10 = _mm256_fmadd_ps(mx1, in0, b1), a20 = _mm256_fmadd_ps(mx2, in0, b2);
  [[maybe_unused]] __m256 a01 = a00, a11 = a10, a21 = a20, a02 = a00, a12 = a10, a22 = a20;
  if constexpr (FV > 1)
  {
    a01 = _mm256_fmadd_ps(mx0, in1, b0);
    a11 = _mm256_fmadd_ps(mx1, in1, b1);
    a21 = _mm256_fmadd_ps(mx2, in1, b2);
  }
  if constexpr (FV > 2)
  {
    a02 = _mm256_fmadd_ps(mx0, in2, b0);
    a12 = _mm256_fmadd_ps(mx1, in2, b1);
    a22 = _mm256_fmadd_ps(mx2, in2, b2);
  }
  if (in_ch > 1)
  {
    for (int ic = 1; ic < in_ch; ++ic)
    {
      const float* NAMTURBO_RESTRICT INc = IN + size_t(ic) * Mp;
      const __m256 m0 = _mm256_broadcast_ss(&L.mixin[ic][0]);
      const __m256 m1 = _mm256_broadcast_ss(&L.mixin[ic][1]);
      const __m256 m2 = _mm256_broadcast_ss(&L.mixin[ic][2]);
      const __m256 c0 = _mm256_load_ps(INc + v0 * 8);
      a00 = _mm256_fmadd_ps(m0, c0, a00);
      a10 = _mm256_fmadd_ps(m1, c0, a10);
      a20 = _mm256_fmadd_ps(m2, c0, a20);
      if constexpr (FV > 1)
      {
        const __m256 c1 = _mm256_load_ps(INc + (v0 + 1) * 8);
        a01 = _mm256_fmadd_ps(m0, c1, a01);
        a11 = _mm256_fmadd_ps(m1, c1, a11);
        a21 = _mm256_fmadd_ps(m2, c1, a21);
      }
      if constexpr (FV > 2)
      {
        const __m256 c2 = _mm256_load_ps(INc + (v0 + 2) * 8);
        a02 = _mm256_fmadd_ps(m0, c2, a02);
        a12 = _mm256_fmadd_ps(m1, c2, a12);
        a22 = _mm256_fmadd_ps(m2, c2, a22);
      }
    }
  }

  for (int k = 0; k < K; ++k)
  {
    const float* NAMTURBO_RESTRICT h = base[k] + v0 * 8;
    const float* NAMTURBO_RESTRICT w = L.W + k * C * C;
#if defined(__clang__) || defined(__GNUC__)
    NAMTURBO_LITE_STEP(0)
    NAMTURBO_LITE_STEP(1)
    NAMTURBO_LITE_STEP(2)
#else
    // Rolled on MSVC so its scheduler does not hoist all 18 loads ahead of the 27 FMAs.
    for (int j = 0; j < C; ++j, h += stride, w += C)
    {
      NAMTURBO_LITE_STEP(0)
    }
#endif
  }

  // Hoist slope and (when !Last) l1x1 weights/biases once across all FV vectors in this tile.
  const __m256 slope = _mm256_set1_ps(kLeakySlope);
  const __m256 act00 = _mm256_max_ps(a00, _mm256_mul_ps(slope, a00));
  const __m256 act10 = _mm256_max_ps(a10, _mm256_mul_ps(slope, a10));
  const __m256 act20 = _mm256_max_ps(a20, _mm256_mul_ps(slope, a20));
  [[maybe_unused]] __m256 act01 = act00, act11 = act10, act21 = act20;
  [[maybe_unused]] __m256 act02 = act00, act12 = act10, act22 = act20;
  if constexpr (FV > 1)
  {
    act01 = _mm256_max_ps(a01, _mm256_mul_ps(slope, a01));
    act11 = _mm256_max_ps(a11, _mm256_mul_ps(slope, a11));
    act21 = _mm256_max_ps(a21, _mm256_mul_ps(slope, a21));
  }
  if constexpr (FV > 2)
  {
    act02 = _mm256_max_ps(a02, _mm256_mul_ps(slope, a02));
    act12 = _mm256_max_ps(a12, _mm256_mul_ps(slope, a12));
    act22 = _mm256_max_ps(a22, _mm256_mul_ps(slope, a22));
  }

  auto store_hs = [&](int vec, __m256 c0, __m256 c1, __m256 c2)
  {
    float* hs = HS + vec * 8;
    if constexpr (First)
    {
      _mm256_store_ps(hs,          c0);
      _mm256_store_ps(hs + Mp,     c1);
      _mm256_store_ps(hs + 2 * Mp, c2);
    }
    else if constexpr (Last)
    {
      float* hd = head_dst + vec * 8;
      _mm256_storeu_ps(hd,                   _mm256_add_ps(_mm256_load_ps(hs),          c0));
      _mm256_storeu_ps(hd + head_stride,     _mm256_add_ps(_mm256_load_ps(hs + Mp),     c1));
      _mm256_storeu_ps(hd + 2 * head_stride, _mm256_add_ps(_mm256_load_ps(hs + 2 * Mp), c2));
    }
    else
    {
      _mm256_store_ps(hs,          _mm256_add_ps(_mm256_load_ps(hs),          c0));
      _mm256_store_ps(hs + Mp,     _mm256_add_ps(_mm256_load_ps(hs + Mp),     c1));
      _mm256_store_ps(hs + 2 * Mp, _mm256_add_ps(_mm256_load_ps(hs + 2 * Mp), c2));
    }
  };
  store_hs(v0, act00, act10, act20);
  if constexpr (FV > 1) store_hs(v0 + 1, act01, act11, act21);
  if constexpr (FV > 2) store_hs(v0 + 2, act02, act12, act22);

  if constexpr (!Last)
  {
    auto do_res_ch = [&](int o)
    {
      const __m256 lb = _mm256_broadcast_ss(&L.l1x1_b[o]);
      const __m256 w0 = _mm256_broadcast_ss(&L.l1x1[0 * C + o]);
      const __m256 w1 = _mm256_broadcast_ss(&L.l1x1[1 * C + o]);
      const __m256 w2 = _mm256_broadcast_ss(&L.l1x1[2 * C + o]);
      const float* xi = x_in + o * x_in_stride + v0 * 8;
      float* xo = x_out + o * x_out_stride + v0 * 8;

      __m256 r0 = _mm256_fmadd_ps(w0, act00, lb);
      r0 = _mm256_fmadd_ps(w1, act10, r0);
      r0 = _mm256_fmadd_ps(w2, act20, r0);
      _mm256_storeu_ps(xo + 0, _mm256_add_ps(_mm256_loadu_ps(xi + 0), r0));
      if constexpr (FV > 1)
      {
        __m256 r1 = _mm256_fmadd_ps(w0, act01, lb);
        r1 = _mm256_fmadd_ps(w1, act11, r1);
        r1 = _mm256_fmadd_ps(w2, act21, r1);
        _mm256_storeu_ps(xo + 8, _mm256_add_ps(_mm256_loadu_ps(xi + 8), r1));
      }
      if constexpr (FV > 2)
      {
        __m256 r2 = _mm256_fmadd_ps(w0, act02, lb);
        r2 = _mm256_fmadd_ps(w1, act12, r2);
        r2 = _mm256_fmadd_ps(w2, act22, r2);
        _mm256_storeu_ps(xo + 16, _mm256_add_ps(_mm256_loadu_ps(xi + 16), r2));
      }
    };
    do_res_ch(0);
    do_res_ch(1);
    do_res_ch(2);
  }
}
#undef NAMTURBO_LITE_STEP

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

// Store 8 floats to dst[0..8) when full vector fits in [0..n), else copy exact tail.
NAMTURBO_FORCEINLINE void store_head_vec(float* NAMTURBO_RESTRICT out_c, int idx, int n, __m256 v) noexcept
{
  if (idx + 8 <= n)
  {
    _mm256_storeu_ps(out_c + idx, v);
  }
  else if (idx < n)
  {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    std::memcpy(out_c + idx, tmp, static_cast<size_t>(n - idx) * sizeof(float));
  }
}

class A2LiteAvx2 final : public A2Engine
{
public:
  explicit A2LiteAvx2(std::shared_ptr<const PackedA2Lite> packed, uint32_t initial_position = 0)
    : packed_(std::move(packed))
    , initial_pos_(initial_position)
  {
    if (!packed_)
      throw std::invalid_argument("make_a2_lite_avx2: packed weights are null");
    if (!cpu_supports_avx2_fma())
      throw std::runtime_error("make_a2_lite_avx2: this CPU or OS does not support AVX2+FMA");
  }

  void reset(int max_block) override { reset(max_block, true); }

  void reset(int max_block, bool prewarm) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("A2LiteAvx2::reset: max_block must be in 1..kMaxEngineBlock");
    M_ = max_block;
    Mp_ = round_up8(M_);
    pos_ = initial_pos_;
    silent_count_ = 0;
    idle_ready_ = false;
    std::fill(std::begin(idle_output_), std::end(idle_output_), 0.0f);
    for (int l = 0; l < kLayers; ++l)
    {
      const PackedA2LiteLayer& L = packed_->layers[l];
      LayerState& S = states_[l];
      // Size R with Mp_ (not M_) so writing nv*8 padded lanes directly at wp never collides with lookback history.
      S.R = next_pow2(L.lookback + Mp_);
      S.mask = static_cast<uint32_t>(S.R - 1);
      S.stride = round_up8(S.R + Mp_ + 8);
      S.ring.assign_zero(size_t(C) * S.stride);
    }
    head_R_ = next_pow2(kHeadK - 1 + Mp_);
    head_mask_ = static_cast<uint32_t>(head_R_ - 1);
    head_stride_ = round_up8(head_R_ + Mp_ + 8);
    head_ring_.assign_zero(size_t(C) * head_stride_);
    HS_.assign_zero(size_t(C) * Mp_);
    IN_.assign_zero(size_t(packed_->in_channels) * Mp_);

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
      throw std::invalid_argument("A2LiteAvx2::process: mono process() requires a 1->1 model");
    const float* in_ptrs[kMaxIoChannels] = {in};
    float* out_ptrs[kMaxIoChannels] = {out};
    process_multi(in_ptrs, out_ptrs, n);
  }

  void process_multi(const float* const* in, float* const* out, int n) override
  {
    if (n < 1 || n > M_)
      throw std::invalid_argument("A2LiteAvx2::process: n outside 1..max_block (was reset() called?)");
    ScopedNoDenormals no_denormals;
    process_multi_inner(in, out, n);
  }

  void process_multi_inner(const float* const* in, float* const* out, int n) override
  {
    if (n < 1 || n > M_)
      throw std::invalid_argument("A2LiteAvx2::process: n outside 1..max_block (was reset() called?)");
    NAMTURBO_PROF(kProfTotal);
#ifdef NAMTURBO_PROFILE
    ++g_prof[kProfBlocks];
#endif
    const PackedA2Lite& P = *packed_;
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

    const int nv = (n + 7) / 8;
    float* IN = IN_.data();
    {
      NAMTURBO_PROF(kProfInput);
      for (int ic = 0; ic < in_ch; ++ic)
      {
        float* INc = IN + size_t(ic) * Mp_;
        copy_floats(INc, in[ic], n); // `out` may alias `in`: it is only written at the end
        for (int i = n; i < nv * 8; ++i)
          INc[i] = 0.0f;
      }
      // Write rechannel directly into states_[0].ring + mirror fixup (no X_ bounce buffer).
      LayerState& S0 = states_[0];
      const int wp0 = static_cast<int>(pos_ & S0.mask);
      float* dst0 = S0.ring.data() + wp0;
      const int st0 = S0.stride;
      if (in_ch == 1)
      {
        const __m256 r0 = _mm256_broadcast_ss(&P.rechannel[0][0]);
        const __m256 r1 = _mm256_broadcast_ss(&P.rechannel[0][1]);
        const __m256 r2 = _mm256_broadcast_ss(&P.rechannel[0][2]);
        for (int v = 0; v < nv; ++v)
        {
          const __m256 x = _mm256_load_ps(IN + v * 8);
          _mm256_storeu_ps(dst0 + 0 * st0 + v * 8, _mm256_mul_ps(r0, x));
          _mm256_storeu_ps(dst0 + 1 * st0 + v * 8, _mm256_mul_ps(r1, x));
          _mm256_storeu_ps(dst0 + 2 * st0 + v * 8, _mm256_mul_ps(r2, x));
        }
      }
      else if (in_ch == 2)
      {
        for (int c = 0; c < C; ++c)
        {
          const __m256 r0 = _mm256_broadcast_ss(&P.rechannel[0][c]);
          const __m256 r1 = _mm256_broadcast_ss(&P.rechannel[1][c]);
          float* dc = dst0 + c * st0;
          for (int v = 0; v < nv; ++v)
          {
            __m256 acc = _mm256_mul_ps(r0, _mm256_load_ps(IN + v * 8));
            acc = _mm256_fmadd_ps(r1, _mm256_load_ps(IN + size_t(Mp_) + v * 8), acc);
            _mm256_storeu_ps(dc + v * 8, acc);
          }
        }
      }
      else
      {
        for (int c = 0; c < C; ++c)
        {
          const __m256 r0 = _mm256_broadcast_ss(&P.rechannel[0][c]);
          float* dc = dst0 + c * st0;
          for (int v = 0; v < nv; ++v)
          {
            __m256 acc = _mm256_mul_ps(r0, _mm256_load_ps(IN + v * 8));
            for (int ic = 1; ic < in_ch; ++ic)
              acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&P.rechannel[ic][c]), _mm256_load_ps(IN + size_t(ic) * Mp_ + v * 8), acc);
            _mm256_storeu_ps(dc + v * 8, acc);
          }
        }
      }
      ring_mirror_fixup_3ch(S0.ring.data(), S0.R, st0, S0.mask, M_, pos_, n);
    }

    run_layer<true, false>(P.layers[0], states_[0], &states_[1], in_ch, n, nv);
    for (int l = 1; l < kLayers - 1; ++l)
      run_layer<false, false>(P.layers[l], states_[l], &states_[l + 1], in_ch, n, nv);
    run_layer<false, true>(P.layers[kLayers - 1], states_[kLayers - 1], nullptr, in_ch, n, nv);

    run_head(P, out, n, nv);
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
  void run_layer(const PackedA2LiteLayer& L, const LayerState& S, LayerState* S_next,
                 int in_ch, int n, int nv) noexcept
  {
    (void)S_next;
    {
      NAMTURBO_PROF(kProfTiles);
      if (L.K == 6)
        layer_tiles<6, First, Last>(L, S, S_next, in_ch, nv);
      else
        layer_tiles<15, First, Last>(L, S, S_next, in_ch, nv);
    }
    {
      NAMTURBO_PROF(kProfRing);
      if constexpr (Last)
        ring_mirror_fixup_3ch(head_ring_.data(), head_R_, head_stride_, head_mask_, M_, pos_, n);
      else
        ring_mirror_fixup_3ch(S_next->ring.data(), S_next->R, S_next->stride, S_next->mask, M_, pos_, n);
    }
  }

  template <int K, bool First, bool Last>
  void layer_tiles(const PackedA2LiteLayer& L, const LayerState& S, LayerState* S_next, int in_ch, int nv) noexcept
  {
    const float* base[K];
    for (int k = 0; k < K; ++k)
      base[k] = S.ring.data() + ((pos_ - uint32_t((K - 1 - k) * L.D)) & S.mask);
    const float* x_in = S.ring.data() + (pos_ & S.mask);
    float* x_out = Last ? nullptr : (S_next->ring.data() + (pos_ & S_next->mask));
    const int x_out_stride = Last ? 0 : S_next->stride;
    float* head_dst = Last ? (head_ring_.data() + (pos_ & head_mask_)) : nullptr;

    int v = 0;
    for (; v + 3 <= nv; v += 3)
      layer_tile<3, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                    HS_.data(), Mp_, head_dst, head_stride_);
    switch (nv - v)
    {
      case 2:
        layer_tile<2, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                      HS_.data(), Mp_, head_dst, head_stride_);
        break;
      case 1:
        layer_tile<1, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                      HS_.data(), Mp_, head_dst, head_stride_);
        break;
      default: break;
    }
  }

  // Head (single output channel): named __m256 registers, direct store to out_c (no Y_ bounce buffer).
  template <int T>
  NAMTURBO_FORCEINLINE void head_tile(const PackedA2Lite& P, int oc, const float* const* NAMTURBO_RESTRICT hb,
                                      int v0, float* NAMTURBO_RESTRICT out_c, int n) noexcept
  {
    const __m256 b = _mm256_broadcast_ss(&P.head_b[oc]);
    __m256 a0 = b;
    [[maybe_unused]] __m256 a1 = b, a2 = b, a3 = b, a4 = b, a5 = b, a6 = b, a7 = b;
    for (int k = 0; k < kHeadK; ++k)
    {
      const float* NAMTURBO_RESTRICT hk = hb[k] + v0 * 8;
      for (int j = 0; j < C; ++j)
      {
        const __m256 wb = _mm256_broadcast_ss(&P.head_w[oc][k][j]);
        const float* NAMTURBO_RESTRICT hj = hk + j * head_stride_;
        a0 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(hj + 0), a0);
        if constexpr (T > 1) a1 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(hj + 8),  a1);
        if constexpr (T > 2) a2 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(hj + 16), a2);
        if constexpr (T > 3) a3 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(hj + 24), a3);
        if constexpr (T > 4) a4 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(hj + 32), a4);
        if constexpr (T > 5) a5 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(hj + 40), a5);
        if constexpr (T > 6) a6 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(hj + 48), a6);
        if constexpr (T > 7) a7 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(hj + 56), a7);
      }
    }
    const __m256 scale = _mm256_broadcast_ss(&P.head_scale);
    const int base_idx = v0 * 8;
    store_head_vec(out_c, base_idx + 0, n, _mm256_mul_ps(scale, a0));
    if constexpr (T > 1) store_head_vec(out_c, base_idx + 8,  n, _mm256_mul_ps(scale, a1));
    if constexpr (T > 2) store_head_vec(out_c, base_idx + 16, n, _mm256_mul_ps(scale, a2));
    if constexpr (T > 3) store_head_vec(out_c, base_idx + 24, n, _mm256_mul_ps(scale, a3));
    if constexpr (T > 4) store_head_vec(out_c, base_idx + 32, n, _mm256_mul_ps(scale, a4));
    if constexpr (T > 5) store_head_vec(out_c, base_idx + 40, n, _mm256_mul_ps(scale, a5));
    if constexpr (T > 6) store_head_vec(out_c, base_idx + 48, n, _mm256_mul_ps(scale, a6));
    if constexpr (T > 7) store_head_vec(out_c, base_idx + 56, n, _mm256_mul_ps(scale, a7));
  }

  // Fused 2-output-channel head (1->2, 2->2 stereo): loads head_ring_ ONCE for both L and R outputs.
  template <int T>
  NAMTURBO_FORCEINLINE void head_tile_2oc(const PackedA2Lite& P, const float* const* NAMTURBO_RESTRICT hb,
                                          int v0, float* NAMTURBO_RESTRICT out0, float* NAMTURBO_RESTRICT out1, int n) noexcept
  {
    const __m256 bL = _mm256_broadcast_ss(&P.head_b[0]);
    const __m256 bR = _mm256_broadcast_ss(&P.head_b[1]);
    __m256 l0 = bL, r0 = bR;
    [[maybe_unused]] __m256 l1 = bL, l2 = bL, l3 = bL;
    [[maybe_unused]] __m256 r1 = bR, r2 = bR, r3 = bR;
    for (int k = 0; k < kHeadK; ++k)
    {
      const float* NAMTURBO_RESTRICT hk = hb[k] + v0 * 8;
      for (int j = 0; j < C; ++j)
      {
        const __m256 wL = _mm256_broadcast_ss(&P.head_w[0][k][j]);
        const __m256 wR = _mm256_broadcast_ss(&P.head_w[1][k][j]);
        const float* NAMTURBO_RESTRICT hj = hk + j * head_stride_;
        const __m256 h0 = _mm256_loadu_ps(hj + 0);
        l0 = _mm256_fmadd_ps(wL, h0, l0);
        r0 = _mm256_fmadd_ps(wR, h0, r0);
        if constexpr (T > 1)
        {
          const __m256 h1 = _mm256_loadu_ps(hj + 8);
          l1 = _mm256_fmadd_ps(wL, h1, l1);
          r1 = _mm256_fmadd_ps(wR, h1, r1);
        }
        if constexpr (T > 2)
        {
          const __m256 h2 = _mm256_loadu_ps(hj + 16);
          l2 = _mm256_fmadd_ps(wL, h2, l2);
          r2 = _mm256_fmadd_ps(wR, h2, r2);
        }
        if constexpr (T > 3)
        {
          const __m256 h3 = _mm256_loadu_ps(hj + 24);
          l3 = _mm256_fmadd_ps(wL, h3, l3);
          r3 = _mm256_fmadd_ps(wR, h3, r3);
        }
      }
    }
    const __m256 scale = _mm256_broadcast_ss(&P.head_scale);
    const int base_idx = v0 * 8;
    store_head_vec(out0, base_idx + 0, n, _mm256_mul_ps(scale, l0));
    store_head_vec(out1, base_idx + 0, n, _mm256_mul_ps(scale, r0));
    if constexpr (T > 1)
    {
      store_head_vec(out0, base_idx + 8, n, _mm256_mul_ps(scale, l1));
      store_head_vec(out1, base_idx + 8, n, _mm256_mul_ps(scale, r1));
    }
    if constexpr (T > 2)
    {
      store_head_vec(out0, base_idx + 16, n, _mm256_mul_ps(scale, l2));
      store_head_vec(out1, base_idx + 16, n, _mm256_mul_ps(scale, r2));
    }
    if constexpr (T > 3)
    {
      store_head_vec(out0, base_idx + 24, n, _mm256_mul_ps(scale, l3));
      store_head_vec(out1, base_idx + 24, n, _mm256_mul_ps(scale, r3));
    }
  }

  void run_head(const PackedA2Lite& P, float* const* out, int n, int nv) noexcept
  {
    NAMTURBO_PROF(kProfHead);
    const float* hb[kHeadK];
    for (int k = 0; k < kHeadK; ++k)
      hb[k] = head_ring_.data() + ((pos_ - uint32_t(kHeadK - 1 - k)) & head_mask_);

    if (P.out_channels == 2)
    {
      int v = 0;
      for (; v + 4 <= nv; v += 4)
        head_tile_2oc<4>(P, hb, v, out[0], out[1], n);
      if (v + 2 <= nv) { head_tile_2oc<2>(P, hb, v, out[0], out[1], n); v += 2; }
      if (v < nv)      { head_tile_2oc<1>(P, hb, v, out[0], out[1], n); }
      return;
    }

    for (int oc = 0; oc < P.out_channels; ++oc)
    {
      int v = 0;
      for (; v + 8 <= nv; v += 8)
        head_tile<8>(P, oc, hb, v, out[oc], n);
      if (v + 4 <= nv) { head_tile<4>(P, oc, hb, v, out[oc], n); v += 4; }
      if (v + 2 <= nv) { head_tile<2>(P, oc, hb, v, out[oc], n); v += 2; }
      if (v < nv)      { head_tile<1>(P, oc, hb, v, out[oc], n); }
    }
  }

  std::shared_ptr<const PackedA2Lite> packed_;
  LayerState states_[kLayers];

  int M_ = 0, Mp_ = 0;
  uint32_t initial_pos_ = 0;
  uint32_t pos_ = 0;
  int silent_count_ = 0;
  bool idle_ready_ = false;
  float idle_output_[kMaxIoChannels] = {};
  int head_R_ = 0, head_stride_ = 0;
  uint32_t head_mask_ = 0;
  AlignedFloats head_ring_, HS_, IN_;
};
} // namespace

std::unique_ptr<A2Engine> make_a2_lite_avx2_packed(std::shared_ptr<const PackedA2Lite> packed, uint32_t initial_position)
{
  return std::make_unique<A2LiteAvx2>(std::move(packed), initial_position);
}

std::unique_ptr<A2Engine> make_a2_lite_avx2(const A2Weights& weights)
{
  return make_a2_lite_avx2_packed(pack_a2_lite(weights), 0);
}

std::unique_ptr<A2Engine> make_a2_lite_avx2_at_position(const A2Weights& weights, uint32_t initial_position)
{
  return make_a2_lite_avx2_packed(pack_a2_lite(weights), initial_position);
}
} // namespace namturbo
