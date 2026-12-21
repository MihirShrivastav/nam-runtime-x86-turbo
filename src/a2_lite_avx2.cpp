// AVX2+FMA A2-Lite (3 channels).
//
// Three channels would use 3 of the 8 lanes of a register, so this engine uses a different layout from the A2-Full
// one: every register holds 8 CONSECUTIVE FRAMES of ONE channel. All lanes do useful work, a weight is a broadcast
// scalar, and a tap's history for 8 frames is one unaligned load.
//
// A block of n frames is processed layer by layer, in groups of up to 3 vectors of 8 frames ("tiles"). One tile does
// the layer's convolution, the activation, the head sum and the 1x1 + residual update together, so nothing but
// the residual stream goes through memory between them. Each layer keeps its input history per channel in a
// power-of-two ring with a mirrored tail (as the A2-Full engine does) so a window never has to wrap.
//
// A block's last vector may be partly empty: its spare lanes compute garbage from stale ring data that nothing
// reads (a lane only ever reads positions at or before its own), and only n values are ever copied out or stored
// into a ring. Every lane runs the same arithmetic sequence whatever its position in a vector, so the output is
// bit-identical for any split of the input into blocks.
#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "a2_avx2.h"
#include "engine_util.h"
#include "cpu_features.h"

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
enum { kProfInput, kProfRing, kProfTiles, kProfHead, kProfTotal, kProfBlocks, kProfCount };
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
  if (b == 0)
    return;
  const char* names[] = {"input scaling", "ring writes", "layer tiles (conv etc.)", "head ring + conv", "TOTAL"};
  std::printf("   A2-Lite profile (TSC cycles per block, %.0f blocks):\n", b);
  for (int i = 0; i < kProfTotal + 1; ++i)
    std::printf("     %-26s %9.0f  (%4.1f%%)\n", names[i], double(g_prof[i]) / b, 100.0 * double(g_prof[i]) / double(g_prof[kProfTotal]));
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
  int R = 0, stride = 0; // stride: floats between one channel's ring and the next
  uint32_t mask = 0;
  AlignedFloats ring; // C channels of `stride` floats: R slots, then M mirrored, then 8 spare
};

inline int round_up8(int v) { return (v + 7) & ~7; }

// dst[0..count) = src[0..count), exactly count floats (the caller's buffers may end right there).
inline void copy_floats(float* dst, const float* src, int count)
{
  int i = 0;
  for (; i + 8 <= count; i += 8)
    _mm256_storeu_ps(dst + i, _mm256_loadu_ps(src + i));
  for (; i < count; ++i)
    dst[i] = src[i];
}

// Write n values from src at the ring slot of logical index `pos`, then refresh the mirror: slots [R, R+M) copy
// slots [0, M), so any window of up to M slots starting inside the ring is contiguous.
void ring_write(float* ring, int R, uint32_t mask, int M, uint32_t pos, const float* src, int n)
{
  const int wp = static_cast<int>(pos & mask);
  const int first = std::min(n, R - wp);
  copy_floats(ring + wp, src, first);
  if (first < n)
    copy_floats(ring, src + first, n - first);
  if (wp < M)
  {
    const int end = std::min(wp + first, M);
    copy_floats(ring + R + wp, ring + wp, end - wp);
  }
  if (first < n)
    copy_floats(ring + R, ring, n - first);
}

// Activation, head sum and 1x1 + residual for one vector of 8 frames, given the three convolution outputs.
// LeakyReLU as max(z, slope*z): exact for slope in (0,1) and, unlike a branch, takes the same time whatever
// the data; a NaN stays a NaN. `vec` is the vector's index in the block; channel o of X and HS is o*Mp floats on.
NAMTURBO_FORCEINLINE void finish_vector(const PackedA2LiteLayer& L, __m256 z0, __m256 z1, __m256 z2,
                                        float* NAMTURBO_RESTRICT X, float* NAMTURBO_RESTRICT HS, int Mp, int vec,
                                        bool first, bool last)
{
  const __m256 slope = _mm256_set1_ps(kLeakySlope);
  const __m256 a0 = _mm256_max_ps(z0, _mm256_mul_ps(slope, z0));
  const __m256 a1 = _mm256_max_ps(z1, _mm256_mul_ps(slope, z1));
  const __m256 a2 = _mm256_max_ps(z2, _mm256_mul_ps(slope, z2));
  float* hs = HS + vec * 8;
  _mm256_store_ps(hs, first ? a0 : _mm256_add_ps(_mm256_load_ps(hs), a0));
  _mm256_store_ps(hs + Mp, first ? a1 : _mm256_add_ps(_mm256_load_ps(hs + Mp), a1));
  _mm256_store_ps(hs + 2 * Mp, first ? a2 : _mm256_add_ps(_mm256_load_ps(hs + 2 * Mp), a2));
  if (last)
    return; // the last layer's residual feeds nothing: the head reads only the activations
  float* x = X + vec * 8;
#define NAMTURBO_RESIDUAL(o)                                                                    {                                                                                          __m256 r = _mm256_broadcast_ss(&L.l1x1_b[o]);                                            r = _mm256_fmadd_ps(_mm256_broadcast_ss(&L.l1x1[0 * C + (o)]), a0, r);                   r = _mm256_fmadd_ps(_mm256_broadcast_ss(&L.l1x1[1 * C + (o)]), a1, r);                   r = _mm256_fmadd_ps(_mm256_broadcast_ss(&L.l1x1[2 * C + (o)]), a2, r);                   _mm256_store_ps(x + (o) * Mp, _mm256_add_ps(_mm256_load_ps(x + (o) * Mp), r));         }
  NAMTURBO_RESIDUAL(0) NAMTURBO_RESIDUAL(1) NAMTURBO_RESIDUAL(2)
#undef NAMTURBO_RESIDUAL
}

// One tile of FV vectors (8*FV frames) of one layer, starting at vector v0 of the block.
// base[k] is the ring slot (channel 0) that frame 0 of the block reads for tap k; channel j is stride floats on.
//
// The 3 x FV accumulators are separate named variables, and the tap body is a macro, on purpose: written with
// small arrays and loops, MSVC kept the accumulators on the stack (every FMA became load, FMA, store: twice as
// slow as clang's version of the same source). Naming them leaves nothing for a compiler to demote to memory.
#define NAMTURBO_LITE_STEP(j)                                                                  \
  {                                                                                       \
    const __m256 h0 = _mm256_loadu_ps(h + (j) * stride);                                  \
    __m256 h1 = h0, h2 = h0;                                                              \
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

template <int FV, int K>
NAMTURBO_FORCEINLINE void layer_tile(const PackedA2LiteLayer& L, int stride, const float* const* NAMTURBO_RESTRICT base,
                                     int v0, const float* NAMTURBO_RESTRICT IN, int in_ch, float* NAMTURBO_RESTRICT X,
                                     float* NAMTURBO_RESTRICT HS, int Mp, bool first, bool last)
{
  const __m256 mx0 = _mm256_broadcast_ss(&L.mixin[0][0]), mx1 = _mm256_broadcast_ss(&L.mixin[0][1]), mx2 = _mm256_broadcast_ss(&L.mixin[0][2]);
  const __m256 b0 = _mm256_broadcast_ss(&L.conv_b[0]), b1 = _mm256_broadcast_ss(&L.conv_b[1]), b2 = _mm256_broadcast_ss(&L.conv_b[2]);
  const __m256 in0 = _mm256_load_ps(IN + v0 * 8);
  __m256 in1 = in0, in2 = in0;
  if constexpr (FV > 1) in1 = _mm256_load_ps(IN + (v0 + 1) * 8);
  if constexpr (FV > 2) in2 = _mm256_load_ps(IN + (v0 + 2) * 8);
  // aOF: output channel O, frame vector F of the tile.
  __m256 a00 = _mm256_fmadd_ps(mx0, in0, b0), a10 = _mm256_fmadd_ps(mx1, in0, b1), a20 = _mm256_fmadd_ps(mx2, in0, b2);
  __m256 a01 = a00, a11 = a10, a21 = a20, a02 = a00, a12 = a10, a22 = a20;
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
  for (int ic = 1; ic < in_ch; ++ic)
  {
    const float* INc = IN + size_t(ic) * Mp;
    const __m256 m0 = _mm256_set1_ps(L.mixin[ic][0]), m1 = _mm256_set1_ps(L.mixin[ic][1]), m2 = _mm256_set1_ps(L.mixin[ic][2]);
    const __m256 c0 = _mm256_loadu_ps(INc + v0 * 8);
    a00 = _mm256_fmadd_ps(m0, c0, a00);
    a10 = _mm256_fmadd_ps(m1, c0, a10);
    a20 = _mm256_fmadd_ps(m2, c0, a20);
    if constexpr (FV > 1)
    {
      const __m256 c1 = _mm256_loadu_ps(INc + (v0 + 1) * 8);
      a01 = _mm256_fmadd_ps(m0, c1, a01);
      a11 = _mm256_fmadd_ps(m1, c1, a11);
      a21 = _mm256_fmadd_ps(m2, c1, a21);
    }
    if constexpr (FV > 2)
    {
      const __m256 c2 = _mm256_loadu_ps(INc + (v0 + 2) * 8);
      a02 = _mm256_fmadd_ps(m0, c2, a02);
      a12 = _mm256_fmadd_ps(m1, c2, a12);
      a22 = _mm256_fmadd_ps(m2, c2, a22);
    }
  }
  for (int k = 0; k < K; ++k)
  {
    const float* h = base[k] + v0 * 8;
    const float* w = L.W + k * C * C;
    // The 3 input channels are a rolled loop on purpose: unrolled, MSVC hoisted all 18 loads of a tap ahead of the
    // 27 FMAs, needed about 27 registers, and spilled every accumulator to the stack on every tap.
    for (int j = 0; j < C; ++j, h += stride, w += C)
    {
      NAMTURBO_LITE_STEP(0)
    }
  }
  finish_vector(L, a00, a10, a20, X, HS, Mp, v0, first, last);
  if constexpr (FV > 1)
    finish_vector(L, a01, a11, a21, X, HS, Mp, v0 + 1, first, last);
  if constexpr (FV > 2)
    finish_vector(L, a02, a12, a22, X, HS, Mp, v0 + 2, first, last);
}
#undef NAMTURBO_LITE_STEP

// True iff every float in in[0..n) has exact bit pattern +0.0f (0x00000000).
// Early-exits on the first sample so active audio skips the full scan.
NAMTURBO_FORCEINLINE bool is_all_pos_zero(const float* in, int n)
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

inline int trailing_pos_zeros(const float* in, int n)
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
      S.R = next_pow2(L.lookback + M_);
      S.mask = static_cast<uint32_t>(S.R - 1);
      S.stride = round_up8(S.R + M_ + 8);
      S.ring.assign_zero(size_t(C) * S.stride);
    }
    head_R_ = next_pow2(kHeadK - 1 + M_);
    head_mask_ = static_cast<uint32_t>(head_R_ - 1);
    head_stride_ = round_up8(head_R_ + M_ + 8);
    head_ring_.assign_zero(size_t(C) * head_stride_);
    X_.assign_zero(size_t(C) * Mp_);
    HS_.assign_zero(size_t(C) * Mp_);
    IN_.assign_zero(size_t(packed_->in_channels) * Mp_);
    Y_.assign_zero(size_t(Mp_));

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

    const int nv = (n + 7) / 8; // vectors of 8 frames, the last possibly partly empty
    float* IN = IN_.data();
    float* X = X_.data();
    {
      NAMTURBO_PROF(kProfInput);
      for (int ic = 0; ic < in_ch; ++ic)
      {
        float* INc = IN + size_t(ic) * Mp_;
        copy_floats(INc, in[ic], n); // `out` may alias `in`: it is only written at the end
        for (int i = n; i < nv * 8; ++i)
          INc[i] = 0.0f;
      }
      if (in_ch == 1)
      {
        for (int c = 0; c < C; ++c)
        {
          const __m256 r0 = _mm256_set1_ps(P.rechannel[0][c]);
          for (int v = 0; v < nv; ++v)
            _mm256_storeu_ps(X + c * Mp_ + v * 8, _mm256_mul_ps(r0, _mm256_loadu_ps(IN + v * 8)));
        }
      }
      else if (in_ch == 2)
      {
        for (int c = 0; c < C; ++c)
        {
          const __m256 r0 = _mm256_broadcast_ss(&P.rechannel[0][c]);
          const __m256 r1 = _mm256_broadcast_ss(&P.rechannel[1][c]);
          for (int v = 0; v < nv; ++v)
          {
            __m256 acc = _mm256_mul_ps(r0, _mm256_load_ps(IN + v * 8));
            acc = _mm256_fmadd_ps(r1, _mm256_load_ps(IN + size_t(Mp_) + v * 8), acc);
            _mm256_store_ps(X + c * Mp_ + v * 8, acc);
          }
        }
      }
      else
      {
        for (int c = 0; c < C; ++c)
        {
          const __m256 r0 = _mm256_broadcast_ss(&P.rechannel[0][c]);
          for (int v = 0; v < nv; ++v)
          {
            __m256 acc = _mm256_mul_ps(r0, _mm256_load_ps(IN + v * 8));
            for (int ic = 1; ic < in_ch; ++ic)
              acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&P.rechannel[ic][c]), _mm256_load_ps(IN + size_t(ic) * Mp_ + v * 8), acc);
            _mm256_store_ps(X + c * Mp_ + v * 8, acc);
          }
        }
      }
    }
    for (int l = 0; l < kLayers; ++l)
      run_layer(P.layers[l], states_[l], in_ch, n, nv, /*first=*/l == 0, /*last=*/l == kLayers - 1);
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
  void run_layer(const PackedA2LiteLayer& L, LayerState& S, int in_ch, int n, int nv, bool first, bool last)
  {
    {
      NAMTURBO_PROF(kProfRing);
      for (int c = 0; c < C; ++c)
        ring_write(S.ring.data() + c * S.stride, S.R, S.mask, M_, pos_, X_.data() + c * Mp_, n);
    }
    NAMTURBO_PROF(kProfTiles);
    if (L.K == 6)
      layer_tiles<6>(L, S, in_ch, nv, first, last);
    else
      layer_tiles<15>(L, S, in_ch, nv, first, last); // load_a2_weights guarantees kernel sizes of 6 or 15
  }

  // The window for tap k starts at logical index pos_ - (K-1-k)*D. K is a compile-time parameter.
  template <int K>
  void layer_tiles(const PackedA2LiteLayer& L, const LayerState& S, int in_ch, int nv, bool first, bool last)
  {
    const float* base[K];
    for (int k = 0; k < K; ++k)
      base[k] = S.ring.data() + ((pos_ - uint32_t((K - 1 - k) * L.D)) & S.mask);
    int v = 0;
    for (; v + 3 <= nv; v += 3)
      layer_tile<3, K>(L, S.stride, base, v, IN_.data(), in_ch, X_.data(), HS_.data(), Mp_, first, last);
    switch (nv - v)
    {
      case 2: layer_tile<2, K>(L, S.stride, base, v, IN_.data(), in_ch, X_.data(), HS_.data(), Mp_, first, last); break;
      case 1: layer_tile<1, K>(L, S.stride, base, v, IN_.data(), in_ch, X_.data(), HS_.data(), Mp_, first, last); break;
      default: break;
    }
  }

  // Head: y = head_b + sum over 16 taps and 3 channels of w * head_sum, then scaled.
  // Explicit named __m256 registers (no __m256 acc[T] array) prevent MSVC from spilling accumulators to the stack.
  template <int T>
  NAMTURBO_FORCEINLINE void head_tile(const PackedA2Lite& P, int oc, const float* const* NAMTURBO_RESTRICT hb, int v0)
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
    float* NAMTURBO_RESTRICT dst = Y_.data() + v0 * 8;
    _mm256_store_ps(dst + 0, _mm256_mul_ps(scale, a0));
    if constexpr (T > 1) _mm256_store_ps(dst + 8,  _mm256_mul_ps(scale, a1));
    if constexpr (T > 2) _mm256_store_ps(dst + 16, _mm256_mul_ps(scale, a2));
    if constexpr (T > 3) _mm256_store_ps(dst + 24, _mm256_mul_ps(scale, a3));
    if constexpr (T > 4) _mm256_store_ps(dst + 32, _mm256_mul_ps(scale, a4));
    if constexpr (T > 5) _mm256_store_ps(dst + 40, _mm256_mul_ps(scale, a5));
    if constexpr (T > 6) _mm256_store_ps(dst + 48, _mm256_mul_ps(scale, a6));
    if constexpr (T > 7) _mm256_store_ps(dst + 56, _mm256_mul_ps(scale, a7));
  }

  void run_head(const PackedA2Lite& P, float* const* out, int n, int nv)
  {
    NAMTURBO_PROF(kProfHead);
    for (int c = 0; c < C; ++c)
      ring_write(head_ring_.data() + c * head_stride_, head_R_, head_mask_, M_, pos_, HS_.data() + c * Mp_, n);
    const float* hb[kHeadK];
    for (int k = 0; k < kHeadK; ++k)
      hb[k] = head_ring_.data() + ((pos_ - uint32_t(kHeadK - 1 - k)) & head_mask_);
    for (int oc = 0; oc < P.out_channels; ++oc)
    {
      int v = 0;
      for (; v + 8 <= nv; v += 8)
        head_tile<8>(P, oc, hb, v);
      if (v + 4 <= nv)
      {
        head_tile<4>(P, oc, hb, v);
        v += 4;
      }
      if (v + 2 <= nv)
      {
        head_tile<2>(P, oc, hb, v);
        v += 2;
      }
      if (v < nv)
        head_tile<1>(P, oc, hb, v);
      copy_floats(out[oc], Y_.data(), n);
    }
  }

  std::shared_ptr<const PackedA2Lite> packed_;
  LayerState states_[kLayers];

  int M_ = 0, Mp_ = 0;
  uint32_t initial_pos_ = 0;
  uint32_t pos_ = 0; // logical index of the first frame of the next block; wraps harmlessly (rings are powers of two)
  int silent_count_ = 0;
  bool idle_ready_ = false;
  float idle_output_[kMaxIoChannels] = {};
  int head_R_ = 0, head_stride_ = 0;
  uint32_t head_mask_ = 0;
  AlignedFloats head_ring_, X_, HS_, IN_, Y_;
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
