// AArch64 NEON+FMA A2-Full (8 channels).
//
// Layout: one frame = 8 floats = two 128-bit NEON registers (lo: channels 0..3, hi: channels 4..7).
// A block of n frames is processed layer by layer:
//   1. Dilated convolution in tiles of up to kConvTile (6) frames with bit-exact two-level per-tap
//      accumulation (12 independent FMA chains saturating all 4 Apple Silicon ASIMD FMA pipes,
//      33% fewer weight loads than T = 4), fused directly with LeakyReLU and head-sum accumulation.
//   2. 1x1 + residual update in tiles of up to 8 frames (16 accumulators, 50% fewer l1x1 loads),
//      reading X_in directly from states_[l].ring and writing X_out directly into states_[l+1].ring.
//   3. Layer 22 writes the final head sum directly into head_ring_ + mirror fixup, followed by
//      8-frame head conv (plus fused stereo head_tile_2oc for 1->2 / 2->2 models).
// Each output frame's arithmetic is independent of the tile it falls in, so the output is bit-identical
// for any split of the input into blocks.
#include "a2_neon.h"

#include <arm_neon.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "cpu_features.h"
#include "engine_util.h"

namespace namturbo
{
namespace
{
constexpr int C = 8;
constexpr float kLeakySlope = 0.01f;

using engine_util::AlignedFloats;
using engine_util::next_pow2;
using engine_util::ScopedNoDenormals;

struct LayerState
{
  int R = 0;
  uint32_t mask = 0;
  AlignedFloats ring; // (R + M) columns of 8, 64-byte aligned
};

// Inline NEON copy of `cols` 8-float columns between ring positions.
NAMTURBO_FORCEINLINE void copy_cols_neon(float* NAMTURBO_RESTRICT dst, const float* NAMTURBO_RESTRICT src, int cols) noexcept
{
  for (int i = 0; i < cols; ++i)
  {
    const float* s = src + size_t(i) * C;
    float* d = dst + size_t(i) * C;
    vst1q_f32(d, vld1q_f32(s));
    vst1q_f32(d + 4, vld1q_f32(s + 4));
  }
}

// Maintain the power-of-two ring + mirrored tail after `n` contiguous columns were written directly at
// `ring + (pos & mask) * C` (always in-bounds because ring has size (R + M) * C and n <= M).
NAMTURBO_FORCEINLINE void ring_mirror_fixup(float* ring, int R, uint32_t mask, int M, uint32_t pos, int n) noexcept
{
  const int wp = static_cast<int>(pos & mask);
  if (wp + n > R)
  {
    const int wrap = wp + n - R;
    copy_cols_neon(ring, ring + size_t(R) * C, wrap);
  }
  if (wp < M)
  {
    const int end = std::min(std::min(wp + n, R), M);
    if (end > wp)
      copy_cols_neon(ring + size_t(R + wp) * C, ring + size_t(wp) * C, end - wp);
  }
}

#ifndef NAMTURBO_TWO_LEVEL
  #define NAMTURBO_TWO_LEVEL 1
#endif
// T = 5 gives 10 independent FMA chains (27/32 AArch64 vector registers: zero stack spills!)
// while cutting conv weight loads by 20% vs T = 4.
constexpr int kConvTile = 5;

// Helper for lane-indexed FMA across T frames (T <= 6, lane must be a compile-time constant 0..3).
#define NAMTURBO_NEON_CONV_LANE(w_ptr, h0, h1, h2, h3, h4, h5, lane)         \
  do                                                                         \
  {                                                                          \
    const float32x4_t wl = vld1q_f32((w_ptr));                               \
    const float32x4_t wh = vld1q_f32((w_ptr) + 4);                           \
    p0l = vfmaq_laneq_f32(p0l, wl, (h0), (lane));                            \
    p0h = vfmaq_laneq_f32(p0h, wh, (h0), (lane));                            \
    if constexpr (T > 1)                                                     \
    {                                                                        \
      p1l = vfmaq_laneq_f32(p1l, wl, (h1), (lane));                          \
      p1h = vfmaq_laneq_f32(p1h, wh, (h1), (lane));                          \
    }                                                                        \
    if constexpr (T > 2)                                                     \
    {                                                                        \
      p2l = vfmaq_laneq_f32(p2l, wl, (h2), (lane));                          \
      p2h = vfmaq_laneq_f32(p2h, wh, (h2), (lane));                          \
    }                                                                        \
    if constexpr (T > 3)                                                     \
    {                                                                        \
      p3l = vfmaq_laneq_f32(p3l, wl, (h3), (lane));                          \
      p3h = vfmaq_laneq_f32(p3h, wh, (h3), (lane));                          \
    }                                                                        \
    if constexpr (T > 4)                                                     \
    {                                                                        \
      p4l = vfmaq_laneq_f32(p4l, wl, (h4), (lane));                          \
      p4h = vfmaq_laneq_f32(p4h, wh, (h4), (lane));                          \
    }                                                                        \
    if constexpr (T > 5)                                                     \
    {                                                                        \
      p5l = vfmaq_laneq_f32(p5l, wl, (h5), (lane));                          \
      p5h = vfmaq_laneq_f32(p5h, wh, (h5), (lane));                          \
    }                                                                        \
  } while (0)

// One tile of T frames (T <= 6) of the dilated convolution + fused LeakyReLU + head-sum accumulation.
template <int T, int K, bool First, bool Last>
NAMTURBO_FORCEINLINE void conv_tile_fused(const PackedA2FullLayer& L, const float* const* NAMTURBO_RESTRICT H, int t0,
                                          const float* const* NAMTURBO_RESTRICT in, int in_ch,
                                          float* NAMTURBO_RESTRICT A, float* NAMTURBO_RESTRICT HS,
                                          float* NAMTURBO_RESTRICT head_dst,
                                          float32x4_t bias_lo, float32x4_t bias_hi,
                                          float32x4_t mixin0_lo, float32x4_t mixin0_hi) noexcept
{
  const float* NAMTURBO_RESTRICT W = L.W.data();
  const float* NAMTURBO_RESTRICT in0 = in[0] + t0;
  (void)A;
  (void)head_dst;

  auto init_lo = [&](int u) -> float32x4_t
  {
    float32x4_t v = vfmaq_n_f32(bias_lo, mixin0_lo, in0[u]);
    if (in_ch > 1)
    {
      for (int ic = 1; ic < in_ch; ++ic)
        v = vfmaq_n_f32(v, vld1q_f32(L.mixin[ic]), in[ic][t0 + u]);
    }
    return v;
  };
  auto init_hi = [&](int u) -> float32x4_t
  {
    float32x4_t v = vfmaq_n_f32(bias_hi, mixin0_hi, in0[u]);
    if (in_ch > 1)
    {
      for (int ic = 1; ic < in_ch; ++ic)
        v = vfmaq_n_f32(v, vld1q_f32(L.mixin[ic] + 4), in[ic][t0 + u]);
    }
    return v;
  };

  float32x4_t a0l = init_lo(0), a0h = init_hi(0);
  [[maybe_unused]] float32x4_t a1l = a0l, a1h = a0h, a2l = a0l, a2h = a0h;
  [[maybe_unused]] float32x4_t a3l = a0l, a3h = a0h, a4l = a0l, a4h = a0h, a5l = a0l, a5h = a0h;
  if constexpr (T > 1) { a1l = init_lo(1); a1h = init_hi(1); }
  if constexpr (T > 2) { a2l = init_lo(2); a2h = init_hi(2); }
  if constexpr (T > 3) { a3l = init_lo(3); a3h = init_hi(3); }
  if constexpr (T > 4) { a4l = init_lo(4); a4h = init_hi(4); }
  if constexpr (T > 5) { a5l = init_lo(5); a5h = init_hi(5); }

#if NAMTURBO_TWO_LEVEL
  for (int k = 0; k < K; ++k)
  {
    const float* NAMTURBO_RESTRICT h = H[k] + size_t(t0) * C;
    const float* NAMTURBO_RESTRICT w = W + size_t(k) * 64;

    const float32x4_t h0a = vld1q_f32(h + 0 * C);
    [[maybe_unused]] float32x4_t h1a = h0a, h2a = h0a, h3a = h0a, h4a = h0a, h5a = h0a;
    if constexpr (T > 1) h1a = vld1q_f32(h + 1 * C);
    if constexpr (T > 2) h2a = vld1q_f32(h + 2 * C);
    if constexpr (T > 3) h3a = vld1q_f32(h + 3 * C);
    if constexpr (T > 4) h4a = vld1q_f32(h + 4 * C);
    if constexpr (T > 5) h5a = vld1q_f32(h + 5 * C);

    const float32x4_t w0l = vld1q_f32(w);
    const float32x4_t w0h = vld1q_f32(w + 4);
    float32x4_t p0l = vmulq_laneq_f32(w0l, h0a, 0);
    float32x4_t p0h = vmulq_laneq_f32(w0h, h0a, 0);
    [[maybe_unused]] float32x4_t p1l = p0l, p1h = p0h, p2l = p0l, p2h = p0h;
    [[maybe_unused]] float32x4_t p3l = p0l, p3h = p0h, p4l = p0l, p4h = p0h, p5l = p0l, p5h = p0h;
    if constexpr (T > 1) { p1l = vmulq_laneq_f32(w0l, h1a, 0); p1h = vmulq_laneq_f32(w0h, h1a, 0); }
    if constexpr (T > 2) { p2l = vmulq_laneq_f32(w0l, h2a, 0); p2h = vmulq_laneq_f32(w0h, h2a, 0); }
    if constexpr (T > 3) { p3l = vmulq_laneq_f32(w0l, h3a, 0); p3h = vmulq_laneq_f32(w0h, h3a, 0); }
    if constexpr (T > 4) { p4l = vmulq_laneq_f32(w0l, h4a, 0); p4h = vmulq_laneq_f32(w0h, h4a, 0); }
    if constexpr (T > 5) { p5l = vmulq_laneq_f32(w0l, h5a, 0); p5h = vmulq_laneq_f32(w0h, h5a, 0); }

    NAMTURBO_NEON_CONV_LANE(w + 1 * C, h0a, h1a, h2a, h3a, h4a, h5a, 1);
    NAMTURBO_NEON_CONV_LANE(w + 2 * C, h0a, h1a, h2a, h3a, h4a, h5a, 2);
    NAMTURBO_NEON_CONV_LANE(w + 3 * C, h0a, h1a, h2a, h3a, h4a, h5a, 3);

    const float32x4_t h0b = vld1q_f32(h + 0 * C + 4);
    [[maybe_unused]] float32x4_t h1b = h0b, h2b = h0b, h3b = h0b, h4b = h0b, h5b = h0b;
    if constexpr (T > 1) h1b = vld1q_f32(h + 1 * C + 4);
    if constexpr (T > 2) h2b = vld1q_f32(h + 2 * C + 4);
    if constexpr (T > 3) h3b = vld1q_f32(h + 3 * C + 4);
    if constexpr (T > 4) h4b = vld1q_f32(h + 4 * C + 4);
    if constexpr (T > 5) h5b = vld1q_f32(h + 5 * C + 4);

    NAMTURBO_NEON_CONV_LANE(w + 4 * C, h0b, h1b, h2b, h3b, h4b, h5b, 0);
    NAMTURBO_NEON_CONV_LANE(w + 5 * C, h0b, h1b, h2b, h3b, h4b, h5b, 1);
    NAMTURBO_NEON_CONV_LANE(w + 6 * C, h0b, h1b, h2b, h3b, h4b, h5b, 2);
    NAMTURBO_NEON_CONV_LANE(w + 7 * C, h0b, h1b, h2b, h3b, h4b, h5b, 3);

    a0l = vaddq_f32(a0l, p0l); a0h = vaddq_f32(a0h, p0h);
    if constexpr (T > 1) { a1l = vaddq_f32(a1l, p1l); a1h = vaddq_f32(a1h, p1h); }
    if constexpr (T > 2) { a2l = vaddq_f32(a2l, p2l); a2h = vaddq_f32(a2h, p2h); }
    if constexpr (T > 3) { a3l = vaddq_f32(a3l, p3l); a3h = vaddq_f32(a3h, p3h); }
    if constexpr (T > 4) { a4l = vaddq_f32(a4l, p4l); a4h = vaddq_f32(a4h, p4h); }
    if constexpr (T > 5) { a5l = vaddq_f32(a5l, p5l); a5h = vaddq_f32(a5h, p5h); }
  }
#else
  for (int k = 0; k < K; ++k)
  {
    const float* NAMTURBO_RESTRICT h = H[k] + size_t(t0) * C;
    const float* NAMTURBO_RESTRICT w = W + size_t(k) * 64;
    for (int j = 0; j < C; ++j)
    {
      const float32x4_t wl = vld1q_f32(w + j * C);
      const float32x4_t wh = vld1q_f32(w + j * C + 4);
      a0l = vfmaq_n_f32(a0l, wl, h[0 * C + j]); a0h = vfmaq_n_f32(a0h, wh, h[0 * C + j]);
      if constexpr (T > 1) { a1l = vfmaq_n_f32(a1l, wl, h[1 * C + j]); a1h = vfmaq_n_f32(a1h, wh, h[1 * C + j]); }
      if constexpr (T > 2) { a2l = vfmaq_n_f32(a2l, wl, h[2 * C + j]); a2h = vfmaq_n_f32(a2h, wh, h[2 * C + j]); }
      if constexpr (T > 3) { a3l = vfmaq_n_f32(a3l, wl, h[3 * C + j]); a3h = vfmaq_n_f32(a3h, wh, h[3 * C + j]); }
      if constexpr (T > 4) { a4l = vfmaq_n_f32(a4l, wl, h[4 * C + j]); a4h = vfmaq_n_f32(a4h, wh, h[4 * C + j]); }
      if constexpr (T > 5) { a5l = vfmaq_n_f32(a5l, wl, h[5 * C + j]); a5h = vfmaq_n_f32(a5h, wh, h[5 * C + j]); }
    }
  }
#endif

  const float32x4_t slope = vdupq_n_f32(kLeakySlope);
  auto finish = [&](int u, float32x4_t zl, float32x4_t zh)
  {
    const float32x4_t al = vmaxq_f32(zl, vmulq_f32(slope, zl));
    const float32x4_t ah = vmaxq_f32(zh, vmulq_f32(slope, zh));
    if constexpr (!Last)
    {
      float* a_dst = A + size_t(t0 + u) * C;
      vst1q_f32(a_dst, al);
      vst1q_f32(a_dst + 4, ah);
    }
    if constexpr (First)
    {
      float* hs = HS + size_t(t0 + u) * C;
      vst1q_f32(hs, al);
      vst1q_f32(hs + 4, ah);
    }
    else if constexpr (Last)
    {
      const float* hs = HS + size_t(t0 + u) * C;
      float* hd = head_dst + size_t(t0 + u) * C;
      vst1q_f32(hd, vaddq_f32(vld1q_f32(hs), al));
      vst1q_f32(hd + 4, vaddq_f32(vld1q_f32(hs + 4), ah));
    }
    else
    {
      float* hs = HS + size_t(t0 + u) * C;
      vst1q_f32(hs, vaddq_f32(vld1q_f32(hs), al));
      vst1q_f32(hs + 4, vaddq_f32(vld1q_f32(hs + 4), ah));
    }
  };
  finish(0, a0l, a0h);
  if constexpr (T > 1) finish(1, a1l, a1h);
  if constexpr (T > 2) finish(2, a2l, a2h);
  if constexpr (T > 3) finish(3, a3l, a3h);
  if constexpr (T > 4) finish(4, a4l, a4h);
  if constexpr (T > 5) finish(5, a5l, a5h);
}
#undef NAMTURBO_NEON_CONV_LANE

// Sum of the 8 lanes in the exact same pairwise order as AVX2 hsum:
// ((c0+c4)+(c2+c6)) + ((c1+c5)+(c3+c7)).
NAMTURBO_FORCEINLINE float hsum8(float32x4_t lo, float32x4_t hi) noexcept
{
  const float32x4_t s = vaddq_f32(lo, hi);
  const float32x2_t p = vadd_f32(vget_low_f32(s), vget_high_f32(s));
  return vget_lane_f32(vpadd_f32(p, p), 0);
}

// Head convolution for T frames (T <= 8): 16 taps of (head weights . head_sum frame).
template <int T>
NAMTURBO_FORCEINLINE void head_tile(const float (*NAMTURBO_RESTRICT hw)[8], const float* const* NAMTURBO_RESTRICT Hh,
                                    int t0, float* NAMTURBO_RESTRICT Y) noexcept
{
  const float32x4_t z = vdupq_n_f32(0.0f);
  float32x4_t a0l = z, a0h = z;
  [[maybe_unused]] float32x4_t a1l = z, a1h = z, a2l = z, a2h = z, a3l = z, a3h = z;
  [[maybe_unused]] float32x4_t a4l = z, a4h = z, a5l = z, a5h = z, a6l = z, a6h = z, a7l = z, a7h = z;
  for (int k = 0; k < kHeadK; ++k)
  {
    const float32x4_t wkl = vld1q_f32(hw[k]);
    const float32x4_t wkh = vld1q_f32(hw[k] + 4);
    const float* NAMTURBO_RESTRICT hk = Hh[k] + size_t(t0) * C;
    a0l = vfmaq_f32(a0l, wkl, vld1q_f32(hk + 0 * C));
    a0h = vfmaq_f32(a0h, wkh, vld1q_f32(hk + 0 * C + 4));
    if constexpr (T > 1) { a1l = vfmaq_f32(a1l, wkl, vld1q_f32(hk + 1 * C)); a1h = vfmaq_f32(a1h, wkh, vld1q_f32(hk + 1 * C + 4)); }
    if constexpr (T > 2) { a2l = vfmaq_f32(a2l, wkl, vld1q_f32(hk + 2 * C)); a2h = vfmaq_f32(a2h, wkh, vld1q_f32(hk + 2 * C + 4)); }
    if constexpr (T > 3) { a3l = vfmaq_f32(a3l, wkl, vld1q_f32(hk + 3 * C)); a3h = vfmaq_f32(a3h, wkh, vld1q_f32(hk + 3 * C + 4)); }
    if constexpr (T > 4) { a4l = vfmaq_f32(a4l, wkl, vld1q_f32(hk + 4 * C)); a4h = vfmaq_f32(a4h, wkh, vld1q_f32(hk + 4 * C + 4)); }
    if constexpr (T > 5) { a5l = vfmaq_f32(a5l, wkl, vld1q_f32(hk + 5 * C)); a5h = vfmaq_f32(a5h, wkh, vld1q_f32(hk + 5 * C + 4)); }
    if constexpr (T > 6) { a6l = vfmaq_f32(a6l, wkl, vld1q_f32(hk + 6 * C)); a6h = vfmaq_f32(a6h, wkh, vld1q_f32(hk + 6 * C + 4)); }
    if constexpr (T > 7) { a7l = vfmaq_f32(a7l, wkl, vld1q_f32(hk + 7 * C)); a7h = vfmaq_f32(a7h, wkh, vld1q_f32(hk + 7 * C + 4)); }
  }
  Y[t0 + 0] = hsum8(a0l, a0h);
  if constexpr (T > 1) Y[t0 + 1] = hsum8(a1l, a1h);
  if constexpr (T > 2) Y[t0 + 2] = hsum8(a2l, a2h);
  if constexpr (T > 3) Y[t0 + 3] = hsum8(a3l, a3h);
  if constexpr (T > 4) Y[t0 + 4] = hsum8(a4l, a4h);
  if constexpr (T > 5) Y[t0 + 5] = hsum8(a5l, a5h);
  if constexpr (T > 6) Y[t0 + 6] = hsum8(a6l, a6h);
  if constexpr (T > 7) Y[t0 + 7] = hsum8(a7l, a7h);
}

// Fused stereo head convolution (1->2, 2->2): loads head_ring_ ONCE for both L and R outputs.
template <int T>
NAMTURBO_FORCEINLINE void head_tile_2oc(const float (*NAMTURBO_RESTRICT hwL)[8],
                                        const float (*NAMTURBO_RESTRICT hwR)[8],
                                        const float* const* NAMTURBO_RESTRICT Hh, int t0,
                                        float* NAMTURBO_RESTRICT out0, float* NAMTURBO_RESTRICT out1,
                                        float hbL, float hbR, float scale) noexcept
{
  const float32x4_t z = vdupq_n_f32(0.0f);
  float32x4_t l0l = z, l0h = z, r0l = z, r0h = z;
  [[maybe_unused]] float32x4_t l1l = z, l1h = z, r1l = z, r1h = z;
  [[maybe_unused]] float32x4_t l2l = z, l2h = z, r2l = z, r2h = z;
  [[maybe_unused]] float32x4_t l3l = z, l3h = z, r3l = z, r3h = z;
  for (int k = 0; k < kHeadK; ++k)
  {
    const float32x4_t wLl = vld1q_f32(hwL[k]), wLh = vld1q_f32(hwL[k] + 4);
    const float32x4_t wRl = vld1q_f32(hwR[k]), wRh = vld1q_f32(hwR[k] + 4);
    const float* NAMTURBO_RESTRICT hk = Hh[k] + size_t(t0) * C;
    {
      const float32x4_t hl = vld1q_f32(hk + 0 * C), hh = vld1q_f32(hk + 0 * C + 4);
      l0l = vfmaq_f32(l0l, wLl, hl); l0h = vfmaq_f32(l0h, wLh, hh);
      r0l = vfmaq_f32(r0l, wRl, hl); r0h = vfmaq_f32(r0h, wRh, hh);
    }
    if constexpr (T > 1)
    {
      const float32x4_t hl = vld1q_f32(hk + 1 * C), hh = vld1q_f32(hk + 1 * C + 4);
      l1l = vfmaq_f32(l1l, wLl, hl); l1h = vfmaq_f32(l1h, wLh, hh);
      r1l = vfmaq_f32(r1l, wRl, hl); r1h = vfmaq_f32(r1h, wRh, hh);
    }
    if constexpr (T > 2)
    {
      const float32x4_t hl = vld1q_f32(hk + 2 * C), hh = vld1q_f32(hk + 2 * C + 4);
      l2l = vfmaq_f32(l2l, wLl, hl); l2h = vfmaq_f32(l2h, wLh, hh);
      r2l = vfmaq_f32(r2l, wRl, hl); r2h = vfmaq_f32(r2h, wRh, hh);
    }
    if constexpr (T > 3)
    {
      const float32x4_t hl = vld1q_f32(hk + 3 * C), hh = vld1q_f32(hk + 3 * C + 4);
      l3l = vfmaq_f32(l3l, wLl, hl); l3h = vfmaq_f32(l3h, wLh, hh);
      r3l = vfmaq_f32(r3l, wRl, hl); r3h = vfmaq_f32(r3h, wRh, hh);
    }
  }
  out0[t0 + 0] = scale * (hsum8(l0l, l0h) + hbL);
  out1[t0 + 0] = scale * (hsum8(r0l, r0h) + hbR);
  if constexpr (T > 1) { out0[t0 + 1] = scale * (hsum8(l1l, l1h) + hbL); out1[t0 + 1] = scale * (hsum8(r1l, r1h) + hbR); }
  if constexpr (T > 2) { out0[t0 + 2] = scale * (hsum8(l2l, l2h) + hbL); out1[t0 + 2] = scale * (hsum8(r2l, r2h) + hbR); }
  if constexpr (T > 3) { out0[t0 + 3] = scale * (hsum8(l3l, l3h) + hbL); out1[t0 + 3] = scale * (hsum8(r3l, r3h) + hbR); }
}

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
  uint32x4_t acc = vdupq_n_u32(0);
  for (; i + 4 <= n; i += 4)
    acc = vorrq_u32(acc, vreinterpretq_u32_f32(vld1q_f32(in + i)));
  if (vmaxvq_u32(acc) != 0)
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

class A2Neon final : public A2Engine
{
public:
  explicit A2Neon(std::shared_ptr<const PackedA2Full> packed, uint32_t initial_position = 0)
    : packed_(std::move(packed))
    , initial_pos_(initial_position)
  {
    if (!packed_)
      throw std::invalid_argument("make_a2_neon: packed weights are null");
    if (!cpu_supports_simd())
      throw std::runtime_error("make_a2_neon: this CPU or OS does not support NEON");
  }

  void reset(int max_block) override { reset(max_block, true); }

  void reset(int max_block, bool prewarm) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("A2Neon::reset: max_block must be in 1..kMaxEngineBlock");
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
      throw std::invalid_argument("A2Neon::process: mono process() requires a 1->1 model");
    const float* in_ptrs[kMaxIoChannels] = {in};
    float* out_ptrs[kMaxIoChannels] = {out};
    process_multi(in_ptrs, out_ptrs, n);
  }

  void process_multi(const float* const* in, float* const* out, int n) override
  {
    if (!in || !out || n < 1 || n > M_)
      throw std::invalid_argument("A2Neon::process: n outside 1..max_block (was reset() called?)");
    ScopedNoDenormals no_denormals;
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

    // Write rechannel output directly into states_[0].ring + mirror fixup.
    {
      LayerState& S0 = states_[0];
      float* NAMTURBO_RESTRICT dst0 = S0.ring.data() + size_t(pos_ & S0.mask) * C;
      const float32x4_t rech0l = vld1q_f32(P.rechannel[0]);
      const float32x4_t rech0h = vld1q_f32(P.rechannel[0] + 4);
      if (in_ch == 1)
      {
        const float* NAMTURBO_RESTRICT in0 = in[0];
        for (int t = 0; t < n; ++t)
        {
          const float s = in0[t];
          vst1q_f32(dst0 + size_t(t) * C, vmulq_n_f32(rech0l, s));
          vst1q_f32(dst0 + size_t(t) * C + 4, vmulq_n_f32(rech0h, s));
        }
      }
      else if (in_ch == 2)
      {
        const float32x4_t rech1l = vld1q_f32(P.rechannel[1]);
        const float32x4_t rech1h = vld1q_f32(P.rechannel[1] + 4);
        const float* NAMTURBO_RESTRICT in0 = in[0];
        const float* NAMTURBO_RESTRICT in1 = in[1];
        for (int t = 0; t < n; ++t)
        {
          float32x4_t accl = vmulq_n_f32(rech0l, in0[t]);
          float32x4_t acch = vmulq_n_f32(rech0h, in0[t]);
          accl = vfmaq_n_f32(accl, rech1l, in1[t]);
          acch = vfmaq_n_f32(acch, rech1h, in1[t]);
          vst1q_f32(dst0 + size_t(t) * C, accl);
          vst1q_f32(dst0 + size_t(t) * C + 4, acch);
        }
      }
      else
      {
        for (int t = 0; t < n; ++t)
        {
          float32x4_t accl = vmulq_n_f32(rech0l, in[0][t]);
          float32x4_t acch = vmulq_n_f32(rech0h, in[0][t]);
          for (int ic = 1; ic < in_ch; ++ic)
          {
            accl = vfmaq_n_f32(accl, vld1q_f32(P.rechannel[ic]), in[ic][t]);
            acch = vfmaq_n_f32(acch, vld1q_f32(P.rechannel[ic] + 4), in[ic][t]);
          }
          vst1q_f32(dst0 + size_t(t) * C, accl);
          vst1q_f32(dst0 + size_t(t) * C + 4, acch);
        }
      }
      ring_mirror_fixup(S0.ring.data(), S0.R, S0.mask, M_, pos_, n);
    }

    run_layer<true, false>(P.layers[0], states_[0], &states_[1], in, in_ch, n);
    for (int l = 1; l < kLayers - 1; ++l)
      run_layer<false, false>(P.layers[l], states_[l], &states_[l + 1], in, in_ch, n);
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
    if (L.K == 6)
      conv_block<6, First, Last>(L, S, in, in_ch, head_dst, n);
    else
      conv_block<15, First, Last>(L, S, in, in_ch, head_dst, n);

    if constexpr (Last)
    {
      ring_mirror_fixup(head_ring_.data(), head_R_, head_mask_, M_, pos_, n);
      return;
    }

    // Direct ring-to-ring 1x1 + residual in tiles of 8 frames.
    const float* NAMTURBO_RESTRICT A = A_.data();
    const float* NAMTURBO_RESTRICT X_in = S.ring.data() + size_t(pos_ & S.mask) * C;
    float* NAMTURBO_RESTRICT X_out = S_next->ring.data() + size_t(pos_ & S_next->mask) * C;
    const float32x4_t bias_lo = vld1q_f32(L.l1x1_b);
    const float32x4_t bias_hi = vld1q_f32(L.l1x1_b + 4);
    int t = 0;
    for (; t + 8 <= n; t += 8)
      residual_tile<8>(L.l1x1, bias_lo, bias_hi, A, X_in, X_out, t);
    switch (n - t)
    {
      case 7: residual_tile<7>(L.l1x1, bias_lo, bias_hi, A, X_in, X_out, t); break;
      case 6: residual_tile<6>(L.l1x1, bias_lo, bias_hi, A, X_in, X_out, t); break;
      case 5: residual_tile<5>(L.l1x1, bias_lo, bias_hi, A, X_in, X_out, t); break;
      case 4: residual_tile<4>(L.l1x1, bias_lo, bias_hi, A, X_in, X_out, t); break;
      case 3: residual_tile<3>(L.l1x1, bias_lo, bias_hi, A, X_in, X_out, t); break;
      case 2: residual_tile<2>(L.l1x1, bias_lo, bias_hi, A, X_in, X_out, t); break;
      case 1: residual_tile<1>(L.l1x1, bias_lo, bias_hi, A, X_in, X_out, t); break;
      default: break;
    }
    ring_mirror_fixup(S_next->ring.data(), S_next->R, S_next->mask, M_, pos_, n);
  }

  template <int K, bool First, bool Last>
  void conv_block(const PackedA2FullLayer& L, const LayerState& S, const float* const* in, int in_ch,
                  float* head_dst, int n) noexcept
  {
    const float* H[K];
    for (int k = 0; k < K; ++k)
      H[k] = S.ring.data() + size_t((pos_ - uint32_t((K - 1 - k) * L.D)) & S.mask) * C;
    const float32x4_t bias_lo = vld1q_f32(L.conv_b);
    const float32x4_t bias_hi = vld1q_f32(L.conv_b + 4);
    const float32x4_t mixin0_lo = vld1q_f32(L.mixin[0]);
    const float32x4_t mixin0_hi = vld1q_f32(L.mixin[0] + 4);
    float* A = A_.data();
    float* HS = HS_.data();
    int t = 0;
    for (; t + kConvTile <= n; t += kConvTile)
      conv_tile_fused<kConvTile, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias_lo, bias_hi, mixin0_lo, mixin0_hi);
    switch (n - t)
    {
      case 4: conv_tile_fused<4, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias_lo, bias_hi, mixin0_lo, mixin0_hi); break;
      case 3: conv_tile_fused<3, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias_lo, bias_hi, mixin0_lo, mixin0_hi); break;
      case 2: conv_tile_fused<2, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias_lo, bias_hi, mixin0_lo, mixin0_hi); break;
      case 1: conv_tile_fused<1, K, First, Last>(L, H, t, in, in_ch, A, HS, head_dst, bias_lo, bias_hi, mixin0_lo, mixin0_hi); break;
      default: break;
    }
  }

  // Residual update for T frames (T <= 8): X_out[u] = X_in[u] + l1x1_b + sum_i W1_i * a_i.
  // 16 accumulators + 2 weight regs + 8 history regs = 26/32 vector registers (zero spills).
  template <int T>
  static NAMTURBO_FORCEINLINE void residual_tile(const float* NAMTURBO_RESTRICT w1,
                                                 float32x4_t bias_lo, float32x4_t bias_hi,
                                                 const float* NAMTURBO_RESTRICT A,
                                                 const float* NAMTURBO_RESTRICT X_in,
                                                 float* NAMTURBO_RESTRICT X_out, int t0) noexcept
  {
    float32x4_t a0l = bias_lo, a0h = bias_hi;
    [[maybe_unused]] float32x4_t a1l = bias_lo, a1h = bias_hi, a2l = bias_lo, a2h = bias_hi, a3l = bias_lo, a3h = bias_hi;
    [[maybe_unused]] float32x4_t a4l = bias_lo, a4h = bias_hi, a5l = bias_lo, a5h = bias_hi, a6l = bias_lo, a6h = bias_hi, a7l = bias_lo, a7h = bias_hi;
    const float* NAMTURBO_RESTRICT At = A + size_t(t0) * C;

#define NAMTURBO_NEON_RES_LANE(w_ptr, v0, v1, v2, v3, v4, v5, v6, v7, lane)  \
  do                                                                         \
  {                                                                          \
    const float32x4_t wl = vld1q_f32((w_ptr));                               \
    const float32x4_t wh = vld1q_f32((w_ptr) + 4);                           \
    a0l = vfmaq_laneq_f32(a0l, wl, (v0), (lane));                            \
    a0h = vfmaq_laneq_f32(a0h, wh, (v0), (lane));                            \
    if constexpr (T > 1) { a1l = vfmaq_laneq_f32(a1l, wl, (v1), (lane)); a1h = vfmaq_laneq_f32(a1h, wh, (v1), (lane)); } \
    if constexpr (T > 2) { a2l = vfmaq_laneq_f32(a2l, wl, (v2), (lane)); a2h = vfmaq_laneq_f32(a2h, wh, (v2), (lane)); } \
    if constexpr (T > 3) { a3l = vfmaq_laneq_f32(a3l, wl, (v3), (lane)); a3h = vfmaq_laneq_f32(a3h, wh, (v3), (lane)); } \
    if constexpr (T > 4) { a4l = vfmaq_laneq_f32(a4l, wl, (v4), (lane)); a4h = vfmaq_laneq_f32(a4h, wh, (v4), (lane)); } \
    if constexpr (T > 5) { a5l = vfmaq_laneq_f32(a5l, wl, (v5), (lane)); a5h = vfmaq_laneq_f32(a5h, wh, (v5), (lane)); } \
    if constexpr (T > 6) { a6l = vfmaq_laneq_f32(a6l, wl, (v6), (lane)); a6h = vfmaq_laneq_f32(a6h, wh, (v6), (lane)); } \
    if constexpr (T > 7) { a7l = vfmaq_laneq_f32(a7l, wl, (v7), (lane)); a7h = vfmaq_laneq_f32(a7h, wh, (v7), (lane)); } \
  } while (0)

    {
      const float32x4_t at0 = vld1q_f32(At + 0 * C);
      [[maybe_unused]] float32x4_t at1 = at0, at2 = at0, at3 = at0, at4 = at0, at5 = at0, at6 = at0, at7 = at0;
      if constexpr (T > 1) at1 = vld1q_f32(At + 1 * C);
      if constexpr (T > 2) at2 = vld1q_f32(At + 2 * C);
      if constexpr (T > 3) at3 = vld1q_f32(At + 3 * C);
      if constexpr (T > 4) at4 = vld1q_f32(At + 4 * C);
      if constexpr (T > 5) at5 = vld1q_f32(At + 5 * C);
      if constexpr (T > 6) at6 = vld1q_f32(At + 6 * C);
      if constexpr (T > 7) at7 = vld1q_f32(At + 7 * C);
      NAMTURBO_NEON_RES_LANE(w1 + 0 * C, at0, at1, at2, at3, at4, at5, at6, at7, 0);
      NAMTURBO_NEON_RES_LANE(w1 + 1 * C, at0, at1, at2, at3, at4, at5, at6, at7, 1);
      NAMTURBO_NEON_RES_LANE(w1 + 2 * C, at0, at1, at2, at3, at4, at5, at6, at7, 2);
      NAMTURBO_NEON_RES_LANE(w1 + 3 * C, at0, at1, at2, at3, at4, at5, at6, at7, 3);
    }
    {
      const float32x4_t at0 = vld1q_f32(At + 0 * C + 4);
      [[maybe_unused]] float32x4_t at1 = at0, at2 = at0, at3 = at0, at4 = at0, at5 = at0, at6 = at0, at7 = at0;
      if constexpr (T > 1) at1 = vld1q_f32(At + 1 * C + 4);
      if constexpr (T > 2) at2 = vld1q_f32(At + 2 * C + 4);
      if constexpr (T > 3) at3 = vld1q_f32(At + 3 * C + 4);
      if constexpr (T > 4) at4 = vld1q_f32(At + 4 * C + 4);
      if constexpr (T > 5) at5 = vld1q_f32(At + 5 * C + 4);
      if constexpr (T > 6) at6 = vld1q_f32(At + 6 * C + 4);
      if constexpr (T > 7) at7 = vld1q_f32(At + 7 * C + 4);
      NAMTURBO_NEON_RES_LANE(w1 + 4 * C, at0, at1, at2, at3, at4, at5, at6, at7, 0);
      NAMTURBO_NEON_RES_LANE(w1 + 5 * C, at0, at1, at2, at3, at4, at5, at6, at7, 1);
      NAMTURBO_NEON_RES_LANE(w1 + 6 * C, at0, at1, at2, at3, at4, at5, at6, at7, 2);
      NAMTURBO_NEON_RES_LANE(w1 + 7 * C, at0, at1, at2, at3, at4, at5, at6, at7, 3);
    }
#undef NAMTURBO_NEON_RES_LANE

    const float* NAMTURBO_RESTRICT xi = X_in + size_t(t0) * C;
    float* NAMTURBO_RESTRICT xo = X_out + size_t(t0) * C;
    auto store_frame = [&](int u, float32x4_t al, float32x4_t ah)
    {
      vst1q_f32(xo + size_t(u) * C,     vaddq_f32(vld1q_f32(xi + size_t(u) * C),     al));
      vst1q_f32(xo + size_t(u) * C + 4, vaddq_f32(vld1q_f32(xi + size_t(u) * C + 4), ah));
    };
    store_frame(0, a0l, a0h);
    if constexpr (T > 1) store_frame(1, a1l, a1h);
    if constexpr (T > 2) store_frame(2, a2l, a2h);
    if constexpr (T > 3) store_frame(3, a3l, a3h);
    if constexpr (T > 4) store_frame(4, a4l, a4h);
    if constexpr (T > 5) store_frame(5, a5l, a5h);
    if constexpr (T > 6) store_frame(6, a6l, a6h);
    if constexpr (T > 7) store_frame(7, a7l, a7h);
  }

  void run_head(const PackedA2Full& P, float* const* out, int n) noexcept
  {
    const float* Hh[kHeadK];
    for (int k = 0; k < kHeadK; ++k)
      Hh[k] = head_ring_.data() + size_t((pos_ - uint32_t(kHeadK - 1 - k)) & head_mask_) * C;

    if (P.out_channels == 2)
    {
      int t = 0;
      for (; t + 4 <= n; t += 4)
        head_tile_2oc<4>(P.head_w[0], P.head_w[1], Hh, t, out[0], out[1], P.head_b[0], P.head_b[1], P.head_scale);
      switch (n - t)
      {
        case 3: head_tile_2oc<3>(P.head_w[0], P.head_w[1], Hh, t, out[0], out[1], P.head_b[0], P.head_b[1], P.head_scale); break;
        case 2: head_tile_2oc<2>(P.head_w[0], P.head_w[1], Hh, t, out[0], out[1], P.head_b[0], P.head_b[1], P.head_scale); break;
        case 1: head_tile_2oc<1>(P.head_w[0], P.head_w[1], Hh, t, out[0], out[1], P.head_b[0], P.head_b[1], P.head_scale); break;
        default: break;
      }
      return;
    }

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
      const float32x4_t vscale = vdupq_n_f32(P.head_scale);
      const float32x4_t vhb = vdupq_n_f32(hb);
      int i = 0;
      for (; i + 4 <= n; i += 4)
        vst1q_f32(out_c + i, vmulq_f32(vscale, vaddq_f32(vld1q_f32(Y + i), vhb)));
      for (; i < n; ++i)
        out_c[i] = P.head_scale * (Y[i] + hb);
    }
  }

  std::shared_ptr<const PackedA2Full> packed_;
  LayerState states_[kLayers];

  int M_ = 0;
  uint32_t initial_pos_ = 0;
  uint32_t pos_ = 0;
  int silent_count_ = 0;
  bool idle_ready_ = false;
  float idle_output_[kMaxIoChannels] = {};
  int head_R_ = 0;
  uint32_t head_mask_ = 0;
  AlignedFloats head_ring_, HS_, A_, Y_;
};
} // namespace

std::unique_ptr<A2Engine> make_a2_neon_packed(std::shared_ptr<const PackedA2Full> packed, uint32_t initial_position)
{
  return std::make_unique<A2Neon>(std::move(packed), initial_position);
}

std::unique_ptr<A2Engine> make_a2_neon(const A2Weights& weights)
{
  return make_a2_neon_packed(pack_a2_full(weights), 0);
}

std::unique_ptr<A2Engine> make_a2_neon_at_position(const A2Weights& weights, uint32_t initial_position)
{
  return make_a2_neon_packed(pack_a2_full(weights), initial_position);
}
} // namespace namturbo
