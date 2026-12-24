// AArch64 NEON+FMA A2-Lite (3 channels).
//
// Layout: each 128-bit NEON register holds 4 consecutive frames of ONE channel (channel-major).
// Optimizations:
//   - Direct ring-to-ring residual: rechannel writes directly into states_[0].ring, each layer reads
//     x_old from states_[l].ring (hot in L1D from tap K-1) and writes x_new directly into
//     states_[l+1].ring + 3-channel mirror fixup (eliminates X_ and bulk ring_write copies).
//   - Layer 22 writes the final head sum directly into head_ring_ + mirror fixup.
//   - Tiled FV = 8 vectors (32 frames per tile): 24 accumulators + 2 streamed history (paired ldp q)
//     + 1 packed weight vector = 27/32 AArch64 vector registers (zero spills).
//   - 16-byte aligned weight tables (`L.W_pad4`, `L.l1x1_t`, `P.head_w_pad4`) with lane-indexed
//     `vfmaq_laneq_f32` (zero scalar-to-SIMD DUP/FMOV transfers in conv, 1x1 residual, and head).
//   - Channel-outer epilogue: in-place LeakyReLU, contiguous per-channel HS RMW (`ldp/stp q`), and
//     channel-outer 1x1 residual loading each `L.l1x1_t[o]` once per tile instead of 8x.
//   - Fused 2-output-channel head_tile_2oc for stereo (1->2, 2->2) and direct store to out[oc].
// Every lane executes the exact same FMA sequence regardless of block boundaries (bit-exact invariance).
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

// GCC's pre-RA scheduler (sched1) can hoist history loads across the 24 accumulators in FV=8
// tiles and trigger vector register spills; post-RA sched2 remains enabled.
#if defined(__GNUC__) && !defined(__clang__)
#define NAMTURBO_NO_SCHED1 __attribute__((optimize("no-schedule-insns")))
#else
#define NAMTURBO_NO_SCHED1
#endif

namespace namturbo
{
namespace
{
using engine_util::AlignedFloats;
using engine_util::next_pow2;
using engine_util::ScopedNoDenormals;

constexpr int C = 3;
constexpr float kLeakySlope = 0.01f;

struct LayerState
{
  int R = 0, stride = 0; // stride: floats between one channel's ring and the next (multiple of 4)
  uint32_t mask = 0;
  AlignedFloats ring; // C channels of `stride` floats: R slots, then Mp mirrored, then 4 spare
};

inline int round_up4(int v) noexcept { return (v + 3) & ~3; }

NAMTURBO_FORCEINLINE void copy_floats(float* NAMTURBO_RESTRICT dst, const float* NAMTURBO_RESTRICT src, int count) noexcept
{
  int i = 0;
  for (; i + 4 <= count; i += 4)
    vst1q_f32(dst + i, vld1q_f32(src + i));
  for (; i < count; ++i)
    dst[i] = src[i];
}

// Maintain the 3-channel power-of-two ring + mirrored tail after `n` samples (padded up to nv*4)
// were written directly at `ring + c * stride + (pos & mask)`.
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

// Named-register tile step macro: 3 output channels x FV frame vectors (FV in {1, 2, 4, 8}).
// Loads 16B-aligned [w0, w1, w2, 0] once via vld1q_f32 and streams history in 2-vector ldp pairs
// (24 accumulators + 2 history + 1 weight = 27/32 vector registers, zero spills on GCC & Clang).
#define NAMTURBO_LITE_NEON_STEP(j)                                             \
  do                                                                           \
  {                                                                            \
    const float* hj = h + (j) * stride;                                        \
    const float32x4_t wv = vld1q_f32(L.W_pad4[k][(j)]);                        \
    {                                                                          \
      const float32x4_t h0 = vld1q_f32(hj + 0);                                \
      [[maybe_unused]] float32x4_t h1 = h0;                                    \
      if constexpr (FV > 1) h1 = vld1q_f32(hj + 4);                            \
      a00 = vfmaq_laneq_f32(a00, h0, wv, 0);                                   \
      if constexpr (FV > 1) a01 = vfmaq_laneq_f32(a01, h1, wv, 0);             \
      a10 = vfmaq_laneq_f32(a10, h0, wv, 1);                                   \
      if constexpr (FV > 1) a11 = vfmaq_laneq_f32(a11, h1, wv, 1);             \
      a20 = vfmaq_laneq_f32(a20, h0, wv, 2);                                   \
      if constexpr (FV > 1) a21 = vfmaq_laneq_f32(a21, h1, wv, 2);             \
    }                                                                          \
    if constexpr (FV > 2)                                                      \
    {                                                                          \
      const float32x4_t h2 = vld1q_f32(hj + 8);                                \
      [[maybe_unused]] float32x4_t h3 = h2;                                    \
      if constexpr (FV > 3) h3 = vld1q_f32(hj + 12);                           \
      a02 = vfmaq_laneq_f32(a02, h2, wv, 0);                                   \
      if constexpr (FV > 3) a03 = vfmaq_laneq_f32(a03, h3, wv, 0);             \
      a12 = vfmaq_laneq_f32(a12, h2, wv, 1);                                   \
      if constexpr (FV > 3) a13 = vfmaq_laneq_f32(a13, h3, wv, 1);             \
      a22 = vfmaq_laneq_f32(a22, h2, wv, 2);                                   \
      if constexpr (FV > 3) a23 = vfmaq_laneq_f32(a23, h3, wv, 2);             \
    }                                                                          \
    if constexpr (FV > 4)                                                      \
    {                                                                          \
      const float32x4_t h4 = vld1q_f32(hj + 16);                               \
      const float32x4_t h5 = vld1q_f32(hj + 20);                               \
      a04 = vfmaq_laneq_f32(a04, h4, wv, 0);                                   \
      a05 = vfmaq_laneq_f32(a05, h5, wv, 0);                                   \
      a14 = vfmaq_laneq_f32(a14, h4, wv, 1);                                   \
      a15 = vfmaq_laneq_f32(a15, h5, wv, 1);                                   \
      a24 = vfmaq_laneq_f32(a24, h4, wv, 2);                                   \
      a25 = vfmaq_laneq_f32(a25, h5, wv, 2);                                   \
      const float32x4_t h6 = vld1q_f32(hj + 24);                               \
      const float32x4_t h7 = vld1q_f32(hj + 28);                               \
      a06 = vfmaq_laneq_f32(a06, h6, wv, 0);                                   \
      a07 = vfmaq_laneq_f32(a07, h7, wv, 0);                                   \
      a16 = vfmaq_laneq_f32(a16, h6, wv, 1);                                   \
      a17 = vfmaq_laneq_f32(a17, h7, wv, 1);                                   \
      a26 = vfmaq_laneq_f32(a26, h6, wv, 2);                                   \
      a27 = vfmaq_laneq_f32(a27, h7, wv, 2);                                   \
    }                                                                          \
  } while (0)

// One tile of FV vectors (4*FV frames, FV in {1, 2, 4, 8}) of one layer, starting at vector v0 of the block.
template <int FV, int K, bool First, bool Last>
NAMTURBO_FORCEINLINE NAMTURBO_NO_SCHED1 void layer_tile(
    const PackedA2LiteLayer& L, int stride, const float* const* NAMTURBO_RESTRICT base,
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

  const int off = v0 * 4;
  const float* NAMTURBO_RESTRICT IN0 = IN + off;
  const float mx0 = L.mixin[0][0], mx1 = L.mixin[0][1], mx2 = L.mixin[0][2];
  const float32x4_t b0 = vdupq_n_f32(L.conv_b[0]);
  const float32x4_t b1 = vdupq_n_f32(L.conv_b[1]);
  const float32x4_t b2 = vdupq_n_f32(L.conv_b[2]);

  const float32x4_t in0 = vld1q_f32(IN0 + 0);
  float32x4_t a00 = vfmaq_n_f32(b0, in0, mx0);
  float32x4_t a10 = vfmaq_n_f32(b1, in0, mx1);
  float32x4_t a20 = vfmaq_n_f32(b2, in0, mx2);
  [[maybe_unused]] float32x4_t a01 = a00, a11 = a10, a21 = a20;
  [[maybe_unused]] float32x4_t a02 = a00, a12 = a10, a22 = a20;
  [[maybe_unused]] float32x4_t a03 = a00, a13 = a10, a23 = a20;
  [[maybe_unused]] float32x4_t a04 = a00, a14 = a10, a24 = a20;
  [[maybe_unused]] float32x4_t a05 = a00, a15 = a10, a25 = a20;
  [[maybe_unused]] float32x4_t a06 = a00, a16 = a10, a26 = a20;
  [[maybe_unused]] float32x4_t a07 = a00, a17 = a10, a27 = a20;
  if constexpr (FV > 1)
  {
    const float32x4_t in1 = vld1q_f32(IN0 + 4);
    a01 = vfmaq_n_f32(b0, in1, mx0); a11 = vfmaq_n_f32(b1, in1, mx1); a21 = vfmaq_n_f32(b2, in1, mx2);
  }
  if constexpr (FV > 2)
  {
    const float32x4_t in2 = vld1q_f32(IN0 + 8);
    a02 = vfmaq_n_f32(b0, in2, mx0); a12 = vfmaq_n_f32(b1, in2, mx1); a22 = vfmaq_n_f32(b2, in2, mx2);
  }
  if constexpr (FV > 3)
  {
    const float32x4_t in3 = vld1q_f32(IN0 + 12);
    a03 = vfmaq_n_f32(b0, in3, mx0); a13 = vfmaq_n_f32(b1, in3, mx1); a23 = vfmaq_n_f32(b2, in3, mx2);
  }
  if constexpr (FV > 4)
  {
    const float32x4_t in4 = vld1q_f32(IN0 + 16);
    const float32x4_t in5 = vld1q_f32(IN0 + 20);
    a04 = vfmaq_n_f32(b0, in4, mx0); a14 = vfmaq_n_f32(b1, in4, mx1); a24 = vfmaq_n_f32(b2, in4, mx2);
    a05 = vfmaq_n_f32(b0, in5, mx0); a15 = vfmaq_n_f32(b1, in5, mx1); a25 = vfmaq_n_f32(b2, in5, mx2);
    const float32x4_t in6 = vld1q_f32(IN0 + 24);
    const float32x4_t in7 = vld1q_f32(IN0 + 28);
    a06 = vfmaq_n_f32(b0, in6, mx0); a16 = vfmaq_n_f32(b1, in6, mx1); a26 = vfmaq_n_f32(b2, in6, mx2);
    a07 = vfmaq_n_f32(b0, in7, mx0); a17 = vfmaq_n_f32(b1, in7, mx1); a27 = vfmaq_n_f32(b2, in7, mx2);
  }
  if (in_ch > 1)
  {
    for (int ic = 1; ic < in_ch; ++ic)
    {
      const float* NAMTURBO_RESTRICT INc = IN + size_t(ic) * Mp + off;
      const float m0 = L.mixin[ic][0], m1 = L.mixin[ic][1], m2 = L.mixin[ic][2];
      const float32x4_t c0 = vld1q_f32(INc + 0);
      a00 = vfmaq_n_f32(a00, c0, m0); a10 = vfmaq_n_f32(a10, c0, m1); a20 = vfmaq_n_f32(a20, c0, m2);
      if constexpr (FV > 1)
      {
        const float32x4_t c1 = vld1q_f32(INc + 4);
        a01 = vfmaq_n_f32(a01, c1, m0); a11 = vfmaq_n_f32(a11, c1, m1); a21 = vfmaq_n_f32(a21, c1, m2);
      }
      if constexpr (FV > 2)
      {
        const float32x4_t c2 = vld1q_f32(INc + 8);
        a02 = vfmaq_n_f32(a02, c2, m0); a12 = vfmaq_n_f32(a12, c2, m1); a22 = vfmaq_n_f32(a22, c2, m2);
      }
      if constexpr (FV > 3)
      {
        const float32x4_t c3 = vld1q_f32(INc + 12);
        a03 = vfmaq_n_f32(a03, c3, m0); a13 = vfmaq_n_f32(a13, c3, m1); a23 = vfmaq_n_f32(a23, c3, m2);
      }
      if constexpr (FV > 4)
      {
        const float32x4_t c4 = vld1q_f32(INc + 16);
        const float32x4_t c5 = vld1q_f32(INc + 20);
        a04 = vfmaq_n_f32(a04, c4, m0); a14 = vfmaq_n_f32(a14, c4, m1); a24 = vfmaq_n_f32(a24, c4, m2);
        a05 = vfmaq_n_f32(a05, c5, m0); a15 = vfmaq_n_f32(a15, c5, m1); a25 = vfmaq_n_f32(a25, c5, m2);
        const float32x4_t c6 = vld1q_f32(INc + 24);
        const float32x4_t c7 = vld1q_f32(INc + 28);
        a06 = vfmaq_n_f32(a06, c6, m0); a16 = vfmaq_n_f32(a16, c6, m1); a26 = vfmaq_n_f32(a26, c6, m2);
        a07 = vfmaq_n_f32(a07, c7, m0); a17 = vfmaq_n_f32(a17, c7, m1); a27 = vfmaq_n_f32(a27, c7, m2);
      }
    }
  }

  if constexpr (FV <= 2)
  {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int k = 0; k < K; ++k)
    {
      const float* NAMTURBO_RESTRICT h = base[k] + off;
      NAMTURBO_LITE_NEON_STEP(0);
      NAMTURBO_LITE_NEON_STEP(1);
      NAMTURBO_LITE_NEON_STEP(2);
    }
  }
  else
  {
    for (int k = 0; k < K; ++k)
    {
      const float* NAMTURBO_RESTRICT h = base[k] + off;
      NAMTURBO_LITE_NEON_STEP(0);
      NAMTURBO_LITE_NEON_STEP(1);
      NAMTURBO_LITE_NEON_STEP(2);
    }
  }

  // Channel-outer epilogue:
  // 1) In-place LeakyReLU on all 3 x FV accumulators (1 extra reg: slope).
  const float32x4_t slope = vdupq_n_f32(kLeakySlope);
  auto lrelu = [&](float32x4_t& z) noexcept { z = vmaxq_f32(z, vmulq_f32(slope, z)); };
  lrelu(a00); lrelu(a10); lrelu(a20);
  if constexpr (FV > 1) { lrelu(a01); lrelu(a11); lrelu(a21); }
  if constexpr (FV > 2) { lrelu(a02); lrelu(a12); lrelu(a22); }
  if constexpr (FV > 3) { lrelu(a03); lrelu(a13); lrelu(a23); }
  if constexpr (FV > 4)
  {
    lrelu(a04); lrelu(a14); lrelu(a24);
    lrelu(a05); lrelu(a15); lrelu(a25);
    lrelu(a06); lrelu(a16); lrelu(a26);
    lrelu(a07); lrelu(a17); lrelu(a27);
  }

  // 2) Channel-outer HS RMW (contiguous loads/stores emit paired ldp/stp q).
  auto update_hs_ch = [&](int c,
                          float32x4_t v0_, float32x4_t v1_, float32x4_t v2_, float32x4_t v3_,
                          float32x4_t v4_, float32x4_t v5_, float32x4_t v6_, float32x4_t v7_) noexcept
  {
    (void)v1_;
    (void)v2_;
    (void)v3_;
    (void)v4_;
    (void)v5_;
    (void)v6_;
    (void)v7_;
    float* NAMTURBO_RESTRICT hs_c = HS + c * Mp + off;
    if constexpr (First)
    {
      vst1q_f32(hs_c + 0, v0_);
      if constexpr (FV > 1) vst1q_f32(hs_c + 4,  v1_);
      if constexpr (FV > 2) vst1q_f32(hs_c + 8,  v2_);
      if constexpr (FV > 3) vst1q_f32(hs_c + 12, v3_);
      if constexpr (FV > 4)
      {
        vst1q_f32(hs_c + 16, v4_);
        vst1q_f32(hs_c + 20, v5_);
        vst1q_f32(hs_c + 24, v6_);
        vst1q_f32(hs_c + 28, v7_);
      }
    }
    else if constexpr (Last)
    {
      float* NAMTURBO_RESTRICT hd_c = head_dst + c * head_stride + off;
      vst1q_f32(hd_c + 0, vaddq_f32(vld1q_f32(hs_c + 0), v0_));
      if constexpr (FV > 1) vst1q_f32(hd_c + 4,  vaddq_f32(vld1q_f32(hs_c + 4),  v1_));
      if constexpr (FV > 2) vst1q_f32(hd_c + 8,  vaddq_f32(vld1q_f32(hs_c + 8),  v2_));
      if constexpr (FV > 3) vst1q_f32(hd_c + 12, vaddq_f32(vld1q_f32(hs_c + 12), v3_));
      if constexpr (FV > 4)
      {
        vst1q_f32(hd_c + 16, vaddq_f32(vld1q_f32(hs_c + 16), v4_));
        vst1q_f32(hd_c + 20, vaddq_f32(vld1q_f32(hs_c + 20), v5_));
        vst1q_f32(hd_c + 24, vaddq_f32(vld1q_f32(hs_c + 24), v6_));
        vst1q_f32(hd_c + 28, vaddq_f32(vld1q_f32(hs_c + 28), v7_));
      }
    }
    else
    {
      vst1q_f32(hs_c + 0, vaddq_f32(vld1q_f32(hs_c + 0), v0_));
      if constexpr (FV > 1) vst1q_f32(hs_c + 4,  vaddq_f32(vld1q_f32(hs_c + 4),  v1_));
      if constexpr (FV > 2) vst1q_f32(hs_c + 8,  vaddq_f32(vld1q_f32(hs_c + 8),  v2_));
      if constexpr (FV > 3) vst1q_f32(hs_c + 12, vaddq_f32(vld1q_f32(hs_c + 12), v3_));
      if constexpr (FV > 4)
      {
        vst1q_f32(hs_c + 16, vaddq_f32(vld1q_f32(hs_c + 16), v4_));
        vst1q_f32(hs_c + 20, vaddq_f32(vld1q_f32(hs_c + 20), v5_));
        vst1q_f32(hs_c + 24, vaddq_f32(vld1q_f32(hs_c + 24), v6_));
        vst1q_f32(hs_c + 28, vaddq_f32(vld1q_f32(hs_c + 28), v7_));
      }
    }
  };
  update_hs_ch(0, a00, a01, a02, a03, a04, a05, a06, a07);
  update_hs_ch(1, a10, a11, a12, a13, a14, a15, a16, a17);
  update_hs_ch(2, a20, a21, a22, a23, a24, a25, a26, a27);

  // 3) Channel-outer 1x1 residual: loads each packed L.l1x1_t[o] once per tile (3 Q-loads total
  // instead of 72 scalar reloads), pairs 2 vectors at a time for FMA ILP and ldp/stp q.
  if constexpr (!Last)
  {
    auto do_res_ch = [&](int o) noexcept
    {
      const float32x4_t wv = vld1q_f32(L.l1x1_t[o]);
      const float32x4_t lb = vdupq_n_f32(L.l1x1_b[o]);
      const float* NAMTURBO_RESTRICT xi = x_in + o * x_in_stride + off;
      float* NAMTURBO_RESTRICT xo = x_out + o * x_out_stride + off;

      {
        float32x4_t r0 = vfmaq_laneq_f32(lb, a00, wv, 0);
        [[maybe_unused]] float32x4_t r1 = lb;
        if constexpr (FV > 1) r1 = vfmaq_laneq_f32(lb, a01, wv, 0);
        r0 = vfmaq_laneq_f32(r0, a10, wv, 1);
        if constexpr (FV > 1) r1 = vfmaq_laneq_f32(r1, a11, wv, 1);
        r0 = vfmaq_laneq_f32(r0, a20, wv, 2);
        if constexpr (FV > 1) r1 = vfmaq_laneq_f32(r1, a21, wv, 2);
        vst1q_f32(xo + 0, vaddq_f32(vld1q_f32(xi + 0), r0));
        if constexpr (FV > 1) vst1q_f32(xo + 4, vaddq_f32(vld1q_f32(xi + 4), r1));
      }
      if constexpr (FV > 2)
      {
        float32x4_t r2 = vfmaq_laneq_f32(lb, a02, wv, 0);
        [[maybe_unused]] float32x4_t r3 = lb;
        if constexpr (FV > 3) r3 = vfmaq_laneq_f32(lb, a03, wv, 0);
        r2 = vfmaq_laneq_f32(r2, a12, wv, 1);
        if constexpr (FV > 3) r3 = vfmaq_laneq_f32(r3, a13, wv, 1);
        r2 = vfmaq_laneq_f32(r2, a22, wv, 2);
        if constexpr (FV > 3) r3 = vfmaq_laneq_f32(r3, a23, wv, 2);
        vst1q_f32(xo + 8, vaddq_f32(vld1q_f32(xi + 8), r2));
        if constexpr (FV > 3) vst1q_f32(xo + 12, vaddq_f32(vld1q_f32(xi + 12), r3));
      }
      if constexpr (FV > 4)
      {
        float32x4_t r4 = vfmaq_laneq_f32(lb, a04, wv, 0);
        float32x4_t r5 = vfmaq_laneq_f32(lb, a05, wv, 0);
        r4 = vfmaq_laneq_f32(r4, a14, wv, 1);
        r5 = vfmaq_laneq_f32(r5, a15, wv, 1);
        r4 = vfmaq_laneq_f32(r4, a24, wv, 2);
        r5 = vfmaq_laneq_f32(r5, a25, wv, 2);
        vst1q_f32(xo + 16, vaddq_f32(vld1q_f32(xi + 16), r4));
        vst1q_f32(xo + 20, vaddq_f32(vld1q_f32(xi + 20), r5));

        float32x4_t r6 = vfmaq_laneq_f32(lb, a06, wv, 0);
        float32x4_t r7 = vfmaq_laneq_f32(lb, a07, wv, 0);
        r6 = vfmaq_laneq_f32(r6, a16, wv, 1);
        r7 = vfmaq_laneq_f32(r7, a17, wv, 1);
        r6 = vfmaq_laneq_f32(r6, a26, wv, 2);
        r7 = vfmaq_laneq_f32(r7, a27, wv, 2);
        vst1q_f32(xo + 24, vaddq_f32(vld1q_f32(xi + 24), r6));
        vst1q_f32(xo + 28, vaddq_f32(vld1q_f32(xi + 28), r7));
      }
    };
    do_res_ch(0);
    do_res_ch(1);
    do_res_ch(2);
  }
}
#undef NAMTURBO_LITE_NEON_STEP

// True iff every float in in[0..n) has exact bit pattern +0.0f (0x00000000).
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

// Store 4 floats to dst[0..4) when full vector fits in [0..n), else copy exact tail.
NAMTURBO_FORCEINLINE void store_head_vec(float* NAMTURBO_RESTRICT out_c, int idx, int n, float32x4_t v) noexcept
{
  if (idx + 4 <= n)
  {
    vst1q_f32(out_c + idx, v);
  }
  else if (idx < n)
  {
    alignas(16) float tmp[4];
    vst1q_f32(tmp, v);
    std::memcpy(out_c + idx, tmp, static_cast<size_t>(n - idx) * sizeof(float));
  }
}

class A2LiteNeon final : public A2Engine
{
public:
  explicit A2LiteNeon(std::shared_ptr<const PackedA2Lite> packed, uint32_t initial_position = 0)
    : packed_(std::move(packed))
    , initial_pos_(initial_position)
  {
    if (!packed_)
      throw std::invalid_argument("make_a2_lite_neon: packed weights are null");
    if (!cpu_supports_simd())
      throw std::runtime_error("make_a2_lite_neon: this CPU or OS does not support NEON");
  }

  void reset(int max_block) override { reset(max_block, true); }

  void reset(int max_block, bool prewarm) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("A2LiteNeon::reset: max_block must be in 1..kMaxEngineBlock");
    M_ = max_block;
    Mp_ = round_up4(M_);
    pos_ = initial_pos_;
    silent_count_ = 0;
    idle_ready_ = false;
    std::fill(std::begin(idle_output_), std::end(idle_output_), 0.0f);
    for (int l = 0; l < kLayers; ++l)
    {
      const PackedA2LiteLayer& L = packed_->layers[l];
      LayerState& S = states_[l];
      S.R = next_pow2(L.lookback + Mp_);
      S.mask = static_cast<uint32_t>(S.R - 1);
      S.stride = round_up4(S.R + Mp_ + 4);
      S.ring.assign_zero(size_t(C) * S.stride);
    }
    head_R_ = next_pow2(kHeadK - 1 + Mp_);
    head_mask_ = static_cast<uint32_t>(head_R_ - 1);
    head_stride_ = round_up4(head_R_ + Mp_ + 4);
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
      throw std::invalid_argument("A2LiteNeon::process: mono process() requires a 1->1 model");
    const float* in_ptrs[kMaxIoChannels] = {in};
    float* out_ptrs[kMaxIoChannels] = {out};
    process_multi(in_ptrs, out_ptrs, n);
  }

  NAMTURBO_NO_SCHED1 void process_multi(const float* const* in, float* const* out, int n) override
  {
    if (!in || !out || n < 1 || n > M_)
      throw std::invalid_argument("A2LiteNeon::process: n outside 1..max_block (was reset() called?)");
    ScopedNoDenormals no_denormals;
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

    const int nv = (n + 3) / 4;
    float* IN = IN_.data();
    {
      for (int ic = 0; ic < in_ch; ++ic)
      {
        float* INc = IN + size_t(ic) * Mp_;
        copy_floats(INc, in[ic], n); // `out` may alias `in`: it is only written at the end
        for (int i = n; i < nv * 4; ++i)
          INc[i] = 0.0f;
      }
      LayerState& S0 = states_[0];
      const int wp0 = static_cast<int>(pos_ & S0.mask);
      float* dst0 = S0.ring.data() + wp0;
      const int st0 = S0.stride;
      if (in_ch == 1)
      {
        const float r0 = P.rechannel[0][0], r1 = P.rechannel[0][1], r2 = P.rechannel[0][2];
        for (int v = 0; v < nv; ++v)
        {
          const float32x4_t x = vld1q_f32(IN + v * 4);
          vst1q_f32(dst0 + 0 * st0 + v * 4, vmulq_n_f32(x, r0));
          vst1q_f32(dst0 + 1 * st0 + v * 4, vmulq_n_f32(x, r1));
          vst1q_f32(dst0 + 2 * st0 + v * 4, vmulq_n_f32(x, r2));
        }
      }
      else if (in_ch == 2)
      {
        for (int c = 0; c < C; ++c)
        {
          const float r0 = P.rechannel[0][c], r1 = P.rechannel[1][c];
          float* dc = dst0 + c * st0;
          for (int v = 0; v < nv; ++v)
          {
            float32x4_t acc = vmulq_n_f32(vld1q_f32(IN + v * 4), r0);
            acc = vfmaq_n_f32(acc, vld1q_f32(IN + size_t(Mp_) + v * 4), r1);
            vst1q_f32(dc + v * 4, acc);
          }
        }
      }
      else
      {
        for (int c = 0; c < C; ++c)
        {
          const float r0 = P.rechannel[0][c];
          float* dc = dst0 + c * st0;
          for (int v = 0; v < nv; ++v)
          {
            float32x4_t acc = vmulq_n_f32(vld1q_f32(IN + v * 4), r0);
            for (int ic = 1; ic < in_ch; ++ic)
              acc = vfmaq_n_f32(acc, vld1q_f32(IN + size_t(ic) * Mp_ + v * 4), P.rechannel[ic][c]);
            vst1q_f32(dc + v * 4, acc);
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
  NAMTURBO_FORCEINLINE NAMTURBO_NO_SCHED1 void run_layer(
      const PackedA2LiteLayer& L, const LayerState& S, LayerState* S_next,
      int in_ch, int n, int nv) noexcept
  {
    (void)S_next;
    // Layer 0 (First) and Layer 22 (Last) always have K == 6 in A2 architecture.
    if constexpr (First || Last)
    {
      layer_tiles<6, First, Last>(L, S, S_next, in_ch, nv);
    }
    else
    {
      if (L.K == 6)
        layer_tiles<6, First, Last>(L, S, S_next, in_ch, nv);
      else
        layer_tiles<15, First, Last>(L, S, S_next, in_ch, nv);
    }

    if constexpr (Last)
      ring_mirror_fixup_3ch(head_ring_.data(), head_R_, head_stride_, head_mask_, M_, pos_, n);
    else
      ring_mirror_fixup_3ch(S_next->ring.data(), S_next->R, S_next->stride, S_next->mask, M_, pos_, n);
  }

  template <int K, bool First, bool Last>
  NAMTURBO_FORCEINLINE NAMTURBO_NO_SCHED1 void layer_tiles(
      const PackedA2LiteLayer& L, const LayerState& S, LayerState* S_next, int in_ch, int nv) noexcept
  {
    const float* base[K];
    for (int k = 0; k < K; ++k)
      base[k] = S.ring.data() + ((pos_ - uint32_t((K - 1 - k) * L.D)) & S.mask);
    const float* x_in = S.ring.data() + (pos_ & S.mask);
    float* x_out = Last ? nullptr : (S_next->ring.data() + (pos_ & S_next->mask));
    const int x_out_stride = Last ? 0 : S_next->stride;
    float* head_dst = Last ? (head_ring_.data() + (pos_ & head_mask_)) : nullptr;

    int v = 0;
    for (; v + 8 <= nv; v += 8)
      layer_tile<8, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                    HS_.data(), Mp_, head_dst, head_stride_);
    if (v + 4 <= nv)
    {
      layer_tile<4, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                    HS_.data(), Mp_, head_dst, head_stride_);
      v += 4;
    }
    if (v + 2 <= nv)
    {
      layer_tile<2, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                    HS_.data(), Mp_, head_dst, head_stride_);
      v += 2;
    }
    if (v < nv)
    {
      layer_tile<1, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                    HS_.data(), Mp_, head_dst, head_stride_);
    }
  }

  // Head (single output channel): named float32x4_t registers, 16B-aligned head_w_pad4 with
  // lane-indexed vfmaq_laneq_f32 (zero scalar-to-SIMD DUPs), direct store to out_c.
  template <int T>
  NAMTURBO_FORCEINLINE void head_tile(const PackedA2Lite& P, int oc, const float* const* NAMTURBO_RESTRICT hb,
                                      int v0, float* NAMTURBO_RESTRICT out_c, int n) noexcept
  {
    const float32x4_t b = vdupq_n_f32(P.head_b[oc]);
    float32x4_t a0 = b;
    [[maybe_unused]] float32x4_t a1 = b, a2 = b, a3 = b, a4 = b, a5 = b, a6 = b, a7 = b;
    const int off = v0 * 4;
    for (int k = 0; k < kHeadK; ++k)
    {
      const float* NAMTURBO_RESTRICT hk = hb[k] + off;
      const float32x4_t wv = vld1q_f32(P.head_w_pad4[oc][k]);
      auto acc_ch = [&](const float* NAMTURBO_RESTRICT hj, auto lane_fn) noexcept
      {
        a0 = lane_fn(a0, vld1q_f32(hj + 0));
        if constexpr (T > 1) a1 = lane_fn(a1, vld1q_f32(hj + 4));
        if constexpr (T > 2) a2 = lane_fn(a2, vld1q_f32(hj + 8));
        if constexpr (T > 3) a3 = lane_fn(a3, vld1q_f32(hj + 12));
        if constexpr (T > 4)
        {
          a4 = lane_fn(a4, vld1q_f32(hj + 16));
          a5 = lane_fn(a5, vld1q_f32(hj + 20));
          a6 = lane_fn(a6, vld1q_f32(hj + 24));
          a7 = lane_fn(a7, vld1q_f32(hj + 28));
        }
      };
      acc_ch(hk + 0 * head_stride_, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wv, 0); });
      acc_ch(hk + 1 * head_stride_, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wv, 1); });
      acc_ch(hk + 2 * head_stride_, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wv, 2); });
    }
    const float scale = P.head_scale;
    store_head_vec(out_c, off + 0, n, vmulq_n_f32(a0, scale));
    if constexpr (T > 1) store_head_vec(out_c, off + 4,  n, vmulq_n_f32(a1, scale));
    if constexpr (T > 2) store_head_vec(out_c, off + 8,  n, vmulq_n_f32(a2, scale));
    if constexpr (T > 3) store_head_vec(out_c, off + 12, n, vmulq_n_f32(a3, scale));
    if constexpr (T > 4) store_head_vec(out_c, off + 16, n, vmulq_n_f32(a4, scale));
    if constexpr (T > 5) store_head_vec(out_c, off + 20, n, vmulq_n_f32(a5, scale));
    if constexpr (T > 6) store_head_vec(out_c, off + 24, n, vmulq_n_f32(a6, scale));
    if constexpr (T > 7) store_head_vec(out_c, off + 28, n, vmulq_n_f32(a7, scale));
  }

  // Fused 2-output-channel head (1->2, 2->2 stereo): loads head_ring_ ONCE for both L and R outputs.
  template <int T>
  NAMTURBO_FORCEINLINE void head_tile_2oc(const PackedA2Lite& P, const float* const* NAMTURBO_RESTRICT hb,
                                          int v0, float* NAMTURBO_RESTRICT out0, float* NAMTURBO_RESTRICT out1, int n) noexcept
  {
    const float32x4_t bL = vdupq_n_f32(P.head_b[0]);
    const float32x4_t bR = vdupq_n_f32(P.head_b[1]);
    float32x4_t l0 = bL, r0 = bR;
    [[maybe_unused]] float32x4_t l1 = bL, l2 = bL, l3 = bL;
    [[maybe_unused]] float32x4_t r1 = bR, r2 = bR, r3 = bR;
    const int off = v0 * 4;
    for (int k = 0; k < kHeadK; ++k)
    {
      const float* NAMTURBO_RESTRICT hk = hb[k] + off;
      const float32x4_t wL = vld1q_f32(P.head_w_pad4[0][k]);
      const float32x4_t wR = vld1q_f32(P.head_w_pad4[1][k]);
      auto acc_ch = [&](const float* NAMTURBO_RESTRICT hj, auto fnL, auto fnR) noexcept
      {
        const float32x4_t h0 = vld1q_f32(hj + 0);
        l0 = fnL(l0, h0);
        r0 = fnR(r0, h0);
        if constexpr (T > 1)
        {
          const float32x4_t h1 = vld1q_f32(hj + 4);
          l1 = fnL(l1, h1);
          r1 = fnR(r1, h1);
        }
        if constexpr (T > 2)
        {
          const float32x4_t h2 = vld1q_f32(hj + 8);
          l2 = fnL(l2, h2);
          r2 = fnR(r2, h2);
        }
        if constexpr (T > 3)
        {
          const float32x4_t h3 = vld1q_f32(hj + 12);
          l3 = fnL(l3, h3);
          r3 = fnR(r3, h3);
        }
      };
      acc_ch(hk + 0 * head_stride_,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wL, 0); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wR, 0); });
      acc_ch(hk + 1 * head_stride_,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wL, 1); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wR, 1); });
      acc_ch(hk + 2 * head_stride_,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wL, 2); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wR, 2); });
    }
    const float scale = P.head_scale;
    store_head_vec(out0, off + 0, n, vmulq_n_f32(l0, scale));
    store_head_vec(out1, off + 0, n, vmulq_n_f32(r0, scale));
    if constexpr (T > 1)
    {
      store_head_vec(out0, off + 4, n, vmulq_n_f32(l1, scale));
      store_head_vec(out1, off + 4, n, vmulq_n_f32(r1, scale));
    }
    if constexpr (T > 2)
    {
      store_head_vec(out0, off + 8, n, vmulq_n_f32(l2, scale));
      store_head_vec(out1, off + 8, n, vmulq_n_f32(r2, scale));
    }
    if constexpr (T > 3)
    {
      store_head_vec(out0, off + 12, n, vmulq_n_f32(l3, scale));
      store_head_vec(out1, off + 12, n, vmulq_n_f32(r3, scale));
    }
  }

  void run_head(const PackedA2Lite& P, float* const* out, int n, int nv) noexcept
  {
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

std::unique_ptr<A2Engine> make_a2_lite_neon_packed(std::shared_ptr<const PackedA2Lite> packed, uint32_t initial_position)
{
  return std::make_unique<A2LiteNeon>(std::move(packed), initial_position);
}

std::unique_ptr<A2Engine> make_a2_lite_neon(const A2Weights& weights)
{
  return make_a2_lite_neon_packed(pack_a2_lite(weights), 0);
}

std::unique_ptr<A2Engine> make_a2_lite_neon_at_position(const A2Weights& weights, uint32_t initial_position)
{
  return make_a2_lite_neon_packed(pack_a2_lite(weights), initial_position);
}
} // namespace namturbo
