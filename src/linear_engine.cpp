#include "linear_engine.h"
#include "arch.h"
#include "engine_util.h"

#if defined(NAMTURBO_ARCH_X86)
  #include <immintrin.h>
#elif defined(NAMTURBO_ARCH_ARM64)
  #include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace namturbo
{
namespace
{
constexpr int kDirectThreshold = 512;
constexpr int kPartBlock = 256;
constexpr int kFftSize = kPartBlock * 2; // 512 real samples
constexpr int kHalfFft = kFftSize / 2;   // 256 complex bins (packed RFFT)
constexpr double kPi = 3.14159265358979323846;

// Output-vectorized broadcast-tap Direct FIR:
// Computes out[0..n) = (accumulate ? out[i] : 0) + bias + sum_{k=0}^{L-1} h_rev[k] * x_base[i + k]
// (optionally adding tail[0..n) when tail != nullptr).
// Keeps up to 32 outputs (4 x __m256) in registers across all taps: zero horizontal sums, 4x weight reuse.
NAMTURBO_FORCEINLINE NAMTURBO_NO_SCHED1 void fir_direct_avx2(const float* NAMTURBO_RESTRICT h_rev, int head_len,
                                          const float* NAMTURBO_RESTRICT x_base, float* NAMTURBO_RESTRICT out,
                                          int n, float bias, const float* NAMTURBO_RESTRICT tail, bool accumulate) noexcept
{
  int i = 0;
#if defined(NAMTURBO_ARCH_X86)
  const __m256 vbias = _mm256_set1_ps(bias);

  for (; i + 32 <= n; i += 32)
  {
    __m256 a0 = vbias, a1 = vbias, a2 = vbias, a3 = vbias;
    if (accumulate)
    {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(out + i));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(out + i + 8));
      a2 = _mm256_add_ps(a2, _mm256_loadu_ps(out + i + 16));
      a3 = _mm256_add_ps(a3, _mm256_loadu_ps(out + i + 24));
    }
    if (tail)
    {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(tail + i));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(tail + i + 8));
      a2 = _mm256_add_ps(a2, _mm256_loadu_ps(tail + i + 16));
      a3 = _mm256_add_ps(a3, _mm256_loadu_ps(tail + i + 24));
    }
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    for (int k = 0; k < head_len; ++k)
    {
      const __m256 hk = _mm256_broadcast_ss(h_rev + k);
      const float* xk = xi + k;
      a0 = _mm256_fmadd_ps(hk, _mm256_loadu_ps(xk),      a0);
      a1 = _mm256_fmadd_ps(hk, _mm256_loadu_ps(xk + 8),  a1);
      a2 = _mm256_fmadd_ps(hk, _mm256_loadu_ps(xk + 16), a2);
      a3 = _mm256_fmadd_ps(hk, _mm256_loadu_ps(xk + 24), a3);
    }
    _mm256_storeu_ps(out + i,      a0);
    _mm256_storeu_ps(out + i + 8,  a1);
    _mm256_storeu_ps(out + i + 16, a2);
    _mm256_storeu_ps(out + i + 24, a3);
  }

  for (; i + 16 <= n; i += 16)
  {
    __m256 a0 = vbias, a1 = vbias;
    if (accumulate)
    {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(out + i));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(out + i + 8));
    }
    if (tail)
    {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(tail + i));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(tail + i + 8));
    }
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    for (int k = 0; k < head_len; ++k)
    {
      const __m256 hk = _mm256_broadcast_ss(h_rev + k);
      const float* xk = xi + k;
      a0 = _mm256_fmadd_ps(hk, _mm256_loadu_ps(xk),     a0);
      a1 = _mm256_fmadd_ps(hk, _mm256_loadu_ps(xk + 8), a1);
    }
    _mm256_storeu_ps(out + i,     a0);
    _mm256_storeu_ps(out + i + 8, a1);
  }

  for (; i + 8 <= n; i += 8)
  {
    __m256 a0 = vbias;
    if (accumulate) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(out + i));
    if (tail)       a0 = _mm256_add_ps(a0, _mm256_loadu_ps(tail + i));
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    for (int k = 0; k < head_len; ++k)
      a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h_rev + k), _mm256_loadu_ps(xi + k), a0);
    _mm256_storeu_ps(out + i, a0);
  }
#elif defined(NAMTURBO_ARCH_ARM64)
  const float32x4_t vbias = vdupq_n_f32(bias);

  // Register-carried 4-tap sliding window (vextq_f32 + vfmaq_laneq_f32):
  // loads 1 new data vector + 1 weight vector per 4 taps instead of 16 unaligned loads.
  for (; i + 16 <= n; i += 16)
  {
    float32x4_t a0 = vbias, a1 = vbias, a2 = vbias, a3 = vbias;
    if (accumulate)
    {
      a0 = vaddq_f32(a0, vld1q_f32(out + i));
      a1 = vaddq_f32(a1, vld1q_f32(out + i + 4));
      a2 = vaddq_f32(a2, vld1q_f32(out + i + 8));
      a3 = vaddq_f32(a3, vld1q_f32(out + i + 12));
    }
    if (tail)
    {
      a0 = vaddq_f32(a0, vld1q_f32(tail + i));
      a1 = vaddq_f32(a1, vld1q_f32(tail + i + 4));
      a2 = vaddq_f32(a2, vld1q_f32(tail + i + 8));
      a3 = vaddq_f32(a3, vld1q_f32(tail + i + 12));
    }
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    int k = 0;
    if (head_len >= 4)
    {
      float32x4_t x0 = vld1q_f32(xi);
      float32x4_t x1 = vld1q_f32(xi + 4);
      float32x4_t x2 = vld1q_f32(xi + 8);
      float32x4_t x3 = vld1q_f32(xi + 12);
      for (; k + 4 <= head_len; k += 4)
      {
        const float32x4_t x4 = vld1q_f32(xi + k + 16);
        const float32x4_t hv = vld1q_f32(h_rev + k);
        a0 = vfmaq_laneq_f32(a0, x0, hv, 0);
        a1 = vfmaq_laneq_f32(a1, x1, hv, 0);
        a2 = vfmaq_laneq_f32(a2, x2, hv, 0);
        a3 = vfmaq_laneq_f32(a3, x3, hv, 0);

        a0 = vfmaq_laneq_f32(a0, vextq_f32(x0, x1, 1), hv, 1);
        a1 = vfmaq_laneq_f32(a1, vextq_f32(x1, x2, 1), hv, 1);
        a2 = vfmaq_laneq_f32(a2, vextq_f32(x2, x3, 1), hv, 1);
        a3 = vfmaq_laneq_f32(a3, vextq_f32(x3, x4, 1), hv, 1);

        a0 = vfmaq_laneq_f32(a0, vextq_f32(x0, x1, 2), hv, 2);
        a1 = vfmaq_laneq_f32(a1, vextq_f32(x1, x2, 2), hv, 2);
        a2 = vfmaq_laneq_f32(a2, vextq_f32(x2, x3, 2), hv, 2);
        a3 = vfmaq_laneq_f32(a3, vextq_f32(x3, x4, 2), hv, 2);

        a0 = vfmaq_laneq_f32(a0, vextq_f32(x0, x1, 3), hv, 3);
        a1 = vfmaq_laneq_f32(a1, vextq_f32(x1, x2, 3), hv, 3);
        a2 = vfmaq_laneq_f32(a2, vextq_f32(x2, x3, 3), hv, 3);
        a3 = vfmaq_laneq_f32(a3, vextq_f32(x3, x4, 3), hv, 3);

        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
    for (; k < head_len; ++k)
    {
      const float hk = h_rev[k];
      const float* xk = xi + k;
      a0 = vfmaq_n_f32(a0, vld1q_f32(xk),      hk);
      a1 = vfmaq_n_f32(a1, vld1q_f32(xk + 4),  hk);
      a2 = vfmaq_n_f32(a2, vld1q_f32(xk + 8),  hk);
      a3 = vfmaq_n_f32(a3, vld1q_f32(xk + 12), hk);
    }
    vst1q_f32(out + i,      a0);
    vst1q_f32(out + i + 4,  a1);
    vst1q_f32(out + i + 8,  a2);
    vst1q_f32(out + i + 12, a3);
  }

  for (; i + 4 <= n; i += 4)
  {
    float32x4_t a0 = vbias;
    if (accumulate) a0 = vaddq_f32(a0, vld1q_f32(out + i));
    if (tail)       a0 = vaddq_f32(a0, vld1q_f32(tail + i));
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    int k = 0;
    if (head_len >= 4)
    {
      float32x4_t x0 = vld1q_f32(xi);
      for (; k + 4 <= head_len; k += 4)
      {
        const float32x4_t x1 = vld1q_f32(xi + k + 4);
        const float32x4_t hv = vld1q_f32(h_rev + k);
        a0 = vfmaq_laneq_f32(a0, x0, hv, 0);
        a0 = vfmaq_laneq_f32(a0, vextq_f32(x0, x1, 1), hv, 1);
        a0 = vfmaq_laneq_f32(a0, vextq_f32(x0, x1, 2), hv, 2);
        a0 = vfmaq_laneq_f32(a0, vextq_f32(x0, x1, 3), hv, 3);
        x0 = x1;
      }
    }
    for (; k < head_len; ++k)
      a0 = vfmaq_n_f32(a0, vld1q_f32(xi + k), h_rev[k]);
    vst1q_f32(out + i, a0);
  }
#endif

  for (; i < n; ++i)
  {
    float s = bias + (accumulate ? out[i] : 0.0f) + (tail ? tail[i] : 0.0f);
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    for (int k = 0; k < head_len; ++k)
      s += h_rev[k] * xi[k];
    out[i] = s;
  }
}

// Fused 1->2 stereo broadcast-tap Direct FIR: loads each x vector ONCE for both L and R outputs.
NAMTURBO_FORCEINLINE NAMTURBO_NO_SCHED1 void fir_direct_1to2_avx2(const float* NAMTURBO_RESTRICT h0, const float* NAMTURBO_RESTRICT h1,
                                               int head_len, const float* NAMTURBO_RESTRICT x_base,
                                               float* NAMTURBO_RESTRICT out0, float* NAMTURBO_RESTRICT out1,
                                               int n, float bias0, float bias1,
                                               const float* NAMTURBO_RESTRICT tail0, const float* NAMTURBO_RESTRICT tail1) noexcept
{
  int i = 0;
#if defined(NAMTURBO_ARCH_X86)
  const __m256 vb0 = _mm256_set1_ps(bias0);
  const __m256 vb1 = _mm256_set1_ps(bias1);

  for (; i + 16 <= n; i += 16)
  {
    __m256 l0 = vb0, l1 = vb0, r0 = vb1, r1 = vb1;
    if (tail0)
    {
      l0 = _mm256_add_ps(l0, _mm256_loadu_ps(tail0 + i));
      l1 = _mm256_add_ps(l1, _mm256_loadu_ps(tail0 + i + 8));
      r0 = _mm256_add_ps(r0, _mm256_loadu_ps(tail1 + i));
      r1 = _mm256_add_ps(r1, _mm256_loadu_ps(tail1 + i + 8));
    }
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    for (int k = 0; k < head_len; ++k)
    {
      const __m256 x0 = _mm256_loadu_ps(xi + k);
      const __m256 x1 = _mm256_loadu_ps(xi + k + 8);
      const __m256 wl = _mm256_broadcast_ss(h0 + k);
      const __m256 wr = _mm256_broadcast_ss(h1 + k);
      l0 = _mm256_fmadd_ps(wl, x0, l0);
      l1 = _mm256_fmadd_ps(wl, x1, l1);
      r0 = _mm256_fmadd_ps(wr, x0, r0);
      r1 = _mm256_fmadd_ps(wr, x1, r1);
    }
    _mm256_storeu_ps(out0 + i,     l0);
    _mm256_storeu_ps(out0 + i + 8, l1);
    _mm256_storeu_ps(out1 + i,     r0);
    _mm256_storeu_ps(out1 + i + 8, r1);
  }

  for (; i + 8 <= n; i += 8)
  {
    __m256 l0 = vb0, r0 = vb1;
    if (tail0)
    {
      l0 = _mm256_add_ps(l0, _mm256_loadu_ps(tail0 + i));
      r0 = _mm256_add_ps(r0, _mm256_loadu_ps(tail1 + i));
    }
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    for (int k = 0; k < head_len; ++k)
    {
      const __m256 x0 = _mm256_loadu_ps(xi + k);
      l0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + k), x0, l0);
      r0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h1 + k), x0, r0);
    }
    _mm256_storeu_ps(out0 + i, l0);
    _mm256_storeu_ps(out1 + i, r0);
  }
#elif defined(NAMTURBO_ARCH_ARM64)
  const float32x4_t vb0 = vdupq_n_f32(bias0);
  const float32x4_t vb1 = vdupq_n_f32(bias1);

  for (; i + 16 <= n; i += 16)
  {
    float32x4_t l0 = vb0, l1 = vb0, l2 = vb0, l3 = vb0;
    float32x4_t r0 = vb1, r1 = vb1, r2 = vb1, r3 = vb1;
    if (tail0)
    {
      l0 = vaddq_f32(l0, vld1q_f32(tail0 + i));
      l1 = vaddq_f32(l1, vld1q_f32(tail0 + i + 4));
      l2 = vaddq_f32(l2, vld1q_f32(tail0 + i + 8));
      l3 = vaddq_f32(l3, vld1q_f32(tail0 + i + 12));
      r0 = vaddq_f32(r0, vld1q_f32(tail1 + i));
      r1 = vaddq_f32(r1, vld1q_f32(tail1 + i + 4));
      r2 = vaddq_f32(r2, vld1q_f32(tail1 + i + 8));
      r3 = vaddq_f32(r3, vld1q_f32(tail1 + i + 12));
    }
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    int k = 0;
    if (head_len >= 4)
    {
      float32x4_t x0 = vld1q_f32(xi);
      float32x4_t x1 = vld1q_f32(xi + 4);
      float32x4_t x2 = vld1q_f32(xi + 8);
      float32x4_t x3 = vld1q_f32(xi + 12);
      for (; k + 4 <= head_len; k += 4)
      {
        const float32x4_t x4 = vld1q_f32(xi + k + 16);
        const float32x4_t h0v = vld1q_f32(h0 + k);
        const float32x4_t h1v = vld1q_f32(h1 + k);

        l0 = vfmaq_laneq_f32(l0, x0, h0v, 0);
        l1 = vfmaq_laneq_f32(l1, x1, h0v, 0);
        l2 = vfmaq_laneq_f32(l2, x2, h0v, 0);
        l3 = vfmaq_laneq_f32(l3, x3, h0v, 0);
        r0 = vfmaq_laneq_f32(r0, x0, h1v, 0);
        r1 = vfmaq_laneq_f32(r1, x1, h1v, 0);
        r2 = vfmaq_laneq_f32(r2, x2, h1v, 0);
        r3 = vfmaq_laneq_f32(r3, x3, h1v, 0);

        {
          const float32x4_t s0 = vextq_f32(x0, x1, 1);
          const float32x4_t s1 = vextq_f32(x1, x2, 1);
          const float32x4_t s2 = vextq_f32(x2, x3, 1);
          const float32x4_t s3 = vextq_f32(x3, x4, 1);
          l0 = vfmaq_laneq_f32(l0, s0, h0v, 1);
          l1 = vfmaq_laneq_f32(l1, s1, h0v, 1);
          l2 = vfmaq_laneq_f32(l2, s2, h0v, 1);
          l3 = vfmaq_laneq_f32(l3, s3, h0v, 1);
          r0 = vfmaq_laneq_f32(r0, s0, h1v, 1);
          r1 = vfmaq_laneq_f32(r1, s1, h1v, 1);
          r2 = vfmaq_laneq_f32(r2, s2, h1v, 1);
          r3 = vfmaq_laneq_f32(r3, s3, h1v, 1);
        }
        {
          const float32x4_t s0 = vextq_f32(x0, x1, 2);
          const float32x4_t s1 = vextq_f32(x1, x2, 2);
          const float32x4_t s2 = vextq_f32(x2, x3, 2);
          const float32x4_t s3 = vextq_f32(x3, x4, 2);
          l0 = vfmaq_laneq_f32(l0, s0, h0v, 2);
          l1 = vfmaq_laneq_f32(l1, s1, h0v, 2);
          l2 = vfmaq_laneq_f32(l2, s2, h0v, 2);
          l3 = vfmaq_laneq_f32(l3, s3, h0v, 2);
          r0 = vfmaq_laneq_f32(r0, s0, h1v, 2);
          r1 = vfmaq_laneq_f32(r1, s1, h1v, 2);
          r2 = vfmaq_laneq_f32(r2, s2, h1v, 2);
          r3 = vfmaq_laneq_f32(r3, s3, h1v, 2);
        }
        {
          const float32x4_t s0 = vextq_f32(x0, x1, 3);
          const float32x4_t s1 = vextq_f32(x1, x2, 3);
          const float32x4_t s2 = vextq_f32(x2, x3, 3);
          const float32x4_t s3 = vextq_f32(x3, x4, 3);
          l0 = vfmaq_laneq_f32(l0, s0, h0v, 3);
          l1 = vfmaq_laneq_f32(l1, s1, h0v, 3);
          l2 = vfmaq_laneq_f32(l2, s2, h0v, 3);
          l3 = vfmaq_laneq_f32(l3, s3, h0v, 3);
          r0 = vfmaq_laneq_f32(r0, s0, h1v, 3);
          r1 = vfmaq_laneq_f32(r1, s1, h1v, 3);
          r2 = vfmaq_laneq_f32(r2, s2, h1v, 3);
          r3 = vfmaq_laneq_f32(r3, s3, h1v, 3);
        }

        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
    for (; k < head_len; ++k)
    {
      const float* xk = xi + k;
      const float32x4_t x0 = vld1q_f32(xk);
      const float32x4_t x1 = vld1q_f32(xk + 4);
      const float32x4_t x2 = vld1q_f32(xk + 8);
      const float32x4_t x3 = vld1q_f32(xk + 12);
      const float wl = h0[k];
      const float wr = h1[k];
      l0 = vfmaq_n_f32(l0, x0, wl);
      l1 = vfmaq_n_f32(l1, x1, wl);
      l2 = vfmaq_n_f32(l2, x2, wl);
      l3 = vfmaq_n_f32(l3, x3, wl);
      r0 = vfmaq_n_f32(r0, x0, wr);
      r1 = vfmaq_n_f32(r1, x1, wr);
      r2 = vfmaq_n_f32(r2, x2, wr);
      r3 = vfmaq_n_f32(r3, x3, wr);
    }
    vst1q_f32(out0 + i,      l0);
    vst1q_f32(out0 + i + 4,  l1);
    vst1q_f32(out0 + i + 8,  l2);
    vst1q_f32(out0 + i + 12, l3);
    vst1q_f32(out1 + i,      r0);
    vst1q_f32(out1 + i + 4,  r1);
    vst1q_f32(out1 + i + 8,  r2);
    vst1q_f32(out1 + i + 12, r3);
  }

  for (; i + 4 <= n; i += 4)
  {
    float32x4_t l0 = vb0, r0 = vb1;
    if (tail0)
    {
      l0 = vaddq_f32(l0, vld1q_f32(tail0 + i));
      r0 = vaddq_f32(r0, vld1q_f32(tail1 + i));
    }
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    int k = 0;
    if (head_len >= 4)
    {
      float32x4_t x0 = vld1q_f32(xi);
      for (; k + 4 <= head_len; k += 4)
      {
        const float32x4_t x1 = vld1q_f32(xi + k + 4);
        const float32x4_t h0v = vld1q_f32(h0 + k);
        const float32x4_t h1v = vld1q_f32(h1 + k);
        l0 = vfmaq_laneq_f32(l0, x0, h0v, 0);
        r0 = vfmaq_laneq_f32(r0, x0, h1v, 0);
        const float32x4_t s1 = vextq_f32(x0, x1, 1);
        l0 = vfmaq_laneq_f32(l0, s1, h0v, 1);
        r0 = vfmaq_laneq_f32(r0, s1, h1v, 1);
        const float32x4_t s2 = vextq_f32(x0, x1, 2);
        l0 = vfmaq_laneq_f32(l0, s2, h0v, 2);
        r0 = vfmaq_laneq_f32(r0, s2, h1v, 2);
        const float32x4_t s3 = vextq_f32(x0, x1, 3);
        l0 = vfmaq_laneq_f32(l0, s3, h0v, 3);
        r0 = vfmaq_laneq_f32(r0, s3, h1v, 3);
        x0 = x1;
      }
    }
    for (; k < head_len; ++k)
    {
      const float32x4_t x0 = vld1q_f32(xi + k);
      l0 = vfmaq_n_f32(l0, x0, h0[k]);
      r0 = vfmaq_n_f32(r0, x0, h1[k]);
    }
    vst1q_f32(out0 + i, l0);
    vst1q_f32(out1 + i, r0);
  }
#endif

  for (; i < n; ++i)
  {
    float sl = bias0 + (tail0 ? tail0[i] : 0.0f);
    float sr = bias1 + (tail1 ? tail1[i] : 0.0f);
    const float* NAMTURBO_RESTRICT xi = x_base + i;
    for (int k = 0; k < head_len; ++k)
    {
      const float x = xi[k];
      sl += h0[k] * x;
      sr += h1[k] * x;
    }
    out0[i] = sl;
    out1[i] = sr;
  }
}

// 256-point AVX2 Radix-4 Real-to-Complex FFT for 512 real samples (packed spectrum:
// re[0] = DC, im[0] = Nyquist, re/im[1..255] = bins 1..255).
// Inverse transform is unscaled (kernel partitions are pre-scaled by 1/256) and writes
// directly to the 256-sample Overlap-Save tail output.
#if defined(_MSC_VER)
  #pragma warning(push)
  #pragma warning(disable : 4324)
#endif
struct alignas(64) RealFft512
{
  int bitrev[kHalfFft]{};

  // Prepacked contiguous radix-4 twiddles for stages q = 4 (len 16), q = 16 (len 64), q = 64 (len 256).
  alignas(64) float s1_w1r[4]{},  s1_w1i[4]{},  s1_w2r[4]{},  s1_w2i[4]{},  s1_w3r[4]{},  s1_w3i[4]{};
  alignas(64) float s2_w1r[16]{}, s2_w1i[16]{}, s2_w2r[16]{}, s2_w2i[16]{}, s2_w3r[16]{}, s2_w3i[16]{};
  alignas(64) float s3_w1r[64]{}, s3_w1i[64]{}, s3_w2r[64]{}, s3_w2i[64]{}, s3_w3r[64]{}, s3_w3i[64]{};

  // Real-to-complex unpack/pack twiddles W_k = exp(-j * 2*pi*k / 512) for k = 0..128.
  alignas(64) float rtw_re[kHalfFft / 2 + 1]{};
  alignas(64) float rtw_im[kHalfFft / 2 + 1]{};

  RealFft512() noexcept
  {
    for (int i = 0; i < kHalfFft; ++i)
      bitrev[i] = ((i & 3) << 6) | (((i >> 2) & 3) << 4) | (((i >> 4) & 3) << 2) | ((i >> 6) & 3);

    auto fill_stage = [](int q, float* w1r, float* w1i, float* w2r, float* w2i, float* w3r, float* w3i)
    {
      const double len = static_cast<double>(4 * q);
      for (int j = 0; j < q; ++j)
      {
        const double a1 = -2.0 * kPi * static_cast<double>(j) / len;
        w1r[j] = static_cast<float>(std::cos(a1)); w1i[j] = static_cast<float>(std::sin(a1));
        w2r[j] = static_cast<float>(std::cos(2.0 * a1)); w2i[j] = static_cast<float>(std::sin(2.0 * a1));
        w3r[j] = static_cast<float>(std::cos(3.0 * a1)); w3i[j] = static_cast<float>(std::sin(3.0 * a1));
      }
    };
    fill_stage(4,  s1_w1r, s1_w1i, s1_w2r, s1_w2i, s1_w3r, s1_w3i);
    fill_stage(16, s2_w1r, s2_w1i, s2_w2r, s2_w2i, s2_w3r, s2_w3i);
    fill_stage(64, s3_w1r, s3_w1i, s3_w2r, s3_w2i, s3_w3r, s3_w3i);

    for (int k = 0; k <= kHalfFft / 2; ++k)
    {
      const double a = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(kFftSize);
      rtw_re[k] = static_cast<float>(std::cos(a));
      rtw_im[k] = static_cast<float>(std::sin(a));
    }
  }

  template <bool Inverse>
  NAMTURBO_FORCEINLINE void fft256(float* NAMTURBO_RESTRICT re, float* NAMTURBO_RESTRICT im) const noexcept
  {
    // Base-4 digit reversal
    for (int i = 0; i < kHalfFft; ++i)
    {
      const int j = bitrev[i];
      if (i < j)
      {
        std::swap(re[i], re[j]);
        std::swap(im[i], im[j]);
      }
    }

    // Stage 0: len = 4, q = 1 (all twiddles = 1) — vectorized 4 butterflies (16 floats) per step.
#if defined(NAMTURBO_ARCH_X86)
    for (int i = 0; i < kHalfFft; i += 16)
    {
      __m128 ar = _mm_load_ps(re + i),      br = _mm_load_ps(re + i + 4);
      __m128 cr = _mm_load_ps(re + i + 8),  dr = _mm_load_ps(re + i + 12);
      __m128 ai = _mm_load_ps(im + i),      bi = _mm_load_ps(im + i + 4);
      __m128 ci = _mm_load_ps(im + i + 8),  di = _mm_load_ps(im + i + 12);
      _MM_TRANSPOSE4_PS(ar, br, cr, dr);
      _MM_TRANSPOSE4_PS(ai, bi, ci, di);

      const __m128 t0r = _mm_add_ps(ar, cr), t0i = _mm_add_ps(ai, ci);
      const __m128 t1r = _mm_sub_ps(ar, cr), t1i = _mm_sub_ps(ai, ci);
      const __m128 t2r = _mm_add_ps(br, dr), t2i = _mm_add_ps(bi, di);
      const __m128 t3r = _mm_sub_ps(br, dr), t3i = _mm_sub_ps(bi, di);

      __m128 y0r = _mm_add_ps(t0r, t2r), y0i = _mm_add_ps(t0i, t2i);
      __m128 y2r = _mm_sub_ps(t0r, t2r), y2i = _mm_sub_ps(t0i, t2i);
      __m128 y1r, y1i, y3r, y3i;
      if constexpr (!Inverse)
      {
        y1r = _mm_add_ps(t1r, t3i); y1i = _mm_sub_ps(t1i, t3r);
        y3r = _mm_sub_ps(t1r, t3i); y3i = _mm_add_ps(t1i, t3r);
      }
      else
      {
        y1r = _mm_sub_ps(t1r, t3i); y1i = _mm_add_ps(t1i, t3r);
        y3r = _mm_add_ps(t1r, t3i); y3i = _mm_sub_ps(t1i, t3r);
      }
      _MM_TRANSPOSE4_PS(y0r, y1r, y2r, y3r);
      _MM_TRANSPOSE4_PS(y0i, y1i, y2i, y3i);
      _mm_store_ps(re + i,      y0r); _mm_store_ps(re + i + 4,  y1r);
      _mm_store_ps(re + i + 8,  y2r); _mm_store_ps(re + i + 12, y3r);
      _mm_store_ps(im + i,      y0i); _mm_store_ps(im + i + 4,  y1i);
      _mm_store_ps(im + i + 8,  y2i); _mm_store_ps(im + i + 12, y3i);
    }
#elif defined(NAMTURBO_ARCH_ARM64)
    for (int i = 0; i < kHalfFft; i += 16)
    {
      const float32x4x4_t vr = vld4q_f32(re + i);
      const float32x4x4_t vi = vld4q_f32(im + i);
      const float32x4_t t0r = vaddq_f32(vr.val[0], vr.val[2]), t0i = vaddq_f32(vi.val[0], vi.val[2]);
      const float32x4_t t1r = vsubq_f32(vr.val[0], vr.val[2]), t1i = vsubq_f32(vi.val[0], vi.val[2]);
      const float32x4_t t2r = vaddq_f32(vr.val[1], vr.val[3]), t2i = vaddq_f32(vi.val[1], vi.val[3]);
      const float32x4_t t3r = vsubq_f32(vr.val[1], vr.val[3]), t3i = vsubq_f32(vi.val[1], vi.val[3]);
      float32x4x4_t yr, yi;
      yr.val[0] = vaddq_f32(t0r, t2r); yi.val[0] = vaddq_f32(t0i, t2i);
      yr.val[2] = vsubq_f32(t0r, t2r); yi.val[2] = vsubq_f32(t0i, t2i);
      if constexpr (!Inverse)
      {
        yr.val[1] = vaddq_f32(t1r, t3i); yi.val[1] = vsubq_f32(t1i, t3r);
        yr.val[3] = vsubq_f32(t1r, t3i); yi.val[3] = vaddq_f32(t1i, t3r);
      }
      else
      {
        yr.val[1] = vsubq_f32(t1r, t3i); yi.val[1] = vaddq_f32(t1i, t3r);
        yr.val[3] = vaddq_f32(t1r, t3i); yi.val[3] = vsubq_f32(t1i, t3r);
      }
      vst4q_f32(re + i, yr);
      vst4q_f32(im + i, yi);
    }
#else
    for (int i = 0; i < kHalfFft; i += 4)
    {
      const float a_r = re[i], a_i = im[i];
      const float b_r = re[i + 1], b_i = im[i + 1];
      const float c_r = re[i + 2], c_i = im[i + 2];
      const float d_r = re[i + 3], d_i = im[i + 3];
      const float t0_r = a_r + c_r, t0_i = a_i + c_i;
      const float t1_r = a_r - c_r, t1_i = a_i - c_i;
      const float t2_r = b_r + d_r, t2_i = b_i + d_i;
      const float t3_r = b_r - d_r, t3_i = b_i - d_i;
      re[i]     = t0_r + t2_r; im[i]     = t0_i + t2_i;
      re[i + 2] = t0_r - t2_r; im[i + 2] = t0_i - t2_i;
      if constexpr (!Inverse)
      {
        re[i + 1] = t1_r + t3_i; im[i + 1] = t1_i - t3_r;
        re[i + 3] = t1_r - t3_i; im[i + 3] = t1_i + t3_r;
      }
      else
      {
        re[i + 1] = t1_r - t3_i; im[i + 1] = t1_i + t3_r;
        re[i + 3] = t1_r + t3_i; im[i + 3] = t1_i - t3_r;
      }
    }
#endif

    // Stage 1: len = 16, q = 4
#if defined(NAMTURBO_ARCH_X86)
    {
      const __m128 neg = _mm_set1_ps(-0.0f);
      const __m128 w1r = _mm_load_ps(s1_w1r), w1i = Inverse ? _mm_xor_ps(_mm_load_ps(s1_w1i), neg) : _mm_load_ps(s1_w1i);
      const __m128 w2r = _mm_load_ps(s1_w2r), w2i = Inverse ? _mm_xor_ps(_mm_load_ps(s1_w2i), neg) : _mm_load_ps(s1_w2i);
      const __m128 w3r = _mm_load_ps(s1_w3r), w3i = Inverse ? _mm_xor_ps(_mm_load_ps(s1_w3i), neg) : _mm_load_ps(s1_w3i);
      for (int i = 0; i < kHalfFft; i += 16)
      {
        const __m128 ar = _mm_load_ps(re + i),      ai = _mm_load_ps(im + i);
        const __m128 br = _mm_load_ps(re + i + 4),  bi = _mm_load_ps(im + i + 4);
        const __m128 cr = _mm_load_ps(re + i + 8),  ci = _mm_load_ps(im + i + 8);
        const __m128 dr = _mm_load_ps(re + i + 12), di = _mm_load_ps(im + i + 12);

        const __m128 x1r = _mm_fnmadd_ps(w1i, bi, _mm_mul_ps(w1r, br));
        const __m128 x1i = _mm_fmadd_ps(w1i, br, _mm_mul_ps(w1r, bi));
        const __m128 x2r = _mm_fnmadd_ps(w2i, ci, _mm_mul_ps(w2r, cr));
        const __m128 x2i = _mm_fmadd_ps(w2i, cr, _mm_mul_ps(w2r, ci));
        const __m128 x3r = _mm_fnmadd_ps(w3i, di, _mm_mul_ps(w3r, dr));
        const __m128 x3i = _mm_fmadd_ps(w3i, dr, _mm_mul_ps(w3r, di));

        const __m128 t0r = _mm_add_ps(ar, x2r), t0i = _mm_add_ps(ai, x2i);
        const __m128 t1r = _mm_sub_ps(ar, x2r), t1i = _mm_sub_ps(ai, x2i);
        const __m128 t2r = _mm_add_ps(x1r, x3r), t2i = _mm_add_ps(x1i, x3i);
        const __m128 t3r = _mm_sub_ps(x1r, x3r), t3i = _mm_sub_ps(x1i, x3i);

        _mm_store_ps(re + i,     _mm_add_ps(t0r, t2r)); _mm_store_ps(im + i,     _mm_add_ps(t0i, t2i));
        _mm_store_ps(re + i + 8, _mm_sub_ps(t0r, t2r)); _mm_store_ps(im + i + 8, _mm_sub_ps(t0i, t2i));
        if constexpr (!Inverse)
        {
          _mm_store_ps(re + i + 4,  _mm_add_ps(t1r, t3i)); _mm_store_ps(im + i + 4,  _mm_sub_ps(t1i, t3r));
          _mm_store_ps(re + i + 12, _mm_sub_ps(t1r, t3i)); _mm_store_ps(im + i + 12, _mm_add_ps(t1i, t3r));
        }
        else
        {
          _mm_store_ps(re + i + 4,  _mm_sub_ps(t1r, t3i)); _mm_store_ps(im + i + 4,  _mm_add_ps(t1i, t3r));
          _mm_store_ps(re + i + 12, _mm_add_ps(t1r, t3i)); _mm_store_ps(im + i + 12, _mm_sub_ps(t1i, t3r));
        }
      }
    }

    auto avx_stage = [&](int q, const float* w1r_p, const float* w1i_p, const float* w2r_p, const float* w2i_p,
                         const float* w3r_p, const float* w3i_p)
    {
      const __m256 neg = _mm256_set1_ps(-0.0f);
      const int len = 4 * q;
      for (int i = 0; i < kHalfFft; i += len)
      {
        for (int j = 0; j < q; j += 8)
        {
          const __m256 w1r = _mm256_load_ps(w1r_p + j);
          const __m256 w1i = Inverse ? _mm256_xor_ps(_mm256_load_ps(w1i_p + j), neg) : _mm256_load_ps(w1i_p + j);
          const __m256 w2r = _mm256_load_ps(w2r_p + j);
          const __m256 w2i = Inverse ? _mm256_xor_ps(_mm256_load_ps(w2i_p + j), neg) : _mm256_load_ps(w2i_p + j);
          const __m256 w3r = _mm256_load_ps(w3r_p + j);
          const __m256 w3i = Inverse ? _mm256_xor_ps(_mm256_load_ps(w3i_p + j), neg) : _mm256_load_ps(w3i_p + j);

          const int p0 = i + j, p1 = p0 + q, p2 = p1 + q, p3 = p2 + q;
          const __m256 ar = _mm256_load_ps(re + p0), ai = _mm256_load_ps(im + p0);
          const __m256 br = _mm256_load_ps(re + p1), bi = _mm256_load_ps(im + p1);
          const __m256 cr = _mm256_load_ps(re + p2), ci = _mm256_load_ps(im + p2);
          const __m256 dr = _mm256_load_ps(re + p3), di = _mm256_load_ps(im + p3);

          const __m256 x1r = _mm256_fnmadd_ps(w1i, bi, _mm256_mul_ps(w1r, br));
          const __m256 x1i = _mm256_fmadd_ps(w1i, br, _mm256_mul_ps(w1r, bi));
          const __m256 x2r = _mm256_fnmadd_ps(w2i, ci, _mm256_mul_ps(w2r, cr));
          const __m256 x2i = _mm256_fmadd_ps(w2i, cr, _mm256_mul_ps(w2r, ci));
          const __m256 x3r = _mm256_fnmadd_ps(w3i, di, _mm256_mul_ps(w3r, dr));
          const __m256 x3i = _mm256_fmadd_ps(w3i, dr, _mm256_mul_ps(w3r, di));

          const __m256 t0r = _mm256_add_ps(ar, x2r), t0i = _mm256_add_ps(ai, x2i);
          const __m256 t1r = _mm256_sub_ps(ar, x2r), t1i = _mm256_sub_ps(ai, x2i);
          const __m256 t2r = _mm256_add_ps(x1r, x3r), t2i = _mm256_add_ps(x1i, x3i);
          const __m256 t3r = _mm256_sub_ps(x1r, x3r), t3i = _mm256_sub_ps(x1i, x3i);

          _mm256_store_ps(re + p0, _mm256_add_ps(t0r, t2r)); _mm256_store_ps(im + p0, _mm256_add_ps(t0i, t2i));
          _mm256_store_ps(re + p2, _mm256_sub_ps(t0r, t2r)); _mm256_store_ps(im + p2, _mm256_sub_ps(t0i, t2i));
          if constexpr (!Inverse)
          {
            _mm256_store_ps(re + p1, _mm256_add_ps(t1r, t3i)); _mm256_store_ps(im + p1, _mm256_sub_ps(t1i, t3r));
            _mm256_store_ps(re + p3, _mm256_sub_ps(t1r, t3i)); _mm256_store_ps(im + p3, _mm256_add_ps(t1i, t3r));
          }
          else
          {
            _mm256_store_ps(re + p1, _mm256_sub_ps(t1r, t3i)); _mm256_store_ps(im + p1, _mm256_add_ps(t1i, t3r));
            _mm256_store_ps(re + p3, _mm256_add_ps(t1r, t3i)); _mm256_store_ps(im + p3, _mm256_sub_ps(t1i, t3r));
          }
        }
      }
    };

    // Stage 2 (q = 16) and Stage 3 (q = 64)
    avx_stage(16, s2_w1r, s2_w1i, s2_w2r, s2_w2i, s2_w3r, s2_w3i);
    avx_stage(64, s3_w1r, s3_w1i, s3_w2r, s3_w2i, s3_w3r, s3_w3i);
#elif defined(NAMTURBO_ARCH_ARM64)
    auto neon_stage = [&](int q, const float* w1r_p, const float* w1i_p, const float* w2r_p, const float* w2i_p,
                          const float* w3r_p, const float* w3i_p)
    {
      const int len = 4 * q;
      for (int i = 0; i < kHalfFft; i += len)
      {
        for (int j = 0; j < q; j += 4)
        {
          const float32x4_t w1r = vld1q_f32(w1r_p + j);
          const float32x4_t w1i = Inverse ? vnegq_f32(vld1q_f32(w1i_p + j)) : vld1q_f32(w1i_p + j);
          const float32x4_t w2r = vld1q_f32(w2r_p + j);
          const float32x4_t w2i = Inverse ? vnegq_f32(vld1q_f32(w2i_p + j)) : vld1q_f32(w2i_p + j);
          const float32x4_t w3r = vld1q_f32(w3r_p + j);
          const float32x4_t w3i = Inverse ? vnegq_f32(vld1q_f32(w3i_p + j)) : vld1q_f32(w3i_p + j);

          const int p0 = i + j, p1 = p0 + q, p2 = p1 + q, p3 = p2 + q;
          const float32x4_t ar = vld1q_f32(re + p0), ai = vld1q_f32(im + p0);
          const float32x4_t br = vld1q_f32(re + p1), bi = vld1q_f32(im + p1);
          const float32x4_t cr = vld1q_f32(re + p2), ci = vld1q_f32(im + p2);
          const float32x4_t dr = vld1q_f32(re + p3), di = vld1q_f32(im + p3);

          const float32x4_t x1r = vfmsq_f32(vmulq_f32(w1r, br), w1i, bi);
          const float32x4_t x1i = vfmaq_f32(vmulq_f32(w1r, bi), w1i, br);
          const float32x4_t x2r = vfmsq_f32(vmulq_f32(w2r, cr), w2i, ci);
          const float32x4_t x2i = vfmaq_f32(vmulq_f32(w2r, ci), w2i, cr);
          const float32x4_t x3r = vfmsq_f32(vmulq_f32(w3r, dr), w3i, di);
          const float32x4_t x3i = vfmaq_f32(vmulq_f32(w3r, di), w3i, dr);

          const float32x4_t t0r = vaddq_f32(ar, x2r), t0i = vaddq_f32(ai, x2i);
          const float32x4_t t1r = vsubq_f32(ar, x2r), t1i = vsubq_f32(ai, x2i);
          const float32x4_t t2r = vaddq_f32(x1r, x3r), t2i = vaddq_f32(x1i, x3i);
          const float32x4_t t3r = vsubq_f32(x1r, x3r), t3i = vsubq_f32(x1i, x3i);

          vst1q_f32(re + p0, vaddq_f32(t0r, t2r)); vst1q_f32(im + p0, vaddq_f32(t0i, t2i));
          vst1q_f32(re + p2, vsubq_f32(t0r, t2r)); vst1q_f32(im + p2, vsubq_f32(t0i, t2i));
          if constexpr (!Inverse)
          {
            vst1q_f32(re + p1, vaddq_f32(t1r, t3i)); vst1q_f32(im + p1, vsubq_f32(t1i, t3r));
            vst1q_f32(re + p3, vsubq_f32(t1r, t3i)); vst1q_f32(im + p3, vaddq_f32(t1i, t3r));
          }
          else
          {
            vst1q_f32(re + p1, vsubq_f32(t1r, t3i)); vst1q_f32(im + p1, vaddq_f32(t1i, t3r));
            vst1q_f32(re + p3, vaddq_f32(t1r, t3i)); vst1q_f32(im + p3, vsubq_f32(t1i, t3r));
          }
        }
      }
    };
    neon_stage(4,  s1_w1r, s1_w1i, s1_w2r, s1_w2i, s1_w3r, s1_w3i);
    neon_stage(16, s2_w1r, s2_w1i, s2_w2r, s2_w2i, s2_w3r, s2_w3i);
    neon_stage(64, s3_w1r, s3_w1i, s3_w2r, s3_w2i, s3_w3r, s3_w3i);
#else
    auto scalar_stage = [&](int q, const float* w1r_p, const float* w1i_p, const float* w2r_p, const float* w2i_p,
                            const float* w3r_p, const float* w3i_p)
    {
      const int len = 4 * q;
      for (int i = 0; i < kHalfFft; i += len)
      {
        for (int j = 0; j < q; ++j)
        {
          const float w1r = w1r_p[j], w1i = Inverse ? -w1i_p[j] : w1i_p[j];
          const float w2r = w2r_p[j], w2i = Inverse ? -w2i_p[j] : w2i_p[j];
          const float w3r = w3r_p[j], w3i = Inverse ? -w3i_p[j] : w3i_p[j];
          const int p0 = i + j, p1 = p0 + q, p2 = p1 + q, p3 = p2 + q;
          const float ar = re[p0], ai = im[p0];
          const float br = re[p1], bi = im[p1];
          const float cr = re[p2], ci = im[p2];
          const float dr = re[p3], di = im[p3];
          const float x1r = w1r * br - w1i * bi, x1i = w1r * bi + w1i * br;
          const float x2r = w2r * cr - w2i * ci, x2i = w2r * ci + w2i * cr;
          const float x3r = w3r * dr - w3i * di, x3i = w3r * di + w3i * dr;
          const float t0r = ar + x2r, t0i = ai + x2i;
          const float t1r = ar - x2r, t1i = ai - x2i;
          const float t2r = x1r + x3r, t2i = x1i + x3i;
          const float t3r = x1r - x3r, t3i = x1i - x3i;
          re[p0] = t0r + t2r; im[p0] = t0i + t2i;
          re[p2] = t0r - t2r; im[p2] = t0i - t2i;
          if constexpr (!Inverse)
          {
            re[p1] = t1r + t3i; im[p1] = t1i - t3r;
            re[p3] = t1r - t3i; im[p3] = t1i + t3r;
          }
          else
          {
            re[p1] = t1r - t3i; im[p1] = t1i + t3r;
            re[p3] = t1r + t3i; im[p3] = t1i - t3r;
          }
        }
      }
    };
    scalar_stage(4,  s1_w1r, s1_w1i, s1_w2r, s1_w2i, s1_w3r, s1_w3i);
    scalar_stage(16, s2_w1r, s2_w1i, s2_w2r, s2_w2i, s2_w3r, s2_w3i);
    scalar_stage(64, s3_w1r, s3_w1i, s3_w2r, s3_w2i, s3_w3r, s3_w3i);
#endif
  }

  // Forward RFFT of 512 real samples (prev[0..255] followed by cur[0..255]) -> packed out_re/out_im[0..255].
  void forward_pair(const float* NAMTURBO_RESTRICT prev, const float* NAMTURBO_RESTRICT cur,
                    float* NAMTURBO_RESTRICT out_re, float* NAMTURBO_RESTRICT out_im) const noexcept
  {
    alignas(64) float zr[kHalfFft];
    alignas(64) float zi[kHalfFft];

    // AVX2 de-interleave 512 real floats into 256 even (zr) and 256 odd (zi) floats.
    auto deinterleave = [](const float* NAMTURBO_RESTRICT src, float* NAMTURBO_RESTRICT ev, float* NAMTURBO_RESTRICT od, int n_pairs)
    {
#if defined(NAMTURBO_ARCH_X86)
      for (int k = 0; k < n_pairs; k += 8)
      {
        const __m256 v0 = _mm256_loadu_ps(src + 2 * k);
        const __m256 v1 = _mm256_loadu_ps(src + 2 * k + 8);
        const __m256 e_shuf = _mm256_shuffle_ps(v0, v1, 0x88); // [e0,e1,e4,e5 | e2,e3,e6,e7]
        const __m256 o_shuf = _mm256_shuffle_ps(v0, v1, 0xDD);
        const __m256 e = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(e_shuf), 0xD8));
        const __m256 o = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(o_shuf), 0xD8));
        _mm256_store_ps(ev + k, e);
        _mm256_store_ps(od + k, o);
      }
#elif defined(NAMTURBO_ARCH_ARM64)
      for (int k = 0; k < n_pairs; k += 4)
      {
        const float32x4x2_t v = vld2q_f32(src + 2 * k);
        vst1q_f32(ev + k, v.val[0]);
        vst1q_f32(od + k, v.val[1]);
      }
#else
      for (int k = 0; k < n_pairs; ++k)
      {
        ev[k] = src[2 * k];
        od[k] = src[2 * k + 1];
      }
#endif
    };
    deinterleave(prev, zr, zi, kHalfFft / 2);
    deinterleave(cur,  zr + kHalfFft / 2, zi + kHalfFft / 2, kHalfFft / 2);

    fft256<false>(zr, zi);

    out_re[0] = zr[0] + zi[0];
    out_im[0] = zr[0] - zi[0];
    out_re[kHalfFft / 2] = zr[kHalfFft / 2];
    out_im[kHalfFft / 2] = -zi[kHalfFft / 2];

    int k = 1;
#if defined(NAMTURBO_ARCH_X86)
    {
      const __m256 half = _mm256_set1_ps(0.5f);
      const __m256i rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
      for (; k + 8 <= kHalfFft / 2; k += 8)
      {
        const int m_lo = kHalfFft - k - 7;
        const __m256 zkr = _mm256_loadu_ps(zr + k);
        const __m256 zki = _mm256_loadu_ps(zi + k);
        const __m256 zmr = _mm256_permutevar8x32_ps(_mm256_loadu_ps(zr + m_lo), rev);
        const __m256 zmi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(zi + m_lo), rev);
        const __m256 er  = _mm256_mul_ps(half, _mm256_add_ps(zkr, zmr));
        const __m256 ei  = _mm256_mul_ps(half, _mm256_sub_ps(zki, zmi));
        const __m256 or_ = _mm256_mul_ps(half, _mm256_add_ps(zki, zmi));
        const __m256 oi  = _mm256_mul_ps(half, _mm256_sub_ps(zmr, zkr));
        const __m256 wr  = _mm256_loadu_ps(rtw_re + k);
        const __m256 wi  = _mm256_loadu_ps(rtw_im + k);
        const __m256 pr  = _mm256_fnmadd_ps(wi, oi, _mm256_mul_ps(wr, or_));
        const __m256 pi  = _mm256_fmadd_ps(wi, or_, _mm256_mul_ps(wr, oi));
        _mm256_storeu_ps(out_re + k, _mm256_add_ps(er, pr));
        _mm256_storeu_ps(out_im + k, _mm256_add_ps(ei, pi));
        _mm256_storeu_ps(out_re + m_lo, _mm256_permutevar8x32_ps(_mm256_sub_ps(er, pr), rev));
        _mm256_storeu_ps(out_im + m_lo, _mm256_permutevar8x32_ps(_mm256_sub_ps(pi, ei), rev));
      }
    }
#elif defined(NAMTURBO_ARCH_ARM64)
    {
      const float32x4_t half = vdupq_n_f32(0.5f);
      auto rev4 = [](float32x4_t v) noexcept -> float32x4_t
      {
        const float32x4_t r = vrev64q_f32(v);
        return vextq_f32(r, r, 2);
      };
      for (; k + 4 <= kHalfFft / 2; k += 4)
      {
        const int m_lo = kHalfFft - k - 3;
        const float32x4_t zkr = vld1q_f32(zr + k);
        const float32x4_t zki = vld1q_f32(zi + k);
        const float32x4_t zmr = rev4(vld1q_f32(zr + m_lo));
        const float32x4_t zmi = rev4(vld1q_f32(zi + m_lo));
        const float32x4_t er  = vmulq_f32(half, vaddq_f32(zkr, zmr));
        const float32x4_t ei  = vmulq_f32(half, vsubq_f32(zki, zmi));
        const float32x4_t or_ = vmulq_f32(half, vaddq_f32(zki, zmi));
        const float32x4_t oi  = vmulq_f32(half, vsubq_f32(zmr, zkr));
        const float32x4_t wr  = vld1q_f32(rtw_re + k);
        const float32x4_t wi  = vld1q_f32(rtw_im + k);
        const float32x4_t pr  = vfmsq_f32(vmulq_f32(wr, or_), wi, oi);
        const float32x4_t pi  = vfmaq_f32(vmulq_f32(wr, oi), wi, or_);
        vst1q_f32(out_re + k, vaddq_f32(er, pr));
        vst1q_f32(out_im + k, vaddq_f32(ei, pi));
        vst1q_f32(out_re + m_lo, rev4(vsubq_f32(er, pr)));
        vst1q_f32(out_im + m_lo, rev4(vsubq_f32(pi, ei)));
      }
    }
#endif
    for (; k < kHalfFft / 2; ++k)
    {
      const int m = kHalfFft - k;
      const float er = 0.5f * (zr[k] + zr[m]);
      const float ei = 0.5f * (zi[k] - zi[m]);
      const float or_ = 0.5f * (zi[k] + zi[m]);
      const float oi = 0.5f * (zr[m] - zr[k]);
      const float wr = rtw_re[k], wi = rtw_im[k];
      const float pr = wr * or_ - wi * oi;
      const float pi = wr * oi + wi * or_;
      out_re[k] = er + pr;
      out_im[k] = ei + pi;
      out_re[m] = er - pr;
      out_im[m] = pi - ei;
    }
  }

  // Inverse RFFT (unscaled; kernel partitions are pre-scaled by 1/256) writing ONLY the
  // second half [256..511] (Overlap-Save valid output) directly into tail_out[0..255].
  void inverse_tail(const float* NAMTURBO_RESTRICT in_re, const float* NAMTURBO_RESTRICT in_im,
                    float* NAMTURBO_RESTRICT tail_out) const noexcept
  {
    alignas(64) float zr[kHalfFft];
    alignas(64) float zi[kHalfFft];

    zr[0] = 0.5f * (in_re[0] + in_im[0]);
    zi[0] = 0.5f * (in_re[0] - in_im[0]);
    zr[kHalfFft / 2] = in_re[kHalfFft / 2];
    zi[kHalfFft / 2] = -in_im[kHalfFft / 2];

    int k = 1;
#if defined(NAMTURBO_ARCH_X86)
    {
      const __m256 half = _mm256_set1_ps(0.5f);
      const __m256i rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
      for (; k + 8 <= kHalfFft / 2; k += 8)
      {
        const int m_lo = kHalfFft - k - 7;
        const __m256 rk  = _mm256_loadu_ps(in_re + k);
        const __m256 ik  = _mm256_loadu_ps(in_im + k);
        const __m256 rm  = _mm256_permutevar8x32_ps(_mm256_loadu_ps(in_re + m_lo), rev);
        const __m256 im_ = _mm256_permutevar8x32_ps(_mm256_loadu_ps(in_im + m_lo), rev);
        const __m256 er  = _mm256_mul_ps(half, _mm256_add_ps(rk, rm));
        const __m256 ei  = _mm256_mul_ps(half, _mm256_sub_ps(ik, im_));
        const __m256 dr  = _mm256_mul_ps(half, _mm256_sub_ps(rk, rm));
        const __m256 di  = _mm256_mul_ps(half, _mm256_add_ps(ik, im_));
        const __m256 wr  = _mm256_loadu_ps(rtw_re + k);
        const __m256 wi  = _mm256_loadu_ps(rtw_im + k);
        const __m256 or_ = _mm256_fmadd_ps(wi, di, _mm256_mul_ps(wr, dr));
        const __m256 oi  = _mm256_fnmadd_ps(wi, dr, _mm256_mul_ps(wr, di));
        _mm256_storeu_ps(zr + k, _mm256_sub_ps(er, oi));
        _mm256_storeu_ps(zi + k, _mm256_add_ps(ei, or_));
        _mm256_storeu_ps(zr + m_lo, _mm256_permutevar8x32_ps(_mm256_add_ps(er, oi), rev));
        _mm256_storeu_ps(zi + m_lo, _mm256_permutevar8x32_ps(_mm256_sub_ps(or_, ei), rev));
      }
    }
#elif defined(NAMTURBO_ARCH_ARM64)
    {
      const float32x4_t half = vdupq_n_f32(0.5f);
      auto rev4 = [](float32x4_t v) noexcept -> float32x4_t
      {
        const float32x4_t r = vrev64q_f32(v);
        return vextq_f32(r, r, 2);
      };
      for (; k + 4 <= kHalfFft / 2; k += 4)
      {
        const int m_lo = kHalfFft - k - 3;
        const float32x4_t rk  = vld1q_f32(in_re + k);
        const float32x4_t ik  = vld1q_f32(in_im + k);
        const float32x4_t rm  = rev4(vld1q_f32(in_re + m_lo));
        const float32x4_t im_ = rev4(vld1q_f32(in_im + m_lo));
        const float32x4_t er  = vmulq_f32(half, vaddq_f32(rk, rm));
        const float32x4_t ei  = vmulq_f32(half, vsubq_f32(ik, im_));
        const float32x4_t dr  = vmulq_f32(half, vsubq_f32(rk, rm));
        const float32x4_t di  = vmulq_f32(half, vaddq_f32(ik, im_));
        const float32x4_t wr  = vld1q_f32(rtw_re + k);
        const float32x4_t wi  = vld1q_f32(rtw_im + k);
        const float32x4_t or_ = vfmaq_f32(vmulq_f32(wr, dr), wi, di);
        const float32x4_t oi  = vfmsq_f32(vmulq_f32(wr, di), wi, dr);
        vst1q_f32(zr + k, vsubq_f32(er, oi));
        vst1q_f32(zi + k, vaddq_f32(ei, or_));
        vst1q_f32(zr + m_lo, rev4(vaddq_f32(er, oi)));
        vst1q_f32(zi + m_lo, rev4(vsubq_f32(or_, ei)));
      }
    }
#endif
    for (; k < kHalfFft / 2; ++k)
    {
      const int m = kHalfFft - k;
      const float er = 0.5f * (in_re[k] + in_re[m]);
      const float ei = 0.5f * (in_im[k] - in_im[m]);
      const float dr = 0.5f * (in_re[k] - in_re[m]);
      const float di = 0.5f * (in_im[k] + in_im[m]);
      const float wr = rtw_re[k], wi = rtw_im[k]; // W_k^* = (wr, -wi)
      const float or_ = wr * dr + wi * di;
      const float oi = wr * di - wi * dr;
      zr[k] = er - oi;
      zi[k] = ei + or_;
      zr[m] = er + oi;
      zi[m] = or_ - ei;
    }

    fft256<true>(zr, zi);

    // Interleave second half zr[128..255] & zi[128..255] -> tail_out[0..255].
#if defined(NAMTURBO_ARCH_X86)
    for (int j = 0; j < kHalfFft / 2; j += 8)
    {
      const __m256 ev = _mm256_load_ps(zr + kHalfFft / 2 + j);
      const __m256 od = _mm256_load_ps(zi + kHalfFft / 2 + j);
      const __m256 lo = _mm256_unpacklo_ps(ev, od);
      const __m256 hi = _mm256_unpackhi_ps(ev, od);
      _mm256_storeu_ps(tail_out + 2 * j,     _mm256_permute2f128_ps(lo, hi, 0x20));
      _mm256_storeu_ps(tail_out + 2 * j + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
    }
#elif defined(NAMTURBO_ARCH_ARM64)
    for (int j = 0; j < kHalfFft / 2; j += 4)
    {
      float32x4x2_t v;
      v.val[0] = vld1q_f32(zr + kHalfFft / 2 + j);
      v.val[1] = vld1q_f32(zi + kHalfFft / 2 + j);
      vst2q_f32(tail_out + 2 * j, v);
    }
#else
    for (int j = 0; j < kHalfFft / 2; ++j)
    {
      tail_out[2 * j]     = zr[kHalfFft / 2 + j];
      tail_out[2 * j + 1] = zi[kHalfFft / 2 + j];
    }
#endif
  }
};
#if defined(_MSC_VER)
  #pragma warning(pop)
#endif

const RealFft512& shared_fft512() noexcept
{
  static const RealFft512 kFft{};
  return kFft;
}

// Branchless 4x-unrolled FDL complex MAC over contiguous ring slice [p_begin..p_end)
// where fdl index decreases with p: fdl_idx = fdl_start - p.
NAMTURBO_FORCEINLINE void fdl_mac_range(const float* NAMTURBO_RESTRICT fdl_re, const float* NAMTURBO_RESTRICT fdl_im,
                                        const float* NAMTURBO_RESTRICT part_re, const float* NAMTURBO_RESTRICT part_im,
                                        float* NAMTURBO_RESTRICT acc_re, float* NAMTURBO_RESTRICT acc_im,
                                        float& dc_acc, float& nyq_acc, int p_begin, int p_end, int fdl_start) noexcept
{
  int p = p_begin;
  for (; p + 4 <= p_end; p += 4)
  {
    const float* xr0 = fdl_re + static_cast<std::size_t>(fdl_start - p) * kHalfFft;
    const float* xi0 = fdl_im + static_cast<std::size_t>(fdl_start - p) * kHalfFft;
    const float* xr1 = fdl_re + static_cast<std::size_t>(fdl_start - p - 1) * kHalfFft;
    const float* xi1 = fdl_im + static_cast<std::size_t>(fdl_start - p - 1) * kHalfFft;
    const float* xr2 = fdl_re + static_cast<std::size_t>(fdl_start - p - 2) * kHalfFft;
    const float* xi2 = fdl_im + static_cast<std::size_t>(fdl_start - p - 2) * kHalfFft;
    const float* xr3 = fdl_re + static_cast<std::size_t>(fdl_start - p - 3) * kHalfFft;
    const float* xi3 = fdl_im + static_cast<std::size_t>(fdl_start - p - 3) * kHalfFft;

    const float* hr0 = part_re + static_cast<std::size_t>(p) * kHalfFft;
    const float* hi0 = part_im + static_cast<std::size_t>(p) * kHalfFft;
    const float* hr1 = hr0 + kHalfFft; const float* hi1 = hi0 + kHalfFft;
    const float* hr2 = hr1 + kHalfFft; const float* hi2 = hi1 + kHalfFft;
    const float* hr3 = hr2 + kHalfFft; const float* hi3 = hi2 + kHalfFft;

    dc_acc  += xr0[0] * hr0[0] + xr1[0] * hr1[0] + xr2[0] * hr2[0] + xr3[0] * hr3[0];
    nyq_acc += xi0[0] * hi0[0] + xi1[0] * hi1[0] + xi2[0] * hi2[0] + xi3[0] * hi3[0];

#if defined(NAMTURBO_ARCH_X86)
    for (int k = 0; k < kHalfFft; k += 8)
    {
      __m256 ar = _mm256_load_ps(acc_re + k);
      __m256 ai = _mm256_load_ps(acc_im + k);

      auto step = [&](const float* xr, const float* xi, const float* hr, const float* hi)
      {
        const __m256 vxr = _mm256_load_ps(xr + k), vxi = _mm256_load_ps(xi + k);
        const __m256 vhr = _mm256_load_ps(hr + k), vhi = _mm256_load_ps(hi + k);
        ar = _mm256_fmadd_ps(vxr, vhr, ar);
        ar = _mm256_fnmadd_ps(vxi, vhi, ar);
        ai = _mm256_fmadd_ps(vxr, vhi, ai);
        ai = _mm256_fmadd_ps(vxi, vhr, ai);
      };
      step(xr0, xi0, hr0, hi0);
      step(xr1, xi1, hr1, hi1);
      step(xr2, xi2, hr2, hi2);
      step(xr3, xi3, hr3, hi3);

      _mm256_store_ps(acc_re + k, ar);
      _mm256_store_ps(acc_im + k, ai);
    }
#elif defined(NAMTURBO_ARCH_ARM64)
    for (int k = 0; k < kHalfFft; k += 4)
    {
      float32x4_t ar = vld1q_f32(acc_re + k);
      float32x4_t ai = vld1q_f32(acc_im + k);

      auto step = [&](const float* xr, const float* xi, const float* hr, const float* hi)
      {
        const float32x4_t vxr = vld1q_f32(xr + k), vxi = vld1q_f32(xi + k);
        const float32x4_t vhr = vld1q_f32(hr + k), vhi = vld1q_f32(hi + k);
        ar = vfmaq_f32(ar, vxr, vhr);
        ar = vfmsq_f32(ar, vxi, vhi);
        ai = vfmaq_f32(ai, vxr, vhi);
        ai = vfmaq_f32(ai, vxi, vhr);
      };
      step(xr0, xi0, hr0, hi0);
      step(xr1, xi1, hr1, hi1);
      step(xr2, xi2, hr2, hi2);
      step(xr3, xi3, hr3, hi3);

      vst1q_f32(acc_re + k, ar);
      vst1q_f32(acc_im + k, ai);
    }
#else
    for (int k = 0; k < kHalfFft; ++k)
    {
      acc_re[k] += (xr0[k] * hr0[k] - xi0[k] * hi0[k]) + (xr1[k] * hr1[k] - xi1[k] * hi1[k]) +
                   (xr2[k] * hr2[k] - xi2[k] * hi2[k]) + (xr3[k] * hr3[k] - xi3[k] * hi3[k]);
      acc_im[k] += (xr0[k] * hi0[k] + xi0[k] * hr0[k]) + (xr1[k] * hi1[k] + xi1[k] * hr1[k]) +
                   (xr2[k] * hi2[k] + xi2[k] * hr2[k]) + (xr3[k] * hi3[k] + xi3[k] * hr3[k]);
    }
#endif
  }
  for (; p < p_end; ++p)
  {
    const float* xr = fdl_re + static_cast<std::size_t>(fdl_start - p) * kHalfFft;
    const float* xi = fdl_im + static_cast<std::size_t>(fdl_start - p) * kHalfFft;
    const float* hr = part_re + static_cast<std::size_t>(p) * kHalfFft;
    const float* hi = part_im + static_cast<std::size_t>(p) * kHalfFft;
    dc_acc  += xr[0] * hr[0];
    nyq_acc += xi[0] * hi[0];
#if defined(NAMTURBO_ARCH_X86)
    for (int k = 0; k < kHalfFft; k += 8)
    {
      const __m256 vxr = _mm256_load_ps(xr + k), vxi = _mm256_load_ps(xi + k);
      const __m256 vhr = _mm256_load_ps(hr + k), vhi = _mm256_load_ps(hi + k);
      __m256 ar = _mm256_load_ps(acc_re + k);
      __m256 ai = _mm256_load_ps(acc_im + k);
      ar = _mm256_fmadd_ps(vxr, vhr, ar);
      ar = _mm256_fnmadd_ps(vxi, vhi, ar);
      ai = _mm256_fmadd_ps(vxr, vhi, ai);
      ai = _mm256_fmadd_ps(vxi, vhr, ai);
      _mm256_store_ps(acc_re + k, ar);
      _mm256_store_ps(acc_im + k, ai);
    }
#elif defined(NAMTURBO_ARCH_ARM64)
    for (int k = 0; k < kHalfFft; k += 4)
    {
      const float32x4_t vxr = vld1q_f32(xr + k), vxi = vld1q_f32(xi + k);
      const float32x4_t vhr = vld1q_f32(hr + k), vhi = vld1q_f32(hi + k);
      float32x4_t ar = vld1q_f32(acc_re + k);
      float32x4_t ai = vld1q_f32(acc_im + k);
      ar = vfmaq_f32(ar, vxr, vhr);
      ar = vfmsq_f32(ar, vxi, vhi);
      ai = vfmaq_f32(ai, vxr, vhi);
      ai = vfmaq_f32(ai, vxi, vhr);
      vst1q_f32(acc_re + k, ar);
      vst1q_f32(acc_im + k, ai);
    }
#else
    for (int k = 0; k < kHalfFft; ++k)
    {
      acc_re[k] += xr[k] * hr[k] - xi[k] * hi[k];
      acc_im[k] += xr[k] * hi[k] + xi[k] * hr[k];
    }
#endif
  }
}

// Fused 1->2 FDL MAC: loads shared mono FDL (vxr, vxi) ONCE for both L and R stereo IR kernels.
NAMTURBO_FORCEINLINE void fdl_mac_1to2_range(const float* NAMTURBO_RESTRICT fdl_re, const float* NAMTURBO_RESTRICT fdl_im,
                                             const float* NAMTURBO_RESTRICT hrL_base, const float* NAMTURBO_RESTRICT hiL_base,
                                             const float* NAMTURBO_RESTRICT hrR_base, const float* NAMTURBO_RESTRICT hiR_base,
                                             float* NAMTURBO_RESTRICT arL, float* NAMTURBO_RESTRICT aiL,
                                             float* NAMTURBO_RESTRICT arR, float* NAMTURBO_RESTRICT aiR,
                                             float& dcL, float& nyqL, float& dcR, float& nyqR,
                                             int p_begin, int p_end, int fdl_start) noexcept
{
  for (int p = p_begin; p < p_end; ++p)
  {
    const float* xr  = fdl_re   + static_cast<std::size_t>(fdl_start - p) * kHalfFft;
    const float* xi  = fdl_im   + static_cast<std::size_t>(fdl_start - p) * kHalfFft;
    const float* hrL = hrL_base + static_cast<std::size_t>(p) * kHalfFft;
    const float* hiL = hiL_base + static_cast<std::size_t>(p) * kHalfFft;
    const float* hrR = hrR_base + static_cast<std::size_t>(p) * kHalfFft;
    const float* hiR = hiR_base + static_cast<std::size_t>(p) * kHalfFft;
    dcL  += xr[0] * hrL[0]; nyqL += xi[0] * hiL[0];
    dcR  += xr[0] * hrR[0]; nyqR += xi[0] * hiR[0];
#if defined(NAMTURBO_ARCH_X86)
    for (int k = 0; k < kHalfFft; k += 8)
    {
      const __m256 vxr = _mm256_load_ps(xr + k), vxi = _mm256_load_ps(xi + k);
      const __m256 vhrL = _mm256_load_ps(hrL + k), vhiL = _mm256_load_ps(hiL + k);
      const __m256 vhrR = _mm256_load_ps(hrR + k), vhiR = _mm256_load_ps(hiR + k);

      __m256 aLr = _mm256_load_ps(arL + k), aLi = _mm256_load_ps(aiL + k);
      __m256 aRr = _mm256_load_ps(arR + k), aRi = _mm256_load_ps(aiR + k);

      aLr = _mm256_fmadd_ps(vxr, vhrL, aLr); aLr = _mm256_fnmadd_ps(vxi, vhiL, aLr);
      aLi = _mm256_fmadd_ps(vxr, vhiL, aLi); aLi = _mm256_fmadd_ps(vxi, vhrL, aLi);
      aRr = _mm256_fmadd_ps(vxr, vhrR, aRr); aRr = _mm256_fnmadd_ps(vxi, vhiR, aRr);
      aRi = _mm256_fmadd_ps(vxr, vhiR, aRi); aRi = _mm256_fmadd_ps(vxi, vhrR, aRi);

      _mm256_store_ps(arL + k, aLr); _mm256_store_ps(aiL + k, aLi);
      _mm256_store_ps(arR + k, aRr); _mm256_store_ps(aiR + k, aRi);
    }
#elif defined(NAMTURBO_ARCH_ARM64)
    for (int k = 0; k < kHalfFft; k += 4)
    {
      const float32x4_t vxr  = vld1q_f32(xr + k),  vxi  = vld1q_f32(xi + k);
      const float32x4_t vhrL = vld1q_f32(hrL + k), vhiL = vld1q_f32(hiL + k);
      const float32x4_t vhrR = vld1q_f32(hrR + k), vhiR = vld1q_f32(hiR + k);

      float32x4_t aLr = vld1q_f32(arL + k), aLi = vld1q_f32(aiL + k);
      float32x4_t aRr = vld1q_f32(arR + k), aRi = vld1q_f32(aiR + k);

      aLr = vfmaq_f32(aLr, vxr, vhrL); aLr = vfmsq_f32(aLr, vxi, vhiL);
      aLi = vfmaq_f32(aLi, vxr, vhiL); aLi = vfmaq_f32(aLi, vxi, vhrL);
      aRr = vfmaq_f32(aRr, vxr, vhrR); aRr = vfmsq_f32(aRr, vxi, vhiR);
      aRi = vfmaq_f32(aRi, vxr, vhiR); aRi = vfmaq_f32(aRi, vxi, vhrR);

      vst1q_f32(arL + k, aLr); vst1q_f32(aiL + k, aLi);
      vst1q_f32(arR + k, aRr); vst1q_f32(aiR + k, aRi);
    }
#else
    for (int k = 0; k < kHalfFft; ++k)
    {
      arL[k] += xr[k] * hrL[k] - xi[k] * hiL[k];
      aiL[k] += xr[k] * hiL[k] + xi[k] * hrL[k];
      arR[k] += xr[k] * hrR[k] - xi[k] * hiR[k];
      aiR[k] += xr[k] * hiR[k] + xi[k] * hrR[k];
    }
#endif
  }
}

// Fused 2->2 FDL MAC: loads shared kernel (vhr, vhi) ONCE for both L and R input FDLs.
NAMTURBO_FORCEINLINE void fdl_mac_2to2_range(const float* NAMTURBO_RESTRICT fdlL_re, const float* NAMTURBO_RESTRICT fdlL_im,
                                             const float* NAMTURBO_RESTRICT fdlR_re, const float* NAMTURBO_RESTRICT fdlR_im,
                                             const float* NAMTURBO_RESTRICT hr_base, const float* NAMTURBO_RESTRICT hi_base,
                                             float* NAMTURBO_RESTRICT arL, float* NAMTURBO_RESTRICT aiL,
                                             float* NAMTURBO_RESTRICT arR, float* NAMTURBO_RESTRICT aiR,
                                             float& dcL, float& nyqL, float& dcR, float& nyqR,
                                             int p_begin, int p_end, int fdl_start) noexcept
{
  for (int p = p_begin; p < p_end; ++p)
  {
    const std::size_t f_off = static_cast<std::size_t>(fdl_start - p) * kHalfFft;
    const float* xrL = fdlL_re + f_off; const float* xiL = fdlL_im + f_off;
    const float* xrR = fdlR_re + f_off; const float* xiR = fdlR_im + f_off;
    const float* hr  = hr_base + static_cast<std::size_t>(p) * kHalfFft;
    const float* hi  = hi_base + static_cast<std::size_t>(p) * kHalfFft;
    dcL  += xrL[0] * hr[0]; nyqL += xiL[0] * hi[0];
    dcR  += xrR[0] * hr[0]; nyqR += xiR[0] * hi[0];
#if defined(NAMTURBO_ARCH_X86)
    for (int k = 0; k < kHalfFft; k += 8)
    {
      const __m256 vhr = _mm256_load_ps(hr + k), vhi = _mm256_load_ps(hi + k);
      const __m256 vxrL = _mm256_load_ps(xrL + k), vxiL = _mm256_load_ps(xiL + k);
      const __m256 vxrR = _mm256_load_ps(xrR + k), vxiR = _mm256_load_ps(xiR + k);

      __m256 aLr = _mm256_load_ps(arL + k), aLi = _mm256_load_ps(aiL + k);
      __m256 aRr = _mm256_load_ps(arR + k), aRi = _mm256_load_ps(aiR + k);

      aLr = _mm256_fmadd_ps(vxrL, vhr, aLr); aLr = _mm256_fnmadd_ps(vxiL, vhi, aLr);
      aLi = _mm256_fmadd_ps(vxrL, vhi, aLi); aLi = _mm256_fmadd_ps(vxiL, vhr, aLi);
      aRr = _mm256_fmadd_ps(vxrR, vhr, aRr); aRr = _mm256_fnmadd_ps(vxiR, vhi, aRr);
      aRi = _mm256_fmadd_ps(vxrR, vhi, aRi); aRi = _mm256_fmadd_ps(vxiR, vhr, aRi);

      _mm256_store_ps(arL + k, aLr); _mm256_store_ps(aiL + k, aLi);
      _mm256_store_ps(arR + k, aRr); _mm256_store_ps(aiR + k, aRi);
    }
#elif defined(NAMTURBO_ARCH_ARM64)
    for (int k = 0; k < kHalfFft; k += 4)
    {
      const float32x4_t vhr  = vld1q_f32(hr + k),  vhi  = vld1q_f32(hi + k);
      const float32x4_t vxrL = vld1q_f32(xrL + k), vxiL = vld1q_f32(xiL + k);
      const float32x4_t vxrR = vld1q_f32(xrR + k), vxiR = vld1q_f32(xiR + k);

      float32x4_t aLr = vld1q_f32(arL + k), aLi = vld1q_f32(aiL + k);
      float32x4_t aRr = vld1q_f32(arR + k), aRi = vld1q_f32(aiR + k);

      aLr = vfmaq_f32(aLr, vxrL, vhr); aLr = vfmsq_f32(aLr, vxiL, vhi);
      aLi = vfmaq_f32(aLi, vxrL, vhi); aLi = vfmaq_f32(aLi, vxiL, vhr);
      aRr = vfmaq_f32(aRr, vxrR, vhr); aRr = vfmsq_f32(aRr, vxiR, vhi);
      aRi = vfmaq_f32(aRi, vxrR, vhi); aRi = vfmaq_f32(aRi, vxiR, vhr);

      vst1q_f32(arL + k, aLr); vst1q_f32(aiL + k, aLi);
      vst1q_f32(arR + k, aRr); vst1q_f32(aiR + k, aRi);
    }
#else
    for (int k = 0; k < kHalfFft; ++k)
    {
      arL[k] += xrL[k] * hr[k] - xiL[k] * hi[k];
      aiL[k] += xrL[k] * hi[k] + xiL[k] * hr[k];
      arR[k] += xrR[k] * hr[k] - xiR[k] * hi[k];
      aiR[k] += xrR[k] * hi[k] + xiR[k] * hr[k];
    }
#endif
  }
}

struct PreparedKernel
{
  engine_util::AlignedFloats h_head_rev;
  engine_util::AlignedFloats part_re;
  engine_util::AlignedFloats part_im;
};

struct InputState
{
  engine_util::AlignedFloats hist_buf;
  engine_util::AlignedFloats fdl_re, fdl_im;
  engine_util::AlignedFloats prev_block, cur_block;

  void reset(int head_len, int max_block, bool use_fft, int num_parts)
  {
    hist_buf.assign_zero(static_cast<std::size_t>(head_len + max_block + 32));
    if (use_fft)
    {
      fdl_re.assign_zero(static_cast<std::size_t>(num_parts) * kHalfFft);
      fdl_im.assign_zero(static_cast<std::size_t>(num_parts) * kHalfFft);
      prev_block.assign_zero(kPartBlock);
      cur_block.assign_zero(kPartBlock);
    }
  }
};

struct OutputState
{
  engine_util::AlignedFloats tail_out;
  void reset(bool use_fft)
  {
    if (use_fft)
      tail_out.assign_zero(kPartBlock + 8);
  }
};

class LinearEngine final : public A2Engine
{
public:
  explicit LinearEngine(std::shared_ptr<const LinearWeights> weights)
    : weights_(std::move(weights))
    , fft_(shared_fft512())
  {
    if (!weights_ || weights_->receptive_field <= 0)
      throw std::invalid_argument("LinearEngine: invalid weights");

    in_ch_ = weights_->in_channels;
    out_ch_ = weights_->out_channels;
    if (in_ch_ < 1 || in_ch_ > kMaxIoChannels || out_ch_ < 1 || out_ch_ > kMaxIoChannels)
      throw std::invalid_argument("LinearEngine: channel count out of range");
    if (in_ch_ != out_ch_ && in_ch_ != 1 && out_ch_ != 1)
      throw std::invalid_argument("LinearEngine: unsupported channel shape");

    const int expected_kernels = (in_ch_ == out_ch_) ? 1 : std::max(in_ch_, out_ch_);
    const int expected_biases = (in_ch_ == out_ch_) ? 1 : out_ch_;
    if (static_cast<int>(weights_->impulses.size()) != expected_kernels ||
        static_cast<int>(weights_->biases.size()) != expected_biases)
    {
      throw std::invalid_argument("LinearEngine: kernel/bias count mismatch");
    }

    const int L = weights_->receptive_field;
    use_fft_ = (L > kDirectThreshold);
    head_len_ = use_fft_ ? kPartBlock : L;
    num_parts_ = use_fft_ ? ((L - kPartBlock + kPartBlock - 1) / kPartBlock) : 0;

    kernels_.resize(static_cast<std::size_t>(expected_kernels));
    alignas(64) float zero_blk[kPartBlock] = {};
    alignas(64) float part_blk[kPartBlock] = {};
    alignas(64) float tmp_re[kHalfFft];
    alignas(64) float tmp_im[kHalfFft];
    constexpr float kInvHalfFft = 1.0f / static_cast<float>(kHalfFft); // 1/256 pre-scaled into kernel

    for (int k = 0; k < expected_kernels; ++k)
    {
      const auto& imp = weights_->impulses[static_cast<std::size_t>(k)];
      if (static_cast<int>(imp.size()) != L)
        throw std::invalid_argument("LinearEngine: impulse length mismatch");

      PreparedKernel& pk = kernels_[static_cast<std::size_t>(k)];
      pk.h_head_rev.assign_zero(static_cast<std::size_t>(head_len_ + 8));
      for (int i = 0; i < head_len_; ++i)
        pk.h_head_rev.data()[i] = imp[static_cast<std::size_t>(head_len_ - 1 - i)];

      if (use_fft_)
      {
        pk.part_re.assign_zero(static_cast<std::size_t>(num_parts_) * kHalfFft);
        pk.part_im.assign_zero(static_cast<std::size_t>(num_parts_) * kHalfFft);
        for (int p = 0; p < num_parts_; ++p)
        {
          std::memset(part_blk, 0, sizeof(part_blk));
          const int start = (p + 1) * kPartBlock;
          const int count = std::min(kPartBlock, L - start);
          for (int i = 0; i < count; ++i)
            part_blk[i] = imp[static_cast<std::size_t>(start + i)];
          fft_.forward_pair(part_blk, zero_blk, tmp_re, tmp_im);
          float* dst_re = pk.part_re.data() + static_cast<std::size_t>(p) * kHalfFft;
          float* dst_im = pk.part_im.data() + static_cast<std::size_t>(p) * kHalfFft;
          for (int b = 0; b < kHalfFft; ++b)
          {
            dst_re[b] = tmp_re[b] * kInvHalfFft;
            dst_im[b] = tmp_im[b] * kInvHalfFft;
          }
        }
      }
    }

    inputs_.resize(static_cast<std::size_t>(in_ch_));
    outputs_.resize(static_cast<std::size_t>(out_ch_));
  }

  int in_channels() const override { return in_ch_; }
  int out_channels() const override { return out_ch_; }

  void reset(int max_block) override { reset(max_block, true); }

  void reset(int max_block, bool /*prewarm*/) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("LinearEngine: max_block out of range");
    max_block_ = max_block;
    for (auto& inp : inputs_)
      inp.reset(head_len_, max_block_, use_fft_, num_parts_);
    for (auto& outp : outputs_)
      outp.reset(use_fft_);
    fdl_head_ = 0;
    block_pos_ = 0;
    ready_ = true;
  }

  void process(const float* in, float* out, int n) override
  {
    if (in_ch_ != 1 || out_ch_ != 1)
      throw std::invalid_argument("LinearEngine: mono process() requires a 1->1 model");
    const float* in_ptrs[kMaxIoChannels] = {in};
    float* out_ptrs[kMaxIoChannels] = {out};
    process_multi(in_ptrs, out_ptrs, n);
  }

  void process_multi(const float* const* in, float* const* out, int n) override
  {
    if (!ready_ || !in || !out || n < 1 || n > max_block_)
      throw std::invalid_argument("LinearEngine: invalid process call");
    engine_util::ScopedNoDenormals no_denormals;
    process_multi_inner(in, out, n);
  }

  NAMTURBO_NO_SCHED1 void process_multi_inner(const float* const* in, float* const* out, int n) override
  {
    if (!ready_ || !in || !out || n < 1 || n > max_block_)
      throw std::invalid_argument("LinearEngine: invalid process call");

    const int hist_len = head_len_ - 1;
    // Copy all inputs into their hist_bufs FIRST so arbitrary in/out aliasing is 100% safe without extra scratch.
    for (int ic = 0; ic < in_ch_; ++ic)
      std::memcpy(inputs_[static_cast<std::size_t>(ic)].hist_buf.data() + hist_len,
                  in[ic], static_cast<std::size_t>(n) * sizeof(float));

    if (!use_fft_)
    {
      if (in_ch_ == out_ch_)
      {
        const float bias = weights_->biases[0];
        const float* h0 = kernels_[0].h_head_rev.data();
        for (int c = 0; c < in_ch_; ++c)
          fir_direct_avx2(h0, head_len_, inputs_[static_cast<std::size_t>(c)].hist_buf.data(),
                          out[c], n, bias, nullptr, false);
      }
      else if (in_ch_ == 1)
      {
        const float* x0 = inputs_[0].hist_buf.data();
        if (out_ch_ == 2)
        {
          fir_direct_1to2_avx2(kernels_[0].h_head_rev.data(), kernels_[1].h_head_rev.data(),
                               head_len_, x0, out[0], out[1], n,
                               weights_->biases[0], weights_->biases[1], nullptr, nullptr);
        }
        else
        {
          for (int oc = 0; oc < out_ch_; ++oc)
            fir_direct_avx2(kernels_[static_cast<std::size_t>(oc)].h_head_rev.data(), head_len_, x0,
                            out[oc], n, weights_->biases[static_cast<std::size_t>(oc)], nullptr, false);
        }
      }
      else
      {
        fir_direct_avx2(kernels_[0].h_head_rev.data(), head_len_, inputs_[0].hist_buf.data(),
                        out[0], n, weights_->biases[0], nullptr, false);
        for (int ic = 1; ic < in_ch_; ++ic)
          fir_direct_avx2(kernels_[static_cast<std::size_t>(ic)].h_head_rev.data(), head_len_,
                          inputs_[static_cast<std::size_t>(ic)].hist_buf.data(), out[0], n, 0.0f, nullptr, true);
      }
    }
    else
    {
      // Chunked zero-latency Partitioned FFT Overlap-Save (runs tiled direct FIR per chunk).
      int done = 0;
      while (done < n)
      {
        const int chunk = std::min(n - done, kPartBlock - block_pos_);
        if (in_ch_ == out_ch_)
        {
          const float bias = weights_->biases[0];
          const float* h0 = kernels_[0].h_head_rev.data();
          for (int c = 0; c < in_ch_; ++c)
            fir_direct_avx2(h0, head_len_,
                            inputs_[static_cast<std::size_t>(c)].hist_buf.data() + done,
                            out[c] + done, chunk, bias,
                            outputs_[static_cast<std::size_t>(c)].tail_out.data() + block_pos_, false);
        }
        else if (in_ch_ == 1)
        {
          const float* x0 = inputs_[0].hist_buf.data() + done;
          if (out_ch_ == 2)
          {
            fir_direct_1to2_avx2(kernels_[0].h_head_rev.data(), kernels_[1].h_head_rev.data(),
                                 head_len_, x0, out[0] + done, out[1] + done, chunk,
                                 weights_->biases[0], weights_->biases[1],
                                 outputs_[0].tail_out.data() + block_pos_,
                                 outputs_[1].tail_out.data() + block_pos_);
          }
          else
          {
            for (int oc = 0; oc < out_ch_; ++oc)
              fir_direct_avx2(kernels_[static_cast<std::size_t>(oc)].h_head_rev.data(), head_len_, x0,
                              out[oc] + done, chunk, weights_->biases[static_cast<std::size_t>(oc)],
                              outputs_[static_cast<std::size_t>(oc)].tail_out.data() + block_pos_, false);
          }
        }
        else
        {
          fir_direct_avx2(kernels_[0].h_head_rev.data(), head_len_,
                          inputs_[0].hist_buf.data() + done, out[0] + done, chunk, weights_->biases[0],
                          outputs_[0].tail_out.data() + block_pos_, false);
          for (int ic = 1; ic < in_ch_; ++ic)
            fir_direct_avx2(kernels_[static_cast<std::size_t>(ic)].h_head_rev.data(), head_len_,
                            inputs_[static_cast<std::size_t>(ic)].hist_buf.data() + done,
                            out[0] + done, chunk, 0.0f, nullptr, true);
        }

        for (int ic = 0; ic < in_ch_; ++ic)
          std::memcpy(inputs_[static_cast<std::size_t>(ic)].cur_block.data() + block_pos_,
                      inputs_[static_cast<std::size_t>(ic)].hist_buf.data() + hist_len + done,
                      static_cast<std::size_t>(chunk) * sizeof(float));

        done += chunk;
        block_pos_ += chunk;
        if (block_pos_ == kPartBlock)
        {
          advance_fft_all();
          block_pos_ = 0;
        }
      }
    }

    if (hist_len > 0)
    {
      for (int ic = 0; ic < in_ch_; ++ic)
      {
        float* hb = inputs_[static_cast<std::size_t>(ic)].hist_buf.data();
        std::memmove(hb, hb + n, static_cast<std::size_t>(hist_len) * sizeof(float));
      }
    }
  }

  int prewarm_samples() const override
  {
    return std::max(0, weights_->receptive_field - 1);
  }

private:
  void advance_fft_all() noexcept
  {
    const std::size_t head_off = static_cast<std::size_t>(fdl_head_) * kHalfFft;
    // 1. Forward RFFT ONCE per input channel (shared across all outputs for 1->N!).
    for (int ic = 0; ic < in_ch_; ++ic)
    {
      auto& inp = inputs_[static_cast<std::size_t>(ic)];
      fft_.forward_pair(inp.prev_block.data(), inp.cur_block.data(),
                        inp.fdl_re.data() + head_off, inp.fdl_im.data() + head_off);
      std::memcpy(inp.prev_block.data(), inp.cur_block.data(), kPartBlock * sizeof(float));
    }

    const int split = std::min(num_parts_, fdl_head_ + 1); // [0..split): fdl = fdl_head - p; [split..num_parts): fdl = fdl_head + num_parts - p

    // 2. Frequency-domain MAC + inverse RFFT (with fused 1->2, 2->2, and single-IFFT 2->1 fast paths).
    if (in_ch_ == 1 && out_ch_ == 2)
    {
      alignas(64) float arL[kHalfFft] = {}, aiL[kHalfFft] = {}, arR[kHalfFft] = {}, aiR[kHalfFft] = {};
      float dcL = 0.0f, nyqL = 0.0f, dcR = 0.0f, nyqR = 0.0f;
      const auto& inp = inputs_[0];
      fdl_mac_1to2_range(inp.fdl_re.data(), inp.fdl_im.data(),
                         kernels_[0].part_re.data(), kernels_[0].part_im.data(),
                         kernels_[1].part_re.data(), kernels_[1].part_im.data(),
                         arL, aiL, arR, aiR, dcL, nyqL, dcR, nyqR, 0, split, fdl_head_);
      if (split < num_parts_)
        fdl_mac_1to2_range(inp.fdl_re.data(), inp.fdl_im.data(),
                           kernels_[0].part_re.data(), kernels_[0].part_im.data(),
                           kernels_[1].part_re.data(), kernels_[1].part_im.data(),
                           arL, aiL, arR, aiR, dcL, nyqL, dcR, nyqR, split, num_parts_, fdl_head_ + num_parts_);
      arL[0] = dcL; aiL[0] = nyqL;
      arR[0] = dcR; aiR[0] = nyqR;
      fft_.inverse_tail(arL, aiL, outputs_[0].tail_out.data());
      fft_.inverse_tail(arR, aiR, outputs_[1].tail_out.data());
    }
    else if (in_ch_ == 2 && out_ch_ == 2)
    {
      alignas(64) float arL[kHalfFft] = {}, aiL[kHalfFft] = {}, arR[kHalfFft] = {}, aiR[kHalfFft] = {};
      float dcL = 0.0f, nyqL = 0.0f, dcR = 0.0f, nyqR = 0.0f;
      fdl_mac_2to2_range(inputs_[0].fdl_re.data(), inputs_[0].fdl_im.data(),
                         inputs_[1].fdl_re.data(), inputs_[1].fdl_im.data(),
                         kernels_[0].part_re.data(), kernels_[0].part_im.data(),
                         arL, aiL, arR, aiR, dcL, nyqL, dcR, nyqR, 0, split, fdl_head_);
      if (split < num_parts_)
        fdl_mac_2to2_range(inputs_[0].fdl_re.data(), inputs_[0].fdl_im.data(),
                           inputs_[1].fdl_re.data(), inputs_[1].fdl_im.data(),
                           kernels_[0].part_re.data(), kernels_[0].part_im.data(),
                           arL, aiL, arR, aiR, dcL, nyqL, dcR, nyqR, split, num_parts_, fdl_head_ + num_parts_);
      arL[0] = dcL; aiL[0] = nyqL;
      arR[0] = dcR; aiR[0] = nyqR;
      fft_.inverse_tail(arL, aiL, outputs_[0].tail_out.data());
      fft_.inverse_tail(arR, aiR, outputs_[1].tail_out.data());
    }
    else if (in_ch_ > 1 && out_ch_ == 1)
    {
      // Many-to-one: sum all input FDLs in frequency domain, then run only ONE inverse RFFT!
      alignas(64) float acc_re[kHalfFft] = {}, acc_im[kHalfFft] = {};
      float dc = 0.0f, nyq = 0.0f;
      for (int ic = 0; ic < in_ch_; ++ic)
      {
        const auto& inp = inputs_[static_cast<std::size_t>(ic)];
        const auto& pk = kernels_[static_cast<std::size_t>(ic)];
        fdl_mac_range(inp.fdl_re.data(), inp.fdl_im.data(), pk.part_re.data(), pk.part_im.data(),
                      acc_re, acc_im, dc, nyq, 0, split, fdl_head_);
        if (split < num_parts_)
          fdl_mac_range(inp.fdl_re.data(), inp.fdl_im.data(), pk.part_re.data(), pk.part_im.data(),
                        acc_re, acc_im, dc, nyq, split, num_parts_, fdl_head_ + num_parts_);
      }
      acc_re[0] = dc;
      acc_im[0] = nyq;
      fft_.inverse_tail(acc_re, acc_im, outputs_[0].tail_out.data());
    }
    else
    {
      // 1->1, 1->N (N > 2), or N->N (N > 2)
      alignas(64) float acc_re[kHalfFft];
      alignas(64) float acc_im[kHalfFft];
      for (int oc = 0; oc < out_ch_; ++oc)
      {
        std::memset(acc_re, 0, sizeof(acc_re));
        std::memset(acc_im, 0, sizeof(acc_im));
        float dc = 0.0f, nyq = 0.0f;
        const auto& inp = inputs_[static_cast<std::size_t>(in_ch_ == 1 ? 0 : oc)];
        const auto& pk = kernels_[static_cast<std::size_t>(in_ch_ == out_ch_ ? 0 : oc)];
        fdl_mac_range(inp.fdl_re.data(), inp.fdl_im.data(), pk.part_re.data(), pk.part_im.data(),
                      acc_re, acc_im, dc, nyq, 0, split, fdl_head_);
        if (split < num_parts_)
          fdl_mac_range(inp.fdl_re.data(), inp.fdl_im.data(), pk.part_re.data(), pk.part_im.data(),
                        acc_re, acc_im, dc, nyq, split, num_parts_, fdl_head_ + num_parts_);
        acc_re[0] = dc;
        acc_im[0] = nyq;
        fft_.inverse_tail(acc_re, acc_im, outputs_[static_cast<std::size_t>(oc)].tail_out.data());
      }
    }

    ++fdl_head_;
    if (fdl_head_ == num_parts_)
      fdl_head_ = 0;
  }

  std::shared_ptr<const LinearWeights> weights_;
  int in_ch_ = 1;
  int out_ch_ = 1;
  bool use_fft_ = false;
  int head_len_ = 1;
  int num_parts_ = 0;

  const RealFft512& fft_;
  std::vector<PreparedKernel> kernels_;
  std::vector<InputState> inputs_;
  std::vector<OutputState> outputs_;

  int fdl_head_ = 0;
  int block_pos_ = 0;
  int max_block_ = 0;
  bool ready_ = false;
};
} // namespace

std::unique_ptr<A2Engine> make_linear_engine(std::shared_ptr<const LinearWeights> weights)
{
  return std::make_unique<LinearEngine>(std::move(weights));
}
} // namespace namturbo
