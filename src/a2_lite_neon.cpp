// AArch64 NEON+FMA A2-Lite (3 channels).
//
// Layout: each 128-bit NEON register holds 4 consecutive frames of ONE channel (channel-major).
// Optimizations:
//   - Direct ring-to-ring residual: rechannel writes directly into states_[0].ring, each layer reads
//     x_old from states_[l].ring (hot in L1D from tap K-1) and writes x_new directly into
//     states_[l+1].ring + 3-channel mirror fixup (eliminates X_ and bulk ring_write copies).
//   - Layer 22 writes the final head sum directly into head_ring_ + mirror fixup.
//   - Tiled FV = 8 vectors (32 frames per tile): 24 accumulators + 4 streamed history + 1 packed
//     weight vector = 29/32 AArch64 vector registers (zero spills), halving weight loads and
//     saturating all 4 Apple Silicon ASIMD FMA pipes.
//   - Packed 128-bit weight loads (`vld1q_f32(w + j*3)`) + lane-indexed `vfmaq_laneq_f32` (zero
//     scalar-to-SIMD DUP/FMOV transfers in the inner conv loop).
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
// Loads [w0, w1, w2, pad] once via vld1q_f32 and streams history in 4-vector halves to stay <= 29 regs.
#define NAMTURBO_LITE_NEON_STEP(j)                                             \
  do                                                                           \
  {                                                                            \
    const float* hj = h + (j) * stride;                                        \
    const float32x4_t wv = vld1q_f32(w + (j) * C);                             \
    {                                                                          \
      const float32x4_t h0 = vld1q_f32(hj);                                    \
      [[maybe_unused]] float32x4_t h1 = h0, h2 = h0, h3 = h0;                  \
      if constexpr (FV > 1) h1 = vld1q_f32(hj + 4);                            \
      if constexpr (FV > 2) h2 = vld1q_f32(hj + 8);                            \
      if constexpr (FV > 3) h3 = vld1q_f32(hj + 12);                           \
      a00 = vfmaq_laneq_f32(a00, h0, wv, 0);                                   \
      if constexpr (FV > 1) a01 = vfmaq_laneq_f32(a01, h1, wv, 0);             \
      if constexpr (FV > 2) a02 = vfmaq_laneq_f32(a02, h2, wv, 0);             \
      if constexpr (FV > 3) a03 = vfmaq_laneq_f32(a03, h3, wv, 0);             \
      a10 = vfmaq_laneq_f32(a10, h0, wv, 1);                                   \
      if constexpr (FV > 1) a11 = vfmaq_laneq_f32(a11, h1, wv, 1);             \
      if constexpr (FV > 2) a12 = vfmaq_laneq_f32(a12, h2, wv, 1);             \
      if constexpr (FV > 3) a13 = vfmaq_laneq_f32(a13, h3, wv, 1);             \
      a20 = vfmaq_laneq_f32(a20, h0, wv, 2);                                   \
      if constexpr (FV > 1) a21 = vfmaq_laneq_f32(a21, h1, wv, 2);             \
      if constexpr (FV > 2) a22 = vfmaq_laneq_f32(a22, h2, wv, 2);             \
      if constexpr (FV > 3) a23 = vfmaq_laneq_f32(a23, h3, wv, 2);             \
    }                                                                          \
    if constexpr (FV > 4)                                                      \
    {                                                                          \
      const float32x4_t h4 = vld1q_f32(hj + 16);                               \
      const float32x4_t h5 = vld1q_f32(hj + 20);                               \
      const float32x4_t h6 = vld1q_f32(hj + 24);                               \
      const float32x4_t h7 = vld1q_f32(hj + 28);                               \
      a04 = vfmaq_laneq_f32(a04, h4, wv, 0);                                   \
      a05 = vfmaq_laneq_f32(a05, h5, wv, 0);                                   \
      a06 = vfmaq_laneq_f32(a06, h6, wv, 0);                                   \
      a07 = vfmaq_laneq_f32(a07, h7, wv, 0);                                   \
      a14 = vfmaq_laneq_f32(a14, h4, wv, 1);                                   \
      a15 = vfmaq_laneq_f32(a15, h5, wv, 1);                                   \
      a16 = vfmaq_laneq_f32(a16, h6, wv, 1);                                   \
      a17 = vfmaq_laneq_f32(a17, h7, wv, 1);                                   \
      a24 = vfmaq_laneq_f32(a24, h4, wv, 2);                                   \
      a25 = vfmaq_laneq_f32(a25, h5, wv, 2);                                   \
      a26 = vfmaq_laneq_f32(a26, h6, wv, 2);                                   \
      a27 = vfmaq_laneq_f32(a27, h7, wv, 2);                                   \
    }                                                                          \
  } while (0)

// One tile of FV vectors (4*FV frames, FV in {1, 2, 4, 8}) of one layer, starting at vector v0 of the block.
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

  const float mx0 = L.mixin[0][0], mx1 = L.mixin[0][1], mx2 = L.mixin[0][2];
  const float32x4_t b0 = vdupq_n_f32(L.conv_b[0]);
  const float32x4_t b1 = vdupq_n_f32(L.conv_b[1]);
  const float32x4_t b2 = vdupq_n_f32(L.conv_b[2]);

  const float32x4_t in0 = vld1q_f32(IN + v0 * 4);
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
    const float32x4_t in1 = vld1q_f32(IN + (v0 + 1) * 4);
    a01 = vfmaq_n_f32(b0, in1, mx0); a11 = vfmaq_n_f32(b1, in1, mx1); a21 = vfmaq_n_f32(b2, in1, mx2);
  }
  if constexpr (FV > 2)
  {
    const float32x4_t in2 = vld1q_f32(IN + (v0 + 2) * 4);
    a02 = vfmaq_n_f32(b0, in2, mx0); a12 = vfmaq_n_f32(b1, in2, mx1); a22 = vfmaq_n_f32(b2, in2, mx2);
  }
  if constexpr (FV > 3)
  {
    const float32x4_t in3 = vld1q_f32(IN + (v0 + 3) * 4);
    a03 = vfmaq_n_f32(b0, in3, mx0); a13 = vfmaq_n_f32(b1, in3, mx1); a23 = vfmaq_n_f32(b2, in3, mx2);
  }
  if constexpr (FV > 4)
  {
    const float32x4_t in4 = vld1q_f32(IN + (v0 + 4) * 4);
    const float32x4_t in5 = vld1q_f32(IN + (v0 + 5) * 4);
    const float32x4_t in6 = vld1q_f32(IN + (v0 + 6) * 4);
    const float32x4_t in7 = vld1q_f32(IN + (v0 + 7) * 4);
    a04 = vfmaq_n_f32(b0, in4, mx0); a14 = vfmaq_n_f32(b1, in4, mx1); a24 = vfmaq_n_f32(b2, in4, mx2);
    a05 = vfmaq_n_f32(b0, in5, mx0); a15 = vfmaq_n_f32(b1, in5, mx1); a25 = vfmaq_n_f32(b2, in5, mx2);
    a06 = vfmaq_n_f32(b0, in6, mx0); a16 = vfmaq_n_f32(b1, in6, mx1); a26 = vfmaq_n_f32(b2, in6, mx2);
    a07 = vfmaq_n_f32(b0, in7, mx0); a17 = vfmaq_n_f32(b1, in7, mx1); a27 = vfmaq_n_f32(b2, in7, mx2);
  }
  if (in_ch > 1)
  {
    for (int ic = 1; ic < in_ch; ++ic)
    {
      const float* NAMTURBO_RESTRICT INc = IN + size_t(ic) * Mp;
      const float m0 = L.mixin[ic][0], m1 = L.mixin[ic][1], m2 = L.mixin[ic][2];
      const float32x4_t c0 = vld1q_f32(INc + v0 * 4);
      a00 = vfmaq_n_f32(a00, c0, m0); a10 = vfmaq_n_f32(a10, c0, m1); a20 = vfmaq_n_f32(a20, c0, m2);
      if constexpr (FV > 1)
      {
        const float32x4_t c1 = vld1q_f32(INc + (v0 + 1) * 4);
        a01 = vfmaq_n_f32(a01, c1, m0); a11 = vfmaq_n_f32(a11, c1, m1); a21 = vfmaq_n_f32(a21, c1, m2);
      }
      if constexpr (FV > 2)
      {
        const float32x4_t c2 = vld1q_f32(INc + (v0 + 2) * 4);
        a02 = vfmaq_n_f32(a02, c2, m0); a12 = vfmaq_n_f32(a12, c2, m1); a22 = vfmaq_n_f32(a22, c2, m2);
      }
      if constexpr (FV > 3)
      {
        const float32x4_t c3 = vld1q_f32(INc + (v0 + 3) * 4);
        a03 = vfmaq_n_f32(a03, c3, m0); a13 = vfmaq_n_f32(a13, c3, m1); a23 = vfmaq_n_f32(a23, c3, m2);
      }
      if constexpr (FV > 4)
      {
        const float32x4_t c4 = vld1q_f32(INc + (v0 + 4) * 4);
        const float32x4_t c5 = vld1q_f32(INc + (v0 + 5) * 4);
        const float32x4_t c6 = vld1q_f32(INc + (v0 + 6) * 4);
        const float32x4_t c7 = vld1q_f32(INc + (v0 + 7) * 4);
        a04 = vfmaq_n_f32(a04, c4, m0); a14 = vfmaq_n_f32(a14, c4, m1); a24 = vfmaq_n_f32(a24, c4, m2);
        a05 = vfmaq_n_f32(a05, c5, m0); a15 = vfmaq_n_f32(a15, c5, m1); a25 = vfmaq_n_f32(a25, c5, m2);
        a06 = vfmaq_n_f32(a06, c6, m0); a16 = vfmaq_n_f32(a16, c6, m1); a26 = vfmaq_n_f32(a26, c6, m2);
        a07 = vfmaq_n_f32(a07, c7, m0); a17 = vfmaq_n_f32(a17, c7, m1); a27 = vfmaq_n_f32(a27, c7, m2);
      }
    }
  }

  for (int k = 0; k < K; ++k)
  {
    const float* NAMTURBO_RESTRICT h = base[k] + v0 * 4;
    const float* NAMTURBO_RESTRICT w = L.W + k * C * C;
    NAMTURBO_LITE_NEON_STEP(0);
    NAMTURBO_LITE_NEON_STEP(1);
    NAMTURBO_LITE_NEON_STEP(2);
  }

  // Fused LeakyReLU + HS update + direct ring-to-ring 1x1 residual per vector (keeps live regs <= 28).
  const float32x4_t slope = vdupq_n_f32(kLeakySlope);
  const float32x4_t lb0 = vdupq_n_f32(L.l1x1_b[0]);
  const float32x4_t lb1 = vdupq_n_f32(L.l1x1_b[1]);
  const float32x4_t lb2 = vdupq_n_f32(L.l1x1_b[2]);

  auto finish_vec = [&](int vec, float32x4_t z0, float32x4_t z1, float32x4_t z2)
  {
    const float32x4_t c0 = vmaxq_f32(z0, vmulq_f32(slope, z0));
    const float32x4_t c1 = vmaxq_f32(z1, vmulq_f32(slope, z1));
    const float32x4_t c2 = vmaxq_f32(z2, vmulq_f32(slope, z2));

    float* hs = HS + vec * 4;
    if constexpr (First)
    {
      vst1q_f32(hs,          c0);
      vst1q_f32(hs + Mp,     c1);
      vst1q_f32(hs + 2 * Mp, c2);
    }
    else if constexpr (Last)
    {
      float* hd = head_dst + vec * 4;
      vst1q_f32(hd,                   vaddq_f32(vld1q_f32(hs),          c0));
      vst1q_f32(hd + head_stride,     vaddq_f32(vld1q_f32(hs + Mp),     c1));
      vst1q_f32(hd + 2 * head_stride, vaddq_f32(vld1q_f32(hs + 2 * Mp), c2));
    }
    else
    {
      vst1q_f32(hs,          vaddq_f32(vld1q_f32(hs),          c0));
      vst1q_f32(hs + Mp,     vaddq_f32(vld1q_f32(hs + Mp),     c1));
      vst1q_f32(hs + 2 * Mp, vaddq_f32(vld1q_f32(hs + 2 * Mp), c2));
    }

    if constexpr (!Last)
    {
      const int off = vec * 4;
      float32x4_t r0 = vfmaq_n_f32(lb0, c0, L.l1x1[0 * C + 0]);
      r0 = vfmaq_n_f32(r0, c1, L.l1x1[1 * C + 0]);
      r0 = vfmaq_n_f32(r0, c2, L.l1x1[2 * C + 0]);
      vst1q_f32(x_out + 0 * x_out_stride + off, vaddq_f32(vld1q_f32(x_in + 0 * x_in_stride + off), r0));

      float32x4_t r1 = vfmaq_n_f32(lb1, c0, L.l1x1[0 * C + 1]);
      r1 = vfmaq_n_f32(r1, c1, L.l1x1[1 * C + 1]);
      r1 = vfmaq_n_f32(r1, c2, L.l1x1[2 * C + 1]);
      vst1q_f32(x_out + 1 * x_out_stride + off, vaddq_f32(vld1q_f32(x_in + 1 * x_in_stride + off), r1));

      float32x4_t r2 = vfmaq_n_f32(lb2, c0, L.l1x1[0 * C + 2]);
      r2 = vfmaq_n_f32(r2, c1, L.l1x1[1 * C + 2]);
      r2 = vfmaq_n_f32(r2, c2, L.l1x1[2 * C + 2]);
      vst1q_f32(x_out + 2 * x_out_stride + off, vaddq_f32(vld1q_f32(x_in + 2 * x_in_stride + off), r2));
    }
  };
  finish_vec(v0, a00, a10, a20);
  if constexpr (FV > 1) finish_vec(v0 + 1, a01, a11, a21);
  if constexpr (FV > 2) finish_vec(v0 + 2, a02, a12, a22);
  if constexpr (FV > 3) finish_vec(v0 + 3, a03, a13, a23);
  if constexpr (FV > 4)
  {
    finish_vec(v0 + 4, a04, a14, a24);
    finish_vec(v0 + 5, a05, a15, a25);
    finish_vec(v0 + 6, a06, a16, a26);
    finish_vec(v0 + 7, a07, a17, a27);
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

  void process_multi(const float* const* in, float* const* out, int n) override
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
  void run_layer(const PackedA2LiteLayer& L, const LayerState& S, LayerState* S_next,
                 int in_ch, int n, int nv) noexcept
  {
    (void)S_next;
    if (L.K == 6)
      layer_tiles<6, First, Last>(L, S, S_next, in_ch, nv);
    else
      layer_tiles<15, First, Last>(L, S, S_next, in_ch, nv);

    if constexpr (Last)
      ring_mirror_fixup_3ch(head_ring_.data(), head_R_, head_stride_, head_mask_, M_, pos_, n);
    else
      ring_mirror_fixup_3ch(S_next->ring.data(), S_next->R, S_next->stride, S_next->mask, M_, pos_, n);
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

  // Head (single output channel): named float32x4_t registers, direct store to out_c.
  template <int T>
  NAMTURBO_FORCEINLINE void head_tile(const PackedA2Lite& P, int oc, const float* const* NAMTURBO_RESTRICT hb,
                                      int v0, float* NAMTURBO_RESTRICT out_c, int n) noexcept
  {
    const float32x4_t b = vdupq_n_f32(P.head_b[oc]);
    float32x4_t a0 = b;
    [[maybe_unused]] float32x4_t a1 = b, a2 = b, a3 = b, a4 = b, a5 = b, a6 = b, a7 = b;
    for (int k = 0; k < kHeadK; ++k)
    {
      const float* NAMTURBO_RESTRICT hk = hb[k] + v0 * 4;
      for (int j = 0; j < C; ++j)
      {
        const float w = P.head_w[oc][k][j];
        const float* NAMTURBO_RESTRICT hj = hk + j * head_stride_;
        a0 = vfmaq_n_f32(a0, vld1q_f32(hj + 0), w);
        if constexpr (T > 1) a1 = vfmaq_n_f32(a1, vld1q_f32(hj + 4),  w);
        if constexpr (T > 2) a2 = vfmaq_n_f32(a2, vld1q_f32(hj + 8),  w);
        if constexpr (T > 3) a3 = vfmaq_n_f32(a3, vld1q_f32(hj + 12), w);
        if constexpr (T > 4) a4 = vfmaq_n_f32(a4, vld1q_f32(hj + 16), w);
        if constexpr (T > 5) a5 = vfmaq_n_f32(a5, vld1q_f32(hj + 20), w);
        if constexpr (T > 6) a6 = vfmaq_n_f32(a6, vld1q_f32(hj + 24), w);
        if constexpr (T > 7) a7 = vfmaq_n_f32(a7, vld1q_f32(hj + 28), w);
      }
    }
    const float scale = P.head_scale;
    const int base_idx = v0 * 4;
    store_head_vec(out_c, base_idx + 0, n, vmulq_n_f32(a0, scale));
    if constexpr (T > 1) store_head_vec(out_c, base_idx + 4,  n, vmulq_n_f32(a1, scale));
    if constexpr (T > 2) store_head_vec(out_c, base_idx + 8,  n, vmulq_n_f32(a2, scale));
    if constexpr (T > 3) store_head_vec(out_c, base_idx + 12, n, vmulq_n_f32(a3, scale));
    if constexpr (T > 4) store_head_vec(out_c, base_idx + 16, n, vmulq_n_f32(a4, scale));
    if constexpr (T > 5) store_head_vec(out_c, base_idx + 20, n, vmulq_n_f32(a5, scale));
    if constexpr (T > 6) store_head_vec(out_c, base_idx + 24, n, vmulq_n_f32(a6, scale));
    if constexpr (T > 7) store_head_vec(out_c, base_idx + 28, n, vmulq_n_f32(a7, scale));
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
    for (int k = 0; k < kHeadK; ++k)
    {
      const float* NAMTURBO_RESTRICT hk = hb[k] + v0 * 4;
      for (int j = 0; j < C; ++j)
      {
        const float wL = P.head_w[0][k][j];
        const float wR = P.head_w[1][k][j];
        const float* NAMTURBO_RESTRICT hj = hk + j * head_stride_;
        const float32x4_t h0 = vld1q_f32(hj + 0);
        l0 = vfmaq_n_f32(l0, h0, wL);
        r0 = vfmaq_n_f32(r0, h0, wR);
        if constexpr (T > 1)
        {
          const float32x4_t h1 = vld1q_f32(hj + 4);
          l1 = vfmaq_n_f32(l1, h1, wL);
          r1 = vfmaq_n_f32(r1, h1, wR);
        }
        if constexpr (T > 2)
        {
          const float32x4_t h2 = vld1q_f32(hj + 8);
          l2 = vfmaq_n_f32(l2, h2, wL);
          r2 = vfmaq_n_f32(r2, h2, wR);
        }
        if constexpr (T > 3)
        {
          const float32x4_t h3 = vld1q_f32(hj + 12);
          l3 = vfmaq_n_f32(l3, h3, wL);
          r3 = vfmaq_n_f32(r3, h3, wR);
        }
      }
    }
    const float scale = P.head_scale;
    const int base_idx = v0 * 4;
    store_head_vec(out0, base_idx + 0, n, vmulq_n_f32(l0, scale));
    store_head_vec(out1, base_idx + 0, n, vmulq_n_f32(r0, scale));
    if constexpr (T > 1)
    {
      store_head_vec(out0, base_idx + 4, n, vmulq_n_f32(l1, scale));
      store_head_vec(out1, base_idx + 4, n, vmulq_n_f32(r1, scale));
    }
    if constexpr (T > 2)
    {
      store_head_vec(out0, base_idx + 8, n, vmulq_n_f32(l2, scale));
      store_head_vec(out1, base_idx + 8, n, vmulq_n_f32(r2, scale));
    }
    if constexpr (T > 3)
    {
      store_head_vec(out0, base_idx + 12, n, vmulq_n_f32(l3, scale));
      store_head_vec(out1, base_idx + 12, n, vmulq_n_f32(r3, scale));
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
