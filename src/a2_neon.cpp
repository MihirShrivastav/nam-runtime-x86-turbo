// AArch64 NEON+FMA A2-Full (8 channels).
//
// Layout: channel-major — each 128-bit NEON register holds 4 consecutive frames of ONE channel.
// Optimizations:
//   - Direct ring-to-ring residual: rechannel writes directly into states_[0].ring, each layer
//     reads X_in from states_[l].ring and writes X_out directly into states_[l+1].ring + 8-channel
//     mirror fixup (eliminates A_ and Y_ scratch buffers completely).
//   - DirectZeroFirst hardware FMA accumulation: accumulates the dilated conv taps from 0.0f and
//     adds (conv_b + mixin * in) after the tap loop. Preserves single-rounded FMA precision
//     (~-130.0 dB broadband, ~-123.2 dB mean DC — >7 dB better than NAM Core) while eliminating
//     19,968 two-level fadd ops/block (~9% of all FP ops) and freeing 8-12 vector registers.
//   - Channel-major FV = 2 (8 frames/tile, divides 32/64/128/256 with zero tail tiles):
//     16 independent FMA chains (saturates both 4-pipe Apple Silicon and 2-pipe Neoverse/Cortex-A)
//     in 20/32 vector registers (16 acc + 2 history ldp + 2 weight ldp) -> zero inner-loop spills
//     on Clang, AppleClang, GCC, and MSVC.
//   - Fused 4-channel-at-a-time 1x1 residual epilogue (25/32 regs, zero A_ traffic) reading
//     existing L.l1x1 directly.
//   - Zero-reduction vectorized head: head_tile<8> processes 32 frames/tile (4x fewer weight loads,
//     zero horizontal reductions), plus fused stereo head_tile_2oc<4> for 1->2 / 2->2 models.
//   - L1D conflict-free ring stride guard prevents 4 KB / 16 KB set-associativity aliasing across
//     the 8 channel pointers on both 64 KB (Neoverse) and 128 KB (Apple Silicon) L1D caches.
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

// GCC's pre-RA scheduler (sched1) can hoist loads across wide NEON tiles and trigger vector spills;
// post-RA sched2 remains enabled for target-specific latency scheduling.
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

constexpr int C = 8;
constexpr float kLeakySlope = 0.01f;

struct LayerState
{
  int R = 0, stride = 0; // stride: floats between one channel's ring and the next (multiple of 4)
  uint32_t mask = 0;
  AlignedFloats ring; // C channels of `stride` floats: R slots, then Mp mirrored, then 4 spare
};

inline int round_up4(int v) noexcept { return (v + 3) & ~3; }

// Ensure channel-to-channel stride (in floats) is a multiple of 4 and never a multiple of 1024
// (4 KB), preventing L1D set-associativity conflict misses across the 8 channel pointers.
inline int conflict_free_stride(int min_floats) noexcept
{
  int s = round_up4(min_floats);
  if ((s & 1023) == 0)
    s += 16;
  return s;
}

NAMTURBO_FORCEINLINE void copy_floats(float* NAMTURBO_RESTRICT dst, const float* NAMTURBO_RESTRICT src, int count) noexcept
{
  int i = 0;
  for (; i + 8 <= count; i += 8)
  {
    vst1q_f32(dst + i,     vld1q_f32(src + i));
    vst1q_f32(dst + i + 4, vld1q_f32(src + i + 4));
  }
  for (; i + 4 <= count; i += 4)
    vst1q_f32(dst + i, vld1q_f32(src + i));
  for (; i < count; ++i)
    dst[i] = src[i];
}

// Maintain the 8-channel power-of-two ring + mirrored tail after `n` samples (padded up to nv*4)
// were written directly at `ring + c * stride + (pos & mask)`.
NAMTURBO_FORCEINLINE void ring_mirror_fixup_8ch(float* ring, int R, int stride, uint32_t mask, int Mp, uint32_t pos, int n) noexcept
{
  const int wp = static_cast<int>(pos & mask);
  if (wp + n > R)
  {
    const int wrap = wp + n - R;
    for (int c = 0; c < C; ++c)
      copy_floats(ring + size_t(c) * stride, ring + size_t(c) * stride + R, wrap);
  }
  if (wp < Mp)
  {
    const int end = std::min(std::min(wp + n, R), Mp);
    if (end > wp)
    {
      const int cnt = end - wp;
      for (int c = 0; c < C; ++c)
        copy_floats(ring + size_t(c) * stride + R + wp, ring + size_t(c) * stride + wp, cnt);
    }
  }
}

// Channel-major conv step for input channel j (0..7) across FV frame vectors (FV in {1, 2}).
// 16 accumulators + 2 history (ldp q) + 2 weights (ldp q) = 20/32 vector regs -> zero spills.
#define NAMTURBO_FULL_CM_STEP(j)                                              \
  do                                                                          \
  {                                                                           \
    const float* hj = h + size_t(j) * stride;                                 \
    const float32x4_t h0 = vld1q_f32(hj);                                     \
    [[maybe_unused]] float32x4_t h1 = h0;                                     \
    if constexpr (FV > 1) h1 = vld1q_f32(hj + 4);                             \
    const float32x4_t wl = vld1q_f32(w + (j) * C);                            \
    const float32x4_t wh = vld1q_f32(w + (j) * C + 4);                        \
    a00 = vfmaq_laneq_f32(a00, h0, wl, 0);                                    \
    if constexpr (FV > 1) a01 = vfmaq_laneq_f32(a01, h1, wl, 0);              \
    a10 = vfmaq_laneq_f32(a10, h0, wl, 1);                                    \
    if constexpr (FV > 1) a11 = vfmaq_laneq_f32(a11, h1, wl, 1);              \
    a20 = vfmaq_laneq_f32(a20, h0, wl, 2);                                    \
    if constexpr (FV > 1) a21 = vfmaq_laneq_f32(a21, h1, wl, 2);              \
    a30 = vfmaq_laneq_f32(a30, h0, wl, 3);                                    \
    if constexpr (FV > 1) a31 = vfmaq_laneq_f32(a31, h1, wl, 3);              \
    a40 = vfmaq_laneq_f32(a40, h0, wh, 0);                                    \
    if constexpr (FV > 1) a41 = vfmaq_laneq_f32(a41, h1, wh, 0);              \
    a50 = vfmaq_laneq_f32(a50, h0, wh, 1);                                    \
    if constexpr (FV > 1) a51 = vfmaq_laneq_f32(a51, h1, wh, 1);              \
    a60 = vfmaq_laneq_f32(a60, h0, wh, 2);                                    \
    if constexpr (FV > 1) a61 = vfmaq_laneq_f32(a61, h1, wh, 2);              \
    a70 = vfmaq_laneq_f32(a70, h0, wh, 3);                                    \
    if constexpr (FV > 1) a71 = vfmaq_laneq_f32(a71, h1, wh, 3);              \
  } while (0)

// One tile of FV vectors (4*FV frames, FV in {1, 2}):
//   1. Dilated conv accumulated from 0.0f (DirectZeroFirst hardware FMA).
//   2. Add (conv_b + mixin * in), in-place LeakyReLU, and contiguous HS update.
//   3. Fused 4-channel-at-a-time 1x1 + residual directly from states_[l].ring to states_[l+1].ring.
template <int FV, int K, bool First, bool Last>
NAMTURBO_FORCEINLINE NAMTURBO_NO_SCHED1 void layer_tile(
    const PackedA2FullLayer& L, int stride, const float* const* NAMTURBO_RESTRICT base,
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
  const float* NAMTURBO_RESTRICT W = L.W.data();

  const float32x4_t z = vdupq_n_f32(0.0f);
  float32x4_t a00 = z, a10 = z, a20 = z, a30 = z, a40 = z, a50 = z, a60 = z, a70 = z;
  [[maybe_unused]] float32x4_t a01 = z, a11 = z, a21 = z, a31 = z, a41 = z, a51 = z, a61 = z, a71 = z;

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
  for (int k = 0; k < K; ++k)
  {
    const float* NAMTURBO_RESTRICT h = base[k] + off;
    const float* NAMTURBO_RESTRICT w = W + size_t(k) * 64;
    NAMTURBO_FULL_CM_STEP(0);
    NAMTURBO_FULL_CM_STEP(1);
    NAMTURBO_FULL_CM_STEP(2);
    NAMTURBO_FULL_CM_STEP(3);
    NAMTURBO_FULL_CM_STEP(4);
    NAMTURBO_FULL_CM_STEP(5);
    NAMTURBO_FULL_CM_STEP(6);
    NAMTURBO_FULL_CM_STEP(7);
  }

  // Add (conv_b + mixin * in), apply in-place LeakyReLU, and update HS per channel.
  const float* NAMTURBO_RESTRICT IN0 = IN + off;
  const float32x4_t in0 = vld1q_f32(IN0);
  [[maybe_unused]] float32x4_t in1 = in0;
  if constexpr (FV > 1)
    in1 = vld1q_f32(IN0 + 4);

  {
    const float32x4_t cb_lo = vld1q_f32(L.conv_b);
    const float32x4_t mx_lo = vld1q_f32(L.mixin[0]);
    a00 = vaddq_f32(a00, vfmaq_laneq_f32(vdupq_laneq_f32(cb_lo, 0), in0, mx_lo, 0));
    a10 = vaddq_f32(a10, vfmaq_laneq_f32(vdupq_laneq_f32(cb_lo, 1), in0, mx_lo, 1));
    a20 = vaddq_f32(a20, vfmaq_laneq_f32(vdupq_laneq_f32(cb_lo, 2), in0, mx_lo, 2));
    a30 = vaddq_f32(a30, vfmaq_laneq_f32(vdupq_laneq_f32(cb_lo, 3), in0, mx_lo, 3));
    if constexpr (FV > 1)
    {
      a01 = vaddq_f32(a01, vfmaq_laneq_f32(vdupq_laneq_f32(cb_lo, 0), in1, mx_lo, 0));
      a11 = vaddq_f32(a11, vfmaq_laneq_f32(vdupq_laneq_f32(cb_lo, 1), in1, mx_lo, 1));
      a21 = vaddq_f32(a21, vfmaq_laneq_f32(vdupq_laneq_f32(cb_lo, 2), in1, mx_lo, 2));
      a31 = vaddq_f32(a31, vfmaq_laneq_f32(vdupq_laneq_f32(cb_lo, 3), in1, mx_lo, 3));
    }
  }
  {
    const float32x4_t cb_hi = vld1q_f32(L.conv_b + 4);
    const float32x4_t mx_hi = vld1q_f32(L.mixin[0] + 4);
    a40 = vaddq_f32(a40, vfmaq_laneq_f32(vdupq_laneq_f32(cb_hi, 0), in0, mx_hi, 0));
    a50 = vaddq_f32(a50, vfmaq_laneq_f32(vdupq_laneq_f32(cb_hi, 1), in0, mx_hi, 1));
    a60 = vaddq_f32(a60, vfmaq_laneq_f32(vdupq_laneq_f32(cb_hi, 2), in0, mx_hi, 2));
    a70 = vaddq_f32(a70, vfmaq_laneq_f32(vdupq_laneq_f32(cb_hi, 3), in0, mx_hi, 3));
    if constexpr (FV > 1)
    {
      a41 = vaddq_f32(a41, vfmaq_laneq_f32(vdupq_laneq_f32(cb_hi, 0), in1, mx_hi, 0));
      a51 = vaddq_f32(a51, vfmaq_laneq_f32(vdupq_laneq_f32(cb_hi, 1), in1, mx_hi, 1));
      a61 = vaddq_f32(a61, vfmaq_laneq_f32(vdupq_laneq_f32(cb_hi, 2), in1, mx_hi, 2));
      a71 = vaddq_f32(a71, vfmaq_laneq_f32(vdupq_laneq_f32(cb_hi, 3), in1, mx_hi, 3));
    }
  }
  if (in_ch > 1)
  {
    for (int ic = 1; ic < in_ch; ++ic)
    {
      const float* NAMTURBO_RESTRICT INc = IN + size_t(ic) * Mp + off;
      const float32x4_t c0 = vld1q_f32(INc);
      [[maybe_unused]] float32x4_t c1 = c0;
      if constexpr (FV > 1) c1 = vld1q_f32(INc + 4);
      const float32x4_t ml = vld1q_f32(L.mixin[ic]);
      const float32x4_t mh = vld1q_f32(L.mixin[ic] + 4);
      a00 = vfmaq_laneq_f32(a00, c0, ml, 0); if constexpr (FV > 1) a01 = vfmaq_laneq_f32(a01, c1, ml, 0);
      a10 = vfmaq_laneq_f32(a10, c0, ml, 1); if constexpr (FV > 1) a11 = vfmaq_laneq_f32(a11, c1, ml, 1);
      a20 = vfmaq_laneq_f32(a20, c0, ml, 2); if constexpr (FV > 1) a21 = vfmaq_laneq_f32(a21, c1, ml, 2);
      a30 = vfmaq_laneq_f32(a30, c0, ml, 3); if constexpr (FV > 1) a31 = vfmaq_laneq_f32(a31, c1, ml, 3);
      a40 = vfmaq_laneq_f32(a40, c0, mh, 0); if constexpr (FV > 1) a41 = vfmaq_laneq_f32(a41, c1, mh, 0);
      a50 = vfmaq_laneq_f32(a50, c0, mh, 1); if constexpr (FV > 1) a51 = vfmaq_laneq_f32(a51, c1, mh, 1);
      a60 = vfmaq_laneq_f32(a60, c0, mh, 2); if constexpr (FV > 1) a61 = vfmaq_laneq_f32(a61, c1, mh, 2);
      a70 = vfmaq_laneq_f32(a70, c0, mh, 3); if constexpr (FV > 1) a71 = vfmaq_laneq_f32(a71, c1, mh, 3);
    }
  }

  const float32x4_t slope = vdupq_n_f32(kLeakySlope);
  auto act_hs_ch = [&](int c, float32x4_t& x0, float32x4_t& x1) noexcept
  {
    (void)x1;
    x0 = vmaxq_f32(x0, vmulq_f32(slope, x0));
    if constexpr (FV > 1)
      x1 = vmaxq_f32(x1, vmulq_f32(slope, x1));
    float* NAMTURBO_RESTRICT hs_c = HS + size_t(c) * Mp + off;
    if constexpr (First)
    {
      vst1q_f32(hs_c, x0);
      if constexpr (FV > 1) vst1q_f32(hs_c + 4, x1);
    }
    else if constexpr (Last)
    {
      float* NAMTURBO_RESTRICT hd_c = head_dst + size_t(c) * head_stride + off;
      vst1q_f32(hd_c, vaddq_f32(vld1q_f32(hs_c), x0));
      if constexpr (FV > 1) vst1q_f32(hd_c + 4, vaddq_f32(vld1q_f32(hs_c + 4), x1));
    }
    else
    {
      vst1q_f32(hs_c, vaddq_f32(vld1q_f32(hs_c), x0));
      if constexpr (FV > 1) vst1q_f32(hs_c + 4, vaddq_f32(vld1q_f32(hs_c + 4), x1));
    }
  };
  act_hs_ch(0, a00, a01);
  act_hs_ch(1, a10, a11);
  act_hs_ch(2, a20, a21);
  act_hs_ch(3, a30, a31);
  act_hs_ch(4, a40, a41);
  act_hs_ch(5, a50, a51);
  act_hs_ch(6, a60, a61);
  act_hs_ch(7, a70, a71);

  // Fused 1x1 + residual update: 4 output channels at a time using existing L.l1x1[j*8 + 0..3 / 4..7].
  // Peak vector regs = 16 (activated a00..a71) + 8 (r00..r31) + 1 (wv) = 25/32 -> zero spills.
  if constexpr (!Last)
  {
    const float* NAMTURBO_RESTRICT w1 = L.l1x1;
    auto do_res4 = [&](int o_base, int w_off) noexcept
    {
      const float32x4_t rb = vld1q_f32(L.l1x1_b + o_base);
      float32x4_t r00 = vdupq_laneq_f32(rb, 0);
      float32x4_t r10 = vdupq_laneq_f32(rb, 1);
      float32x4_t r20 = vdupq_laneq_f32(rb, 2);
      float32x4_t r30 = vdupq_laneq_f32(rb, 3);
      [[maybe_unused]] float32x4_t r01 = r00, r11 = r10, r21 = r20, r31 = r30;

#define NAMTURBO_RES4_STEP(j, aj0, aj1)                                       \
  do                                                                          \
  {                                                                           \
    const float32x4_t wv = vld1q_f32(w1 + (j) * C + w_off);                   \
    r00 = vfmaq_laneq_f32(r00, (aj0), wv, 0);                                 \
    if constexpr (FV > 1) r01 = vfmaq_laneq_f32(r01, (aj1), wv, 0);           \
    r10 = vfmaq_laneq_f32(r10, (aj0), wv, 1);                                 \
    if constexpr (FV > 1) r11 = vfmaq_laneq_f32(r11, (aj1), wv, 1);           \
    r20 = vfmaq_laneq_f32(r20, (aj0), wv, 2);                                 \
    if constexpr (FV > 1) r21 = vfmaq_laneq_f32(r21, (aj1), wv, 2);           \
    r30 = vfmaq_laneq_f32(r30, (aj0), wv, 3);                                 \
    if constexpr (FV > 1) r31 = vfmaq_laneq_f32(r31, (aj1), wv, 3);           \
  } while (0)

      NAMTURBO_RES4_STEP(0, a00, a01);
      NAMTURBO_RES4_STEP(1, a10, a11);
      NAMTURBO_RES4_STEP(2, a20, a21);
      NAMTURBO_RES4_STEP(3, a30, a31);
      NAMTURBO_RES4_STEP(4, a40, a41);
      NAMTURBO_RES4_STEP(5, a50, a51);
      NAMTURBO_RES4_STEP(6, a60, a61);
      NAMTURBO_RES4_STEP(7, a70, a71);
#undef NAMTURBO_RES4_STEP

      auto store_res_ch = [&](int oc, float32x4_t x0, float32x4_t x1) noexcept
      {
        (void)x1;
        const float* NAMTURBO_RESTRICT xi = x_in + size_t(oc) * x_in_stride + off;
        float* NAMTURBO_RESTRICT xo = x_out + size_t(oc) * x_out_stride + off;
        vst1q_f32(xo, vaddq_f32(vld1q_f32(xi), x0));
        if constexpr (FV > 1)
          vst1q_f32(xo + 4, vaddq_f32(vld1q_f32(xi + 4), x1));
      };
      store_res_ch(o_base + 0, r00, r01);
      store_res_ch(o_base + 1, r10, r11);
      store_res_ch(o_base + 2, r20, r21);
      store_res_ch(o_base + 3, r30, r31);
    };
    do_res4(0, 0);
    do_res4(4, 4);
  }
}
#undef NAMTURBO_FULL_CM_STEP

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
    Mp_ = round_up4(M_);
    pos_ = initial_pos_;
    silent_count_ = 0;
    idle_ready_ = false;
    std::fill(std::begin(idle_output_), std::end(idle_output_), 0.0f);
    for (int l = 0; l < kLayers; ++l)
    {
      const PackedA2FullLayer& L = packed_->layers[l];
      LayerState& S = states_[l];
      S.R = next_pow2(L.lookback + Mp_);
      S.mask = static_cast<uint32_t>(S.R - 1);
      S.stride = conflict_free_stride(S.R + Mp_ + 4);
      S.ring.assign_zero(size_t(C) * S.stride);
    }
    head_R_ = next_pow2(kHeadK - 1 + Mp_);
    head_mask_ = static_cast<uint32_t>(head_R_ - 1);
    head_stride_ = conflict_free_stride(head_R_ + Mp_ + 4);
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
      throw std::invalid_argument("A2Neon::process: mono process() requires a 1->1 model");
    const float* in_ptrs[kMaxIoChannels] = {in};
    float* out_ptrs[kMaxIoChannels] = {out};
    process_multi(in_ptrs, out_ptrs, n);
  }

  NAMTURBO_NO_SCHED1 void process_multi(const float* const* in, float* const* out, int n) override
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
        const float32x4_t r_lo = vld1q_f32(P.rechannel[0]);
        const float32x4_t r_hi = vld1q_f32(P.rechannel[0] + 4);
        for (int v = 0; v < nv; ++v)
        {
          const float32x4_t x = vld1q_f32(IN + v * 4);
          const int vo = v * 4;
          vst1q_f32(dst0 + size_t(0) * st0 + vo, vmulq_laneq_f32(x, r_lo, 0));
          vst1q_f32(dst0 + size_t(1) * st0 + vo, vmulq_laneq_f32(x, r_lo, 1));
          vst1q_f32(dst0 + size_t(2) * st0 + vo, vmulq_laneq_f32(x, r_lo, 2));
          vst1q_f32(dst0 + size_t(3) * st0 + vo, vmulq_laneq_f32(x, r_lo, 3));
          vst1q_f32(dst0 + size_t(4) * st0 + vo, vmulq_laneq_f32(x, r_hi, 0));
          vst1q_f32(dst0 + size_t(5) * st0 + vo, vmulq_laneq_f32(x, r_hi, 1));
          vst1q_f32(dst0 + size_t(6) * st0 + vo, vmulq_laneq_f32(x, r_hi, 2));
          vst1q_f32(dst0 + size_t(7) * st0 + vo, vmulq_laneq_f32(x, r_hi, 3));
        }
      }
      else if (in_ch == 2)
      {
        for (int c = 0; c < C; ++c)
        {
          const float r0 = P.rechannel[0][c], r1 = P.rechannel[1][c];
          float* dc = dst0 + size_t(c) * st0;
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
          float* dc = dst0 + size_t(c) * st0;
          for (int v = 0; v < nv; ++v)
          {
            float32x4_t acc = vmulq_n_f32(vld1q_f32(IN + v * 4), r0);
            for (int ic = 1; ic < in_ch; ++ic)
              acc = vfmaq_n_f32(acc, vld1q_f32(IN + size_t(ic) * Mp_ + v * 4), P.rechannel[ic][c]);
            vst1q_f32(dc + v * 4, acc);
          }
        }
      }
      ring_mirror_fixup_8ch(S0.ring.data(), S0.R, st0, S0.mask, Mp_, pos_, n);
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
      const PackedA2FullLayer& L, const LayerState& S, LayerState* S_next,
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
      ring_mirror_fixup_8ch(head_ring_.data(), head_R_, head_stride_, head_mask_, Mp_, pos_, n);
    else
      ring_mirror_fixup_8ch(S_next->ring.data(), S_next->R, S_next->stride, S_next->mask, Mp_, pos_, n);
  }

  template <int K, bool First, bool Last>
  NAMTURBO_NO_SCHED1 void layer_tiles(
      const PackedA2FullLayer& L, const LayerState& S, LayerState* S_next, int in_ch, int nv) noexcept
  {
    (void)S_next;
    const float* base[K];
    for (int k = 0; k < K; ++k)
      base[k] = S.ring.data() + ((pos_ - uint32_t((K - 1 - k) * L.D)) & S.mask);
    const float* x_in = S.ring.data() + (pos_ & S.mask);
    float* x_out = Last ? nullptr : (S_next->ring.data() + (pos_ & S_next->mask));
    const int x_out_stride = Last ? 0 : S_next->stride;
    float* head_dst = Last ? (head_ring_.data() + (pos_ & head_mask_)) : nullptr;

    int v = 0;
    for (; v + 2 <= nv; v += 2)
      layer_tile<2, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                    HS_.data(), Mp_, head_dst, head_stride_);
    if (v < nv)
      layer_tile<1, K, First, Last>(L, S.stride, base, v, IN_.data(), in_ch, x_in, S.stride, x_out, x_out_stride,
                                    HS_.data(), Mp_, head_dst, head_stride_);
  }

  // Zero-reduction vectorized head (single output channel): T vectors = 4*T frames (up to 32 frames/tile!).
  // Loads 2 weight Q-vectors once per tap across all 32 frames (4x fewer weight loads, zero hsum).
  template <int T>
  NAMTURBO_FORCEINLINE NAMTURBO_NO_SCHED1 void head_tile(
      const PackedA2Full& P, int oc, const float* const* NAMTURBO_RESTRICT hb,
      int v0, float* NAMTURBO_RESTRICT out_c, int n) noexcept
  {
    const float32x4_t b = vdupq_n_f32(P.head_b[oc]);
    float32x4_t a0 = b;
    [[maybe_unused]] float32x4_t a1 = b, a2 = b, a3 = b, a4 = b, a5 = b, a6 = b, a7 = b;
    const int off = v0 * 4;
    const int hst = head_stride_;
    for (int k = 0; k < kHeadK; ++k)
    {
      const float* NAMTURBO_RESTRICT hk = hb[k] + off;
      const float32x4_t w_lo = vld1q_f32(P.head_w[oc][k]);
      const float32x4_t w_hi = vld1q_f32(P.head_w[oc][k] + 4);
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
      acc_ch(hk + size_t(0) * hst, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, w_lo, 0); });
      acc_ch(hk + size_t(1) * hst, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, w_lo, 1); });
      acc_ch(hk + size_t(2) * hst, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, w_lo, 2); });
      acc_ch(hk + size_t(3) * hst, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, w_lo, 3); });
      acc_ch(hk + size_t(4) * hst, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, w_hi, 0); });
      acc_ch(hk + size_t(5) * hst, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, w_hi, 1); });
      acc_ch(hk + size_t(6) * hst, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, w_hi, 2); });
      acc_ch(hk + size_t(7) * hst, [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, w_hi, 3); });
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
  NAMTURBO_FORCEINLINE NAMTURBO_NO_SCHED1 void head_tile_2oc(
      const PackedA2Full& P, const float* const* NAMTURBO_RESTRICT hb,
      int v0, float* NAMTURBO_RESTRICT out0, float* NAMTURBO_RESTRICT out1, int n) noexcept
  {
    const float32x4_t bL = vdupq_n_f32(P.head_b[0]);
    const float32x4_t bR = vdupq_n_f32(P.head_b[1]);
    float32x4_t l0 = bL, r0 = bR;
    [[maybe_unused]] float32x4_t l1 = bL, l2 = bL, l3 = bL;
    [[maybe_unused]] float32x4_t r1 = bR, r2 = bR, r3 = bR;
    const int off = v0 * 4;
    const int hst = head_stride_;
    for (int k = 0; k < kHeadK; ++k)
    {
      const float* NAMTURBO_RESTRICT hk = hb[k] + off;
      const float32x4_t wLl = vld1q_f32(P.head_w[0][k]), wLh = vld1q_f32(P.head_w[0][k] + 4);
      const float32x4_t wRl = vld1q_f32(P.head_w[1][k]), wRh = vld1q_f32(P.head_w[1][k] + 4);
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
      acc_ch(hk + size_t(0) * hst,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wLl, 0); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wRl, 0); });
      acc_ch(hk + size_t(1) * hst,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wLl, 1); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wRl, 1); });
      acc_ch(hk + size_t(2) * hst,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wLl, 2); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wRl, 2); });
      acc_ch(hk + size_t(3) * hst,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wLl, 3); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wRl, 3); });
      acc_ch(hk + size_t(4) * hst,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wLh, 0); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wRh, 0); });
      acc_ch(hk + size_t(5) * hst,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wLh, 1); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wRh, 1); });
      acc_ch(hk + size_t(6) * hst,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wLh, 2); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wRh, 2); });
      acc_ch(hk + size_t(7) * hst,
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wLh, 3); },
             [&](float32x4_t a, float32x4_t h) { return vfmaq_laneq_f32(a, h, wRh, 3); });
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

  NAMTURBO_NO_SCHED1 void run_head(const PackedA2Full& P, float* const* out, int n, int nv) noexcept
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

  std::shared_ptr<const PackedA2Full> packed_;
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
