// PR 1 ARM64 foundation stub for A2-Lite (3 channels).
// Replaced by the hand-tuned AArch64 NEON+FMA engine in PR 2.
#include "a2_neon.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

#include "a2_ref.h"
#include "cpu_features.h"
#include "engine_util.h"

namespace namturbo
{
namespace
{
A2Weights unpack_lite(const PackedA2Lite& p)
{
  constexpr int C = PackedA2Lite::C;
  A2Weights w;
  w.channels = C;
  w.in_channels = p.in_channels;
  w.out_channels = p.out_channels;
  for (int ic = 0; ic < p.in_channels; ++ic)
    w.rechannel[ic].assign(p.rechannel[ic], p.rechannel[ic] + C);
  for (int l = 0; l < kLayers; ++l)
  {
    const PackedA2LiteLayer& src = p.layers[l];
    A2Layer& dst = w.layers[l];
    dst.k = src.K;
    dst.d = src.D;
    dst.conv.assign(src.W, src.W + static_cast<std::size_t>(src.K) * C * C);
    dst.conv_b.assign(src.conv_b, src.conv_b + C);
    for (int ic = 0; ic < p.in_channels; ++ic)
      dst.mixin[ic].assign(src.mixin[ic], src.mixin[ic] + C);
    dst.l1x1.assign(src.l1x1, src.l1x1 + C * C);
    dst.l1x1_b.assign(src.l1x1_b, src.l1x1_b + C);
  }
  for (int oc = 0; oc < p.out_channels; ++oc)
  {
    for (int k = 0; k < kHeadK; ++k)
      w.head_w[oc][k].assign(p.head_w[oc][k], p.head_w[oc][k] + C);
    w.head_b[oc] = p.head_b[oc];
  }
  w.head_scale = p.head_scale;
  return w;
}

class A2LiteNeonStubEngine final : public A2Engine
{
public:
  explicit A2LiteNeonStubEngine(const A2Weights& w) : inner_(make_a2_ref(w)) {}

  void reset(int max_block) override
  {
    inner_->reset(max_block);
    zero_run_ = 0;
    idle_ = false;
    idle_out_.fill(0.0f);
  }
  void process(const float* in, float* out, int n) override
  {
    const float* in_ptrs[kMaxIoChannels] = {};
    float* out_ptrs[kMaxIoChannels] = {};
    in_ptrs[0] = in;
    out_ptrs[0] = out;
    process_multi(in_ptrs, out_ptrs, n);
  }
  void process_multi(const float* const* in, float* const* out, int n) override
  {
    const engine_util::ScopedNoDenormals no_denormals;
    if (n <= 0)
      return;
    const int ich = inner_->in_channels();
    const int och = inner_->out_channels();
    bool all_pos_zero = true;
    for (int ic = 0; ic < ich && all_pos_zero; ++ic)
    {
      for (int i = 0; i < n; ++i)
      {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &in[ic][i], sizeof(bits));
        if (bits != 0u)
        {
          all_pos_zero = false;
          break;
        }
      }
    }
    if (all_pos_zero)
    {
      if (idle_)
      {
        for (int oc = 0; oc < och; ++oc)
          std::fill(out[oc], out[oc] + n, idle_out_[static_cast<std::size_t>(oc)]);
        return;
      }
      inner_->process_multi(in, out, n);
      zero_run_ += n;
      if (zero_run_ >= inner_->receptive_field())
      {
        idle_ = true;
        for (int oc = 0; oc < och; ++oc)
          idle_out_[static_cast<std::size_t>(oc)] = out[oc][n - 1];
      }
      return;
    }
    idle_ = false;
    zero_run_ = 0;
    inner_->process_multi(in, out, n);
  }
  int channels() const override { return inner_->channels(); }
  int in_channels() const override { return inner_->in_channels(); }
  int out_channels() const override { return inner_->out_channels(); }
  int receptive_field() const override { return inner_->receptive_field(); }

private:
  std::unique_ptr<A2Engine> inner_;
  int zero_run_ = 0;
  bool idle_ = false;
  std::array<float, kMaxIoChannels> idle_out_{};
};
} // namespace

std::unique_ptr<A2Engine> make_a2_lite_neon(const A2Weights& weights)
{
  if (!cpu_supports_neon())
    throw std::runtime_error("NEON engine requires ARM64 NEON");
  if (weights.channels != 3)
    throw std::invalid_argument("make_a2_lite_neon: A2-Lite (3 channels) only");
  return std::make_unique<A2LiteNeonStubEngine>(weights);
}

std::unique_ptr<A2Engine> make_a2_lite_neon_packed(std::shared_ptr<const PackedA2Lite> packed, uint32_t initial_position)
{
  (void)initial_position;
  if (!cpu_supports_neon())
    throw std::runtime_error("NEON engine requires ARM64 NEON");
  if (!packed)
    throw std::invalid_argument("make_a2_lite_neon_packed: null weights");
  return std::make_unique<A2LiteNeonStubEngine>(unpack_lite(*packed));
}

std::unique_ptr<A2Engine> make_a2_lite_neon_at_position(const A2Weights& weights, uint32_t initial_position)
{
  (void)initial_position;
  return make_a2_lite_neon(weights);
}
} // namespace namturbo
