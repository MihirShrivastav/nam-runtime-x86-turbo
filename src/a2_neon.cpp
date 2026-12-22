// PR 1 ARM64 foundation stub for A2-Full (8 channels).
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
A2Weights unpack_full(const PackedA2Full& p)
{
  A2Weights w;
  w.channels = 8;
  w.in_channels = p.in_channels;
  w.out_channels = p.out_channels;
  for (int ic = 0; ic < p.in_channels; ++ic)
    std::copy(p.rechannel[ic], p.rechannel[ic] + 8, w.rechannel[static_cast<std::size_t>(ic)].begin());
  for (int l = 0; l < kLayers; ++l)
  {
    const PackedA2FullLayer& src = p.layers[static_cast<std::size_t>(l)];
    A2Layer& dst = w.layers[static_cast<std::size_t>(l)];
    dst.k = src.K;
    dst.d = src.D;
    dst.conv.assign(src.W.data(), src.W.data() + static_cast<std::size_t>(src.K) * 64);
    std::copy(src.conv_b, src.conv_b + 8, dst.conv_b.begin());
    for (int ic = 0; ic < p.in_channels; ++ic)
      std::copy(src.mixin[ic], src.mixin[ic] + 8, dst.mixin[static_cast<std::size_t>(ic)].begin());
    std::copy(src.l1x1, src.l1x1 + 64, dst.l1x1.begin());
    std::copy(src.l1x1_b, src.l1x1_b + 8, dst.l1x1_b.begin());
  }
  for (int oc = 0; oc < p.out_channels; ++oc)
  {
    for (int k = 0; k < kHeadK; ++k)
      std::copy(p.head_w[oc][k], p.head_w[oc][k] + 8, w.head_w[static_cast<std::size_t>(oc)][static_cast<std::size_t>(k)].begin());
    w.head_b[static_cast<std::size_t>(oc)] = p.head_b[oc];
  }
  w.head_scale = p.head_scale;
  return w;
}

class A2NeonStubEngine final : public A2Engine
{
public:
  explicit A2NeonStubEngine(const A2Weights& w) : inner_(make_a2_ref(w)) {}

  void reset(int max_block) override
  {
    inner_->reset(max_block);
    zero_run_ = 0;
    idle_ = false;
    idle_out_.fill(0.0f);
  }
  void reset(int max_block, bool prewarm) override
  {
    inner_->reset(max_block, prewarm);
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
      if (zero_run_ >= inner_->prewarm_samples())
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
  int in_channels() const override { return inner_->in_channels(); }
  int out_channels() const override { return inner_->out_channels(); }
  int prewarm_samples() const override { return inner_->prewarm_samples(); }

private:
  std::unique_ptr<A2Engine> inner_;
  int zero_run_ = 0;
  bool idle_ = false;
  std::array<float, kMaxIoChannels> idle_out_{};
};
} // namespace

std::unique_ptr<A2Engine> make_a2_neon(const A2Weights& weights)
{
  if (!cpu_supports_neon())
    throw std::runtime_error("NEON engine requires ARM64 NEON");
  if (weights.channels != 8)
    throw std::invalid_argument("make_a2_neon: A2-Full (8 channels) only");
  return std::make_unique<A2NeonStubEngine>(weights);
}

std::unique_ptr<A2Engine> make_a2_neon_packed(std::shared_ptr<const PackedA2Full> packed, uint32_t initial_position)
{
  (void)initial_position;
  if (!cpu_supports_neon())
    throw std::runtime_error("NEON engine requires ARM64 NEON");
  if (!packed)
    throw std::invalid_argument("make_a2_neon_packed: null weights");
  return std::make_unique<A2NeonStubEngine>(unpack_full(*packed));
}

std::unique_ptr<A2Engine> make_a2_neon_at_position(const A2Weights& weights, uint32_t initial_position)
{
  (void)initial_position;
  return make_a2_neon(weights);
}
} // namespace namturbo
