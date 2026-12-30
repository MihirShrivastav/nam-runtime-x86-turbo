#include "sequential_engine.h"
#include "engine_util.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace namturbo
{
namespace
{
class SequentialEngine final : public A2Engine
{
public:
  explicit SequentialEngine(std::vector<std::unique_ptr<A2Engine>> stages)
    : stages_(std::move(stages))
  {
    if (stages_.empty())
      throw std::invalid_argument("SequentialEngine: stages must not be empty");
    for (std::size_t i = 0; i < stages_.size(); ++i)
    {
      if (!stages_[i])
        throw std::invalid_argument("SequentialEngine: null stage engine");
      if (i > 0 && stages_[i - 1]->out_channels() != stages_[i]->in_channels())
        throw std::invalid_argument("SequentialEngine: adjacent stage channel mismatch");
    }
    in_ch_ = stages_.front()->in_channels();
    out_ch_ = stages_.back()->out_channels();
  }

  int in_channels() const override { return in_ch_; }
  int out_channels() const override { return out_ch_; }

  void reset(int max_block) override
  {
    reset(max_block, true);
  }

  void reset(int max_block, bool prewarm) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("SequentialEngine: max_block out of range");
    max_block_ = max_block;
    const bool chain_prewarm = prewarm && stages_.size() > 1;
    for (auto& s : stages_)
      s->reset(max_block, chain_prewarm ? false : prewarm);

    // Allocate at most 2 contiguous 64-byte aligned ping-pong slabs for all intermediate stages.
    const std::size_t num_slabs = stages_.size() > 2 ? 2 : (stages_.size() == 2 ? 1 : 0);
    int max_inter_ch = 0;
    for (std::size_t i = 0; i + 1 < stages_.size(); ++i)
      max_inter_ch = std::max(max_inter_ch, stages_[i]->out_channels());
    const std::size_t stride = static_cast<std::size_t>(((max_block_ + 15) / 16) * 16);
    for (std::size_t b = 0; b < num_slabs; ++b)
    {
      ping_pong_[b].assign_zero(static_cast<std::size_t>(max_inter_ch) * stride);
      for (int c = 0; c < max_inter_ch; ++c)
        slab_ptrs_[b][static_cast<std::size_t>(c)] = ping_pong_[b].data() + static_cast<std::size_t>(c) * stride;
    }
    ready_ = true;

    if (chain_prewarm)
    {
      std::vector<float> zeros(static_cast<std::size_t>(max_block_), 0.0f);
      std::vector<float> sink(static_cast<std::size_t>(max_block_), 0.0f);
      const float* in_ptrs[kMaxIoChannels] = {};
      float* out_ptrs[kMaxIoChannels] = {};
      for (int ic = 0; ic < in_ch_; ++ic)
        in_ptrs[ic] = zeros.data();
      for (int oc = 0; oc < out_ch_; ++oc)
        out_ptrs[oc] = sink.data();
      for (int left = prewarm_samples(); left > 0;)
      {
        const int k = std::min(left, max_block_);
        process_multi(in_ptrs, out_ptrs, k);
        left -= k;
      }
    }
  }

  void process(const float* in, float* out, int n) override
  {
    if (in_ch_ != 1 || out_ch_ != 1)
      throw std::invalid_argument("SequentialEngine: mono process() requires a 1->1 model");
    const float* in_ptrs[kMaxIoChannels] = {in};
    float* out_ptrs[kMaxIoChannels] = {out};
    process_multi(in_ptrs, out_ptrs, n);
  }

  void process_multi(const float* const* in, float* const* out, int n) override
  {
    if (!ready_ || !in || !out || n < 1 || n > max_block_)
      throw std::invalid_argument("SequentialEngine: invalid process call");
    engine_util::ScopedNoDenormals no_denormals;
    process_multi_inner(in, out, n);
  }

  void process_multi_inner(const float* const* in, float* const* out, int n) override
  {
    if (!ready_ || !in || !out || n < 1 || n > max_block_)
      throw std::invalid_argument("SequentialEngine: invalid process call");

    if (stages_.size() == 1)
    {
      stages_[0]->process_multi_inner(in, out, n);
      return;
    }

    stages_[0]->process_multi_inner(in, slab_ptrs_[0].data(), n);
    std::size_t cur = 0;
    for (std::size_t i = 1; i + 1 < stages_.size(); ++i)
    {
      const std::size_t next = 1 - cur;
      stages_[i]->process_multi_inner(slab_ptrs_[cur].data(), slab_ptrs_[next].data(), n);
      cur = next;
    }
    stages_.back()->process_multi_inner(slab_ptrs_[cur].data(), out, n);
  }

  int prewarm_samples() const override
  {
    long long total = 0;
    for (const auto& s : stages_)
      total += static_cast<long long>(s->prewarm_samples());
    // Cap so swap replay stays well within Processor's history ring buffer.
    constexpr long long kMaxPrewarm = 30000;
    return static_cast<int>(std::min(total, kMaxPrewarm));
  }

private:
  std::vector<std::unique_ptr<A2Engine>> stages_;
  std::array<engine_util::AlignedFloats, 2> ping_pong_{};
  std::array<std::array<float*, kMaxIoChannels>, 2> slab_ptrs_{};
  int in_ch_ = 1;
  int out_ch_ = 1;
  int max_block_ = 0;
  bool ready_ = false;
};
} // namespace

std::unique_ptr<A2Engine> make_sequential_engine(std::vector<std::unique_ptr<A2Engine>> stages)
{
  return std::make_unique<SequentialEngine>(std::move(stages));
}
} // namespace namturbo
