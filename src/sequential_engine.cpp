#include "sequential_engine.h"

#include <algorithm>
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

    const std::size_t inter = stages_.size() > 1 ? stages_.size() - 1 : 0;
    stage_bufs_.resize(inter);
    stage_ptrs_.resize(inter);
    for (std::size_t i = 0; i < inter; ++i)
    {
      const int ch = stages_[i]->out_channels();
      stage_bufs_[i].resize(static_cast<std::size_t>(ch));
      stage_ptrs_[i].resize(static_cast<std::size_t>(ch));
      for (int c = 0; c < ch; ++c)
      {
        stage_bufs_[i][static_cast<std::size_t>(c)].assign(static_cast<std::size_t>(max_block_), 0.0f);
        stage_ptrs_[i][static_cast<std::size_t>(c)] = stage_bufs_[i][static_cast<std::size_t>(c)].data();
      }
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

    if (stages_.size() == 1)
    {
      stages_[0]->process_multi(in, out, n);
      return;
    }

    stages_[0]->process_multi(in, stage_ptrs_[0].data(), n);
    for (std::size_t i = 1; i + 1 < stages_.size(); ++i)
      stages_[i]->process_multi(stage_ptrs_[i - 1].data(), stage_ptrs_[i].data(), n);
    stages_.back()->process_multi(stage_ptrs_.back().data(), out, n);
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
  std::vector<std::vector<std::vector<float>>> stage_bufs_;
  std::vector<std::vector<float*>> stage_ptrs_;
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
