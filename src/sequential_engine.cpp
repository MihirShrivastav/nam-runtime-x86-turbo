#include "sequential_engine.h"

#include <algorithm>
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
    for (const auto& s : stages_)
      if (!s)
        throw std::invalid_argument("SequentialEngine: null stage engine");
  }

  void reset(int max_block) override
  {
    reset(max_block, true);
  }

  void reset(int max_block, bool prewarm) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("SequentialEngine: max_block out of range");
    max_block_ = max_block;
    for (auto& s : stages_)
      s->reset(max_block, prewarm);
    ready_ = true;
  }

  void process(const float* in, float* out, int n) override
  {
    if (!ready_ || !in || !out || n < 1 || n > max_block_)
      throw std::invalid_argument("SequentialEngine: invalid process call");

    stages_[0]->process(in, out, n);
    for (std::size_t i = 1; i < stages_.size(); ++i)
      stages_[i]->process(out, out, n);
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
  int max_block_ = 0;
  bool ready_ = false;
};
} // namespace

std::unique_ptr<A2Engine> make_sequential_engine(std::vector<std::unique_ptr<A2Engine>> stages)
{
  return std::make_unique<SequentialEngine>(std::move(stages));
}
} // namespace namturbo
