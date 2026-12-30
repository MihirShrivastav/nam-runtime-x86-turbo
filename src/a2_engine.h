// The interface every A2 engine implements (the scalar reference and the AVX2 engines).
#pragma once

namespace namturbo
{
// Largest block any engine accepts. Hosts use 32..8192; the cap keeps ring-buffer sizes and memory bounded.
constexpr int kMaxEngineBlock = 65536;
// Maximum supported audio input/output channel count per model (mono=1, stereo=2, up to 8).
constexpr int kMaxIoChannels = 8;

class A2Engine
{
public:
  virtual ~A2Engine() = default;

  virtual int in_channels() const { return 1; }
  virtual int out_channels() const { return 1; }

  // Clear all state, then prewarm the way NAM Core does: feed prewarm_samples() frames of silence.
  // max_block is the largest n that process() will be called with, 1..kMaxEngineBlock, otherwise
  // std::invalid_argument. May allocate.
  virtual void reset(int max_block) = 0;

  // Same as reset(max_block), but allows skipping the silence prewarm when the caller is about to replay at least
  // prewarm_samples() frames of real input history (e.g. prepare_swap).
  virtual void reset(int max_block, bool prewarm)
  {
    (void)prewarm;
    reset(max_block);
  }

  // Mono, 1 <= n <= max_block, otherwise std::invalid_argument (also before the first reset()). `in` and
  // `out` may be the same buffer (in-place) but must not otherwise overlap. Must not allocate or block.
  virtual void process(const float* in, float* out, int n) = 0;

  // Multichannel, 1 <= n <= max_block. `in` has in_channels() pointers, `out` has out_channels() pointers.
  // Default implementation delegates to mono process() for 1->1 engines.
  virtual void process_multi(const float* const* in, float* const* out, int n)
  {
    process(in[0], out[0], n);
  }

  // Same as process_multi, assuming the caller already holds ScopedNoDenormals (e.g. Processor or SequentialEngine).
  // Avoids redundant MXCSR/FPCR reads across 2x/4x oversampling phases and sequential stages.
  virtual void process_multi_inner(const float* const* in, float* const* out, int n)
  {
    process_multi(in, out, n);
  }

  virtual int prewarm_samples() const = 0;
};
} // namespace namturbo
