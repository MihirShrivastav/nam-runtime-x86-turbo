// Linear (FIR / IR) engine implementing A2Engine:
// - Short kernels (<= 512 taps): AVX2/FMA direct FIR over a contiguous sliding history buffer.
// - Long kernels (> 512 taps): zero-latency Uniformly Partitioned FFT Overlap-Save (256-sample AVX2 direct head +
//   512-point partitioned FFT tail). Zero external dependencies, zero audio-thread allocations.
#pragma once

#include <memory>
#include <vector>

#include "a2_engine.h"

namespace namturbo
{
struct LinearWeights
{
  int in_channels = 1;
  int out_channels = 1;
  int receptive_field = 1;
  // Equal-channel (C->C): 1 shared impulse + 1 shared bias.
  // One-to-many (1->N): N impulses + N biases.
  // Many-to-one (N->1): N impulses + 1 bias.
  // Each impulse is in causal order: impulse[0] multiplies x[n], impulse[k] multiplies x[n - k].
  std::vector<std::vector<float>> impulses;
  std::vector<float> biases;
};

std::unique_ptr<A2Engine> make_linear_engine(std::shared_ptr<const LinearWeights> weights);
} // namespace namturbo
