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
  std::vector<float> impulse; // causal order: impulse[0] multiplies x[n], impulse[k] multiplies x[n - k]
  float bias = 0.0f;
};

std::unique_ptr<A2Engine> make_linear_engine(std::shared_ptr<const LinearWeights> weights);
} // namespace namturbo
