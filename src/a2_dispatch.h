// Run-time choice of A2 engine: the fastest one this CPU, this OS and this model can use.
#pragma once

#include <cstdint>
#include <memory>

#include "a2_engine.h"
#include "a2_packed.h"
#include "a2_weights.h"
#include "cpu_features.h"

namespace namturbo
{
enum class Backend
{
  Auto,
  Scalar, // the reference: always works, far too slow for production
  Avx2,
  Neon
};

// Pure. Auto gives Avx2 on x86-64 when AVX2+FMA are usable, Neon on ARM64 when NEON is usable, else Scalar.
// An explicit Avx2 or Neon request on a CPU without them throws std::runtime_error.
Backend choose_backend(const CpuFeatures& cpu, Backend requested);

// True for backends meant for production. A caller that gets a non-accelerated backend should prefer NAM
// Core's own DSP for that model: it is faster than the reference.
inline bool is_accelerated(Backend b) { return b == Backend::Avx2 || b == Backend::Neon; }

// Throws std::runtime_error as choose_backend does, and std::invalid_argument for an explicit SIMD request
// on a model it cannot run (the SIMD engines are A2-Full and A2-Lite). With Auto, such a model gets the Scalar engine.
// `chosen`, if given, receives the backend actually used.
std::unique_ptr<A2Engine> make_a2_engine(const A2Weights& weights, Backend requested, Backend* chosen = nullptr);

// Architecture-neutral SIMD factories (AVX2 on x86-64, NEON on ARM64).
std::unique_ptr<A2Engine> make_a2_simd(const A2Weights& weights);
std::unique_ptr<A2Engine> make_a2_simd_packed(std::shared_ptr<const PackedA2Full> packed, uint32_t initial_position = 0);
std::unique_ptr<A2Engine> make_a2_simd_at_position(const A2Weights& weights, uint32_t initial_position);

std::unique_ptr<A2Engine> make_a2_lite_simd(const A2Weights& weights);
std::unique_ptr<A2Engine> make_a2_lite_simd_packed(std::shared_ptr<const PackedA2Lite> packed, uint32_t initial_position = 0);
std::unique_ptr<A2Engine> make_a2_lite_simd_at_position(const A2Weights& weights, uint32_t initial_position);
} // namespace namturbo
