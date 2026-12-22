// ARM64 (AArch64 NEON+FMA) implementations of the A2-Full (8 channel) and A2-Lite (3 channel) forward passes.
#pragma once

#include <cstdint>
#include <memory>

#include "a2_engine.h"
#include "a2_packed.h"
#include "a2_weights.h"

namespace namturbo
{
std::unique_ptr<A2Engine> make_a2_neon(const A2Weights& weights);
std::unique_ptr<A2Engine> make_a2_neon_packed(std::shared_ptr<const PackedA2Full> packed, uint32_t initial_position = 0);
std::unique_ptr<A2Engine> make_a2_neon_at_position(const A2Weights& weights, uint32_t initial_position);

std::unique_ptr<A2Engine> make_a2_lite_neon(const A2Weights& weights);
std::unique_ptr<A2Engine> make_a2_lite_neon_packed(std::shared_ptr<const PackedA2Lite> packed, uint32_t initial_position = 0);
std::unique_ptr<A2Engine> make_a2_lite_neon_at_position(const A2Weights& weights, uint32_t initial_position);
} // namespace namturbo
