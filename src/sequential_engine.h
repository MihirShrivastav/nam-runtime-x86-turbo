// Sequential composite engine implementing A2Engine: chains multiple sub-model engines in order
// with zero audio-thread allocations.
#pragma once

#include <memory>
#include <vector>

#include "a2_engine.h"

namespace namturbo
{
std::unique_ptr<A2Engine> make_sequential_engine(std::vector<std::unique_ptr<A2Engine>> stages);
} // namespace namturbo
