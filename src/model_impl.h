// The inside of namturbo::Model, shared by model.cpp and processor.cpp. Not a public header.
#pragma once

#include <memory>
#include <vector>

#include "a2_engine.h"
#include "a2_packed.h"
#include "a2_weights.h"
#include "linear_engine.h"
#include "namturbo/model.h"

namespace namturbo
{
enum class ModelKind
{
  A2,
  Linear,
  Sequential
};

struct Model::Impl
{
  ModelKind kind = ModelKind::A2;
  std::shared_ptr<const PackedA2Lite> packed_lite;
  std::shared_ptr<const PackedA2Full> packed_full;
  std::shared_ptr<const LinearWeights> linear;
  std::vector<std::shared_ptr<const Impl>> stages;
  ModelInfo info;

  static std::shared_ptr<const Impl> build(const A2File& parsed);
  std::unique_ptr<A2Engine> make_engine_raw(Variant variant) const;
  bool has_slimmable_a2() const noexcept;
};
} // namespace namturbo
