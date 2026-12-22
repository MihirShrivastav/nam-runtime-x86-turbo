#include "namturbo/model.h"

#include <cmath>
#include <limits>

#include "a2_dispatch.h"
#include "model_impl.h"
#include "namturbo/error.h"
#include "sequential_engine.h"

namespace namturbo
{
Model::Model(std::unique_ptr<Impl> impl)
  : impl_(std::move(impl))
{
}

Model::~Model() = default;

std::shared_ptr<const Model> Model::load(const std::filesystem::path& file)
{
  const std::string text = read_model_file(file);
  return load(text.data(), text.size());
}

std::shared_ptr<const Model::Impl> Model::Impl::build(const A2File& parsed)
{
  auto impl = std::make_shared<Model::Impl>();
  impl->info.sample_rate = parsed.meta.sample_rate;
  impl->info.sample_rate_stated = parsed.meta.sample_rate_stated;
  impl->info.loudness_db = parsed.meta.loudness_db;
  impl->info.input_level_dbu = parsed.meta.input_level_dbu;
  impl->info.output_level_dbu = parsed.meta.output_level_dbu;
  impl->info.in_channels = parsed.in_channels();
  impl->info.out_channels = parsed.out_channels();

  if (!parsed.stages.empty())
  {
    impl->kind = ModelKind::Sequential;
    impl->stages.reserve(parsed.stages.size());
    bool any_a2 = false;
    bool all_have_lite = true;
    bool all_have_full = true;
    for (const auto& st : parsed.stages)
    {
      auto child = Model::Impl::build(st);
      if (child->kind != ModelKind::Linear)
        any_a2 = true;
      all_have_lite = all_have_lite && child->info.has_lite;
      all_have_full = all_have_full && child->info.has_full;
      impl->stages.push_back(std::move(child));
    }
    if (!any_a2)
    {
      impl->info.has_lite = true;
      impl->info.has_full = true;
    }
    else if (!all_have_lite && !all_have_full)
    {
      impl->info.has_full = true;
      impl->info.has_lite = false;
    }
    else
    {
      impl->info.has_lite = all_have_lite;
      impl->info.has_full = all_have_full;
    }
  }
  else if (parsed.linear)
  {
    impl->kind = ModelKind::Linear;
    impl->linear = std::make_shared<LinearWeights>(*parsed.linear);
    impl->info.has_lite = true;
    impl->info.has_full = true;
  }
  else
  {
    impl->kind = ModelKind::A2;
    if (parsed.lite)
      impl->packed_lite = pack_a2_lite(*parsed.lite);
    if (parsed.full)
      impl->packed_full = pack_a2_full(*parsed.full);
    impl->info.has_lite = impl->packed_lite != nullptr;
    impl->info.has_full = impl->packed_full != nullptr;
  }
  return impl;
}

std::unique_ptr<A2Engine> Model::Impl::make_engine_raw(Variant variant) const
{
  if (kind == ModelKind::Linear)
    return make_linear_engine(linear);
  if (kind == ModelKind::Sequential)
  {
    std::vector<std::unique_ptr<A2Engine>> stage_engines;
    stage_engines.reserve(stages.size());
    for (const auto& child : stages)
      stage_engines.push_back(child->make_engine_raw(variant));
    return make_sequential_engine(std::move(stage_engines));
  }
  const bool use_full = (variant == Variant::Full) ? (packed_full != nullptr) : (packed_lite == nullptr);
  return use_full ? make_a2_simd_packed(packed_full) : make_a2_lite_simd_packed(packed_lite);
}

bool Model::Impl::has_slimmable_a2() const noexcept
{
  if (kind == ModelKind::A2)
    return packed_full && packed_lite;
  if (kind == ModelKind::Sequential)
  {
    for (const auto& child : stages)
      if (child->has_slimmable_a2())
        return true;
  }
  return false;
}

std::shared_ptr<const Model> Model::load(const void* data, std::size_t size)
{
  if (!data && size != 0)
    throw Error(ErrorCode::InvalidArgument, "the model data pointer is null");
  A2File parsed = parse_a2_file(data, size);
  auto built = Model::Impl::build(parsed);
  auto impl = std::make_unique<Impl>(*built);
  return std::shared_ptr<const Model>(new Model(std::move(impl)));
}

const ModelInfo& Model::info() const noexcept
{
  return impl_->info;
}

bool Model::has(Variant variant) const noexcept
{
  return variant == Variant::Lite ? impl_->info.has_lite : impl_->info.has_full;
}

double db_to_linear(double db) noexcept
{
  return std::isfinite(db) ? std::pow(10.0, db / 20.0) : 0.0;
}

double linear_to_db(double linear) noexcept
{
  if (!(linear > 0.0) || !std::isfinite(linear))
    return -std::numeric_limits<double>::infinity();
  return 20.0 * std::log10(linear);
}

std::optional<double> input_calibration_db(const ModelInfo& info, double interface_input_dbu) noexcept
{
  if (!info.input_level_dbu || !std::isfinite(*info.input_level_dbu) || !std::isfinite(interface_input_dbu))
    return std::nullopt;
  return interface_input_dbu - *info.input_level_dbu;
}

std::optional<double> output_normalization_db(const ModelInfo& info, double target_loudness_db) noexcept
{
  if (!info.loudness_db || !std::isfinite(*info.loudness_db) || !std::isfinite(target_loudness_db))
    return std::nullopt;
  return target_loudness_db - *info.loudness_db;
}

std::optional<double> output_calibration_db(const ModelInfo& info, double interface_output_dbu) noexcept
{
  if (!info.output_level_dbu || !std::isfinite(*info.output_level_dbu) || !std::isfinite(interface_output_dbu))
    return std::nullopt;
  return *info.output_level_dbu - interface_output_dbu;
}
} // namespace namturbo
