#include "a2_dispatch.h"

#include <stdexcept>

#include "arch.h"
#if defined(NAMTURBO_ARCH_X86)
  #include "a2_avx2.h"
#elif defined(NAMTURBO_ARCH_ARM64)
  #include "a2_neon.h"
#endif
#include "a2_ref.h"

namespace namturbo
{
Backend choose_backend(const CpuFeatures& cpu, Backend requested)
{
  const bool avx2_ok = cpu.avx2 && cpu.fma;
  const bool neon_ok = cpu.neon;
  switch (requested)
  {
    case Backend::Scalar: return Backend::Scalar;
    case Backend::Avx2:
      if (!avx2_ok)
        throw std::runtime_error("AVX2 backend requested, but this CPU or OS does not support AVX2 and FMA");
      return Backend::Avx2;
    case Backend::Neon:
      if (!neon_ok)
        throw std::runtime_error("NEON backend requested, but this CPU or OS does not support NEON");
      return Backend::Neon;
    case Backend::Auto: break;
  }
  if (avx2_ok)
    return Backend::Avx2;
  if (neon_ok)
    return Backend::Neon;
  return Backend::Scalar;
}

std::unique_ptr<A2Engine> make_a2_engine(const A2Weights& weights, Backend requested, Backend* chosen)
{
  Backend b = choose_backend(detect_cpu(), requested);
  if (is_accelerated(b) && weights.channels != 8 && weights.channels != 3)
  {
    if (requested == Backend::Avx2 || requested == Backend::Neon)
      throw std::invalid_argument("the SIMD backend runs A2-Full (8 channels) and A2-Lite (3 channels) only");
    b = Backend::Scalar;
  }
  if (chosen)
    *chosen = b;
  if (b == Backend::Scalar)
    return make_a2_ref(weights);
#if defined(NAMTURBO_ARCH_X86)
  if (b == Backend::Avx2)
    return weights.channels == 8 ? make_a2_avx2(weights) : make_a2_lite_avx2(weights);
#elif defined(NAMTURBO_ARCH_ARM64)
  if (b == Backend::Neon)
    return weights.channels == 8 ? make_a2_neon(weights) : make_a2_lite_neon(weights);
#endif
  throw std::runtime_error("requested SIMD backend is not compiled for this target architecture");
}

std::unique_ptr<A2Engine> make_a2_simd(const A2Weights& weights)
{
#if defined(NAMTURBO_ARCH_X86)
  return make_a2_avx2(weights);
#elif defined(NAMTURBO_ARCH_ARM64)
  return make_a2_neon(weights);
#else
  return make_a2_ref(weights);
#endif
}

std::unique_ptr<A2Engine> make_a2_simd_packed(std::shared_ptr<const PackedA2Full> packed, uint32_t initial_position)
{
#if defined(NAMTURBO_ARCH_X86)
  return make_a2_avx2_packed(std::move(packed), initial_position);
#elif defined(NAMTURBO_ARCH_ARM64)
  return make_a2_neon_packed(std::move(packed), initial_position);
#else
  (void)packed;
  (void)initial_position;
  throw std::runtime_error("no SIMD backend compiled for this target architecture");
#endif
}

std::unique_ptr<A2Engine> make_a2_simd_at_position(const A2Weights& weights, uint32_t initial_position)
{
#if defined(NAMTURBO_ARCH_X86)
  return make_a2_avx2_at_position(weights, initial_position);
#elif defined(NAMTURBO_ARCH_ARM64)
  return make_a2_neon_at_position(weights, initial_position);
#else
  (void)initial_position;
  return make_a2_ref(weights);
#endif
}

std::unique_ptr<A2Engine> make_a2_lite_simd(const A2Weights& weights)
{
#if defined(NAMTURBO_ARCH_X86)
  return make_a2_lite_avx2(weights);
#elif defined(NAMTURBO_ARCH_ARM64)
  return make_a2_lite_neon(weights);
#else
  return make_a2_ref(weights);
#endif
}

std::unique_ptr<A2Engine> make_a2_lite_simd_packed(std::shared_ptr<const PackedA2Lite> packed, uint32_t initial_position)
{
#if defined(NAMTURBO_ARCH_X86)
  return make_a2_lite_avx2_packed(std::move(packed), initial_position);
#elif defined(NAMTURBO_ARCH_ARM64)
  return make_a2_lite_neon_packed(std::move(packed), initial_position);
#else
  (void)packed;
  (void)initial_position;
  throw std::runtime_error("no SIMD backend compiled for this target architecture");
#endif
}

std::unique_ptr<A2Engine> make_a2_lite_simd_at_position(const A2Weights& weights, uint32_t initial_position)
{
#if defined(NAMTURBO_ARCH_X86)
  return make_a2_lite_avx2_at_position(weights, initial_position);
#elif defined(NAMTURBO_ARCH_ARM64)
  return make_a2_lite_neon_at_position(weights, initial_position);
#else
  (void)initial_position;
  return make_a2_ref(weights);
#endif
}
} // namespace namturbo
