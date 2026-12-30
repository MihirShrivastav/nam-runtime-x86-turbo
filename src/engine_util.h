// Small helpers shared by the AVX2 engines (A2-Full and A2-Lite).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

#include "arch.h"

#if defined(_MSC_VER)
  #include <malloc.h>
  #if defined(NAMTURBO_ARCH_ARM64)
    #include <cfloat>
  #endif
#endif
#if defined(NAMTURBO_ARCH_X86)
  #include <xmmintrin.h>
  #define NAMTURBO_FTZ_X86 1
#endif

#if defined(_MSC_VER) && !defined(__clang__)
  #define NAMTURBO_FORCEINLINE __forceinline
  #define NAMTURBO_RESTRICT __restrict
#else
  #define NAMTURBO_FORCEINLINE inline __attribute__((always_inline))
  #define NAMTURBO_RESTRICT __restrict__
#endif

// GCC's pre-RA scheduler (sched1) can hoist loads across wide NEON tiles and trigger vector spills;
// post-RA sched2 remains enabled for target-specific latency scheduling.
#if !defined(NAMTURBO_NO_SCHED1)
  #if defined(__GNUC__) && !defined(__clang__)
    #define NAMTURBO_NO_SCHED1 __attribute__((optimize("no-schedule-insns")))
  #else
    #define NAMTURBO_NO_SCHED1
  #endif
#endif

namespace namturbo
{
namespace engine_util
{
inline int next_pow2(int v)
{
  int p = 1;
  while (p < v)
    p <<= 1;
  return p;
}

// Counts, per thread, the allocations and frees of aligned buffers, which do not go through operator new. The real-time safety test
// (tests/test_realtime.cpp) reads it: the audio thread must not change it.
inline unsigned long long& aligned_buffer_events() noexcept
{
  static thread_local unsigned long long events = 0;
  return events;
}

// Zeroed, 64-byte (cache-line) aligned float storage.
class AlignedFloats
{
public:
  AlignedFloats() = default;
  AlignedFloats(const AlignedFloats&) = delete;
  AlignedFloats& operator=(const AlignedFloats&) = delete;
  AlignedFloats(AlignedFloats&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
  AlignedFloats& operator=(AlignedFloats&& o) noexcept
  {
    if (this != &o)
    {
      release();
      p_ = o.p_;
      o.p_ = nullptr;
    }
    return *this;
  }
  ~AlignedFloats() { release(); }

  void assign_zero(size_t n)
  {
    release();
    ++aligned_buffer_events();
#if defined(_MSC_VER)
    p_ = static_cast<float*>(_aligned_malloc(n * sizeof(float), 64));
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, n * sizeof(float)) != 0)
      p = nullptr;
    p_ = static_cast<float*>(p);
#endif
    if (!p_)
      throw std::bad_alloc();
    std::memset(p_, 0, n * sizeof(float));
  }
  float* data() { return p_; }
  const float* data() const { return p_; }

private:
  void release()
  {
    if (p_)
    {
      ++aligned_buffer_events();
#if defined(_MSC_VER)
      _aligned_free(p_);
#else
      std::free(p_);
#endif
    }
    p_ = nullptr;
  }
  float* p_ = nullptr;
};

// Treat denormal floats as zero while processing, and put the caller's floating-point control state back
// afterwards. Denormal operands cost many cycles on some CPUs (notably Intel), a hostile input (a decaying
// tail from an earlier effect) can be all denormals, and 1e-38 is far below anything audible. On the AMD CPU
// used for testing denormals are not slow, so the benefit is not measurable here; the behaviour is
// still pinned by tests.
// MXCSR FTZ (bit 15) and DAZ (bit 6).
class ScopedNoDenormals
{
public:
#if defined(NAMTURBO_FTZ_X86)
  ScopedNoDenormals() : saved_(_mm_getcsr()), changed_((saved_ & 0x8040u) != 0x8040u)
  {
    if (changed_)
      _mm_setcsr(static_cast<unsigned>(saved_) | 0x8040u);
  }
  ~ScopedNoDenormals()
  {
    if (changed_)
      _mm_setcsr(static_cast<unsigned>(saved_));
  }
#elif defined(NAMTURBO_ARCH_ARM64) && !defined(_MSC_VER)
  ScopedNoDenormals()
  {
    std::uint64_t fpcr = 0;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    saved_ = fpcr;
    constexpr std::uint64_t kFz = 1ULL << 24; // FPCR.FZ (Flush-to-Zero)
    changed_ = (fpcr & kFz) == 0;
    if (changed_)
    {
      const std::uint64_t next = fpcr | kFz;
      __asm__ volatile("msr fpcr, %0" : : "r"(next));
    }
  }
  ~ScopedNoDenormals()
  {
    if (changed_)
      __asm__ volatile("msr fpcr, %0" : : "r"(saved_));
  }
#elif defined(NAMTURBO_ARCH_ARM64) && defined(_MSC_VER)
  ScopedNoDenormals()
  {
    unsigned cur = 0;
    _controlfp_s(&cur, 0, 0);
    saved_ = cur;
    changed_ = (cur & _MCW_DN) != _DN_FLUSH;
    if (changed_)
    {
      unsigned ignored = 0;
      _controlfp_s(&ignored, _DN_FLUSH, _MCW_DN);
    }
  }
  ~ScopedNoDenormals()
  {
    if (changed_)
    {
      unsigned ignored = 0;
      _controlfp_s(&ignored, static_cast<unsigned>(saved_) & _MCW_DN, _MCW_DN);
    }
  }
#else
  ScopedNoDenormals() = default;
#endif
  ScopedNoDenormals(const ScopedNoDenormals&) = delete;
  ScopedNoDenormals& operator=(const ScopedNoDenormals&) = delete;

private:
  std::uint64_t saved_ = 0;
  bool changed_ = false;
};
} // namespace engine_util
} // namespace namturbo
