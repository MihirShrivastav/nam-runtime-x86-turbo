// Compile-time target architecture detection (header-only, zero intrinsics).
#pragma once

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #define NAMTURBO_ARCH_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define NAMTURBO_ARCH_ARM64 1
#endif
