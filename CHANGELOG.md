# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The version is defined in `include/namturbo/version.h`.

## [Unreleased]

## [1.5.0] - 2026-12-30

### Added

- **Native ARM64 / AArch64 NEON + FMA support** across **macOS Apple Silicon (M1–M4)**, **Linux ARM64 (ARMv8.0-A+ / Neoverse / Cortex-A / Raspberry Pi 4–5)**, and **Windows ARM64 (Snapdragon / Oryon)** with zero public API changes:
  - Cross-architecture abstraction (`src/arch.h`), ARM64 CPU detection (`src/cpu_features.cpp`), `FPCR.FZ` flush-to-zero denormal control (`src/engine_util.h`), and CMake target-architecture selection (`CMakeLists.txt`).
  - Full 12-job CI matrix covering macOS Apple Silicon, Linux ARM64 (GCC & Clang), Windows ARM64 (MSVC), x64 (Windows/Linux MSVC, clang-cl, GCC, Clang), ASan/UBSan, and TSan, plus a same-runner interleaved A/B benchmark workflow (`.github/workflows/bench-arm64.yml`, `benchmarks/ab_compare.py`).

### Performance

- **A2-Full NEON Channel-Major engine** (`src/a2_neon.cpp`):
  - Channel-major layout (`[channel 0..7][time]`, `FV = 2` = 8 frames/tile, 16 independent FMA chains in 20/32 vector registers) saturating both 4-pipe Apple Silicon and 2-pipe Neoverse/Cortex-A cores with zero inner-loop spills across AppleClang, Clang, GCC, and MSVC.
  - `DirectZeroFirst` hardware FMA accumulation (eliminating 19,968 two-level `fadd` ops/block while achieving `-130.0 dB` to `-132.1 dB` ESR vs NAM Core and matching/beating NAM Core on 20-level DC precision), fused 4-channel-at-a-time `1x1` residual epilogue (eliminating `A_` buffer), zero-reduction 32-frame vectorized head (`head_tile<8>` / stereo `head_tile_2oc<4>`, eliminating `Y_` buffer and horizontal reductions), L1D 4 KB/16 KB conflict-free ring stride guard, and GCC `no-schedule-insns` (`NAMTURBO_NO_SCHED1`).
- **A2-Lite NEON engine** (`src/a2_lite_neon.cpp`, `src/a2_packed.h`):
  - 32-frame channel-major tiles (`FV = 8`, 27/32 vector registers, zero spills), 16-byte aligned weight tables (`W_pad4`, `l1x1_t`, `head_w_pad4`) with lane-indexed `vfmaq_laneq_f32`, channel-outer epilogue with paired `ldp/stp q` streaming, and fused stereo head.
- **Linear FIR, RFFT & Resampler NEON + AVX2 optimizations** (`src/linear_engine.cpp`, `src/resampler.cpp`):
  - ARM64 register-carried 4-tap/8-tap `vextq_f32` + `vfmaq_laneq_f32` sliding windows for mono/stereo Direct FIR (`fir_direct_avx2`, `fir_direct_1to2_avx2`), symmetric half-band 2x/4x oversamplers (`HalfBandUp2x`, `HalfBandDown2x`), and 48<->96 kHz polyphase stages, plus NEON `vld2q_f32` de-interleaving and `f64 <-> f32` conversions.
  - Vectorized `RealFft512` Stage 0 butterflies (NEON `vld4q_f32`/`vst4q_f32` on ARM64, SSE `_MM_TRANSPOSE4_PS` on x86-64) and vectorized RFFT unpack/pack loops (`k = 1..127`) on both ARM64 and x86-64.
- **Processor audio-thread polish** (`src/processor.cpp`, `src/a2_engine.h`, `src/sequential_engine.cpp`):
  - Single `ScopedNoDenormals` guard per audio callback (`process_multi_inner`), eliminating redundant `FPCR`/`MXCSR` reads across 2x/4x oversampling phases and `Sequential` stages.
  - TSan-guarded `std::memcpy` ring history fast path in `Processor` (vectorized block copies in Release builds; relaxed `std::atomic<float>` preserved under ThreadSanitizer).

### Benchmark Highlights (ARM64 vs `NeuralAmpModelerCore v0.7.0`, 48 kHz)

- **macOS ARM64 (Apple Silicon, AppleClang):**
  - **A2-Full:** **2.6x–3.0x faster** (`19.7 us` / 68x RT at buf 64, `-63%` to `-67%` CPU).
  - **A2-Lite:** **2.1x–2.4x faster** (`3.5–3.6 us` / 370x–376x RT at buf 64, `-53%` to `-59%` CPU).
  - **4x Oversampling (buf 64):** A2-Full `87.1 us` (15.3x RT), A2-Lite `16.2 us` (82.5x RT).
- **Linux ARM64 (Neoverse N2, Clang / GCC):**
  - **A2-Full:** **2.2x–2.7x faster** on Clang (`34.5 us` / 39x RT at buf 64) and **2.0x–2.4x faster** on GCC (`35.4 us` / 38x RT at buf 64).
  - **A2-Lite:** **2.1x faster** on Clang (`6.4 us` / 208x RT at buf 64) and **3.0x–3.1x faster** on GCC (`6.7 us` / 198x RT at buf 64).

## [1.4.0] - 2026-12-21

### Performance

- **A2-Full AVX2 microarchitecture overhaul** (`src/a2_avx2.cpp`, `src/a2_packed.h`):
  - Replaced array-indexed accumulators with all-in-register named `__m256` accumulators (`T = 6`) eliminating MSVC stack spills.
  - Fused `LeakyReLU` / `HardSwish` activation epilogue and stereo mixin fold directly into the convolution pass.
  - Direct ring-to-ring residual update with `ring_mirror_fixup`, eliminating intermediate `X_` and `Z_` scratch buffers, plus vectorized head post-scale and 64-byte cache-line alignment.
- **A2-Lite AVX2 pipeline overhaul** (`src/a2_lite_avx2.cpp`):
  - Direct ring-to-ring residual update with `ring_mirror_fixup_3ch` (eliminating `X_` and 72 `ring_write` copies per block).
  - Hoisted `l1x1` broadcasts, templated `<First, Last>` layer specialization, fused 2-output-channel stereo `head_tile_2oc<4>`, and direct store to `out[oc]` (eliminating `Y_`).
- **Linear Radix-4 RFFT & tiled Direct FIR** (`src/linear_engine.cpp`, `src/sequential_engine.cpp`):
  - Replaced 512-point complex FFT with a 256-point AVX2 Radix-4 Real-to-Complex RFFT (`RealFft512`) with `1/256` pre-scaled into kernel partitions.
  - Output-vectorized 32/16/8-sample broadcast-tap Direct FIR (`fir_direct_avx2`, `fir_direct_1to2_avx2`), shared multichannel input FFT across output channels, branchless 4x-unrolled FDL, and 64-byte aligned ping-pong slabs in `SequentialEngine`.
- **Resampler & oversampling AVX2 kernels** (`src/resampler.cpp`, `src/processor.cpp`, `CMakeLists.txt`):
  - Added `/arch:AVX2` per-TU compilation for AVX2 sources under MSVC, 4-way `t`-tiled half-band oversampling, specialized AVX2 `1:2` & `2:1` polyphase kernels for 96/192 kHz with `std::fmaf` scalar tails for bit-exact block-split invariance, and AVX2 4x oversampling shuffles.
  - Hoisted conditional `ScopedNoDenormals` to `Processor` / `LinearEngine`, added AVX2 `f64 <-> f32` conversion, cached EMA `alpha` and `1/ln(1.05)` in `Monitor`, and added `is_all_pos_zero` fast-exit.

### Benchmark Highlights (vs `NeuralAmpModelerCore v0.7.0`, 48 kHz, MSVC 19.44)

- **A2-Full (mono):** **3.2x–4.2x faster** on Intel Core Ultra 5 245K (`11.8 us` / 113x RT at buf 64, `-70.9%` CPU) and **3.4x–4.7x faster** on AMD Ryzen 5 7535HS (`22.6 us` / 59x RT at buf 64, `-73.5%` CPU) — up to **15.5% faster** than `v1.2.0`/`v1.3.0`.
- **A2-Lite (mono):** **7.0x–7.8x faster** on Intel (`2.30 us` / 580x–675x RT, `-85.7%` to `-87.2%` CPU) and **7.2x–8.4x faster** on AMD (`4.00 us` / 333x–410x RT, `-86.0%` to `-88.1%` CPU) — **18%–26% faster** than `v1.2.0`/`v1.3.0`.
- **Linear Partitioned FFT (`2048`–`4096` taps) & 1s Reverb (`48k` taps):** **6.7x–10.9x faster** (`-85%` to `-91%` CPU; `1.37 us` stereo 2048-tap FFT and `4.03 us` 1s stereo reverb on Intel at buf 64).
- **Multichannel A2-Lite (`1->2`, `2->2`):** **14.3x–15.7x faster** on Intel and **20.1x–21.0x faster** on AMD (`-93%` to `-95%` CPU).
- **Sequential (`A2-Full`/`A2-Lite` + `2048`-tap stereo IR):** **3.7x–7.9x faster** (`-73%` to `-87%` CPU).
- **2x / 4x Oversampling:** A2-Full @ 2x OS (`23.9 us` Intel / `47.3 us` AMD at buf 64) and A2-Lite @ 4x OS (`9.9 us` Intel / `18.2 us` AMD) both run **faster than NAM Core at 1x**.

### Documentation

- Updated `external/NeuralAmpModelerCore` baseline submodule to `v0.7.0` (`98e6836`).
- Refreshed `docs/RESULTS.md` and `README.md` with clean `v1.4.0` Intel Core Ultra 5 245K (P-core 0) and AMD Ryzen 5 7535HS measurements; archived prior results to `docs/RESULTS-old.md`.

## [1.3.0] - 2026-12-18

### Added

- **`Linear` (FIR / IR) `.nam` model support** (`src/linear_engine.h`, `src/linear_engine.cpp`):
  - Direct AVX2/FMA FIR convolution for short impulse responses (`<= 512` taps) and zero-latency Uniformly Partitioned FFT Overlap-Save (`256`-sample AVX2 direct head + `512`-point radix-2 FFT tail) for long IRs (`> 512` taps), with zero external dependencies and zero audio-thread allocations.
  - Supports all upstream `nam::Linear` channel shapes: equal-channel `C->C` (shared kernel + bias), `1->N` (mono-to-stereo/multichannel), and `N->1` (multichannel-to-mono).
- **`Sequential` composite `.nam` model support** (`src/sequential_engine.h`, `src/sequential_engine.cpp`):
  - Recursively loads and chains arbitrary sequences of `A2`, `SlimmableContainer`, `Linear`, and nested `Sequential` submodels (up to depth 8) with cross-stage sample-rate and channel-count validation, pre-allocated intermediate buffers, and chained prewarming matching `NeuralAmpModelerCore` to float32 machine epsilon (`~1e-9`).
- **Native multichannel support (1..8 channels)** across `A2-Full`, `A2-Lite`, `Linear`, `Sequential`, and `Processor`:
  - Added `ModelInfo::in_channels` and `ModelInfo::out_channels` (`include/namturbo/model.h`).
  - Added `Processor::process_multi(const float* const* in, float* const* out, int n)` and a `double` overload (`include/namturbo/processor.h`) with per-channel sample-rate conversion, `2x`/`4x` oversampling, and click-free multichannel `prepare_swap` / `commit_swap`.
  - Existing mono `Processor::process()` remains 100% backwards-compatible with zero overhead.
- Added `tests/test_sequential_linear.cpp` and `tests/test_multichannel.cpp`.

### Performance (vs `NeuralAmpModelerCore` AVX2 + `NAM_ENABLE_A2_FAST`, 48 kHz)

- `Linear` Direct FIR (`256` taps): **1.7x–1.8x faster** (`Max Diff <= 1.7e-08`).
- `Linear` Partitioned FFT (`2048`–`48000` taps): **2.1x–3.1x faster** (`Max Diff <= 6.7e-08`).
- Multichannel `A2-Full` (`1->2`, `2->2`): **4.4x–5.1x faster** (`Max Diff <= 7.5e-09`).
- Multichannel `A2-Lite` (`1->2`, `2->2`): **15.2x–16.9x faster** (`Max Diff <= 7.5e-09`).
- `Sequential` (`A2-Full`/`A2-Lite` + `2048`-tap stereo IR): **3.8x–4.2x faster** (`Max Diff <= 6.0e-09`).

## [1.2.1] - 2026-12-03

### Fixed

- `Processor::prepare` now preserves the most recently committed model from `commit_swap` instead of reverting to the initial model passed to the constructor when re-preparing (e.g., changing oversampling `1x <-> 2x <-> 4x`, switching `Full`/`Lite`/`Auto`, or changing host sample rate / block size).
- `Processor::model_info` now returns the active model's metadata via an audio-thread-safe atomic pointer updated on `prepare` and swap adoption, so input calibration and loudness metadata stay in sync after live model swaps.
- Added `swap_then_reprepare_preserves_model` regression test in `tests/test_oversampling.cpp`.

## [1.2.0] - 2026-11-25

### Added

- Idle-silence fast path (`src/a2_avx2.cpp`, `src/a2_lite_avx2.cpp`): after 6347 consecutive exact `+0.0f` input samples, all-zero blocks
  bypass the 23-layer forward pass and emit the exact steady-state silence output with bit-identical wake-up.
- Pure, `noexcept` gain-staging helpers in `include/namturbo/model.h`: `db_to_linear`, `linear_to_db`, `input_calibration_db`,
  `output_normalization_db`, and `output_calibration_db`.
- `tests/test_idle_fastpath.cpp` verifying bit-exact silence/wake-up transitions, idle speedup, and early/late swaps.

### Changed

- Prepacked weights (`src/a2_packed.h`) are now built once in `Model::load` and shared read-only across all processors and 2x/4x
  oversampling phases, reducing weight memory by 4x to 8x in stereo/oversampled setups and improving 2x/4x cache hit rates.
- `Processor::prepare_swap` skips the redundant 6347-sample silence prewarm whenever sufficient input history is already recorded,
  roughly halving swap preparation time on the control thread.

## [1.1.0] - 2026-11-23

### Added

- Optional 2x and 4x phase-interleaved oversampling (`Oversampling::Off`, `Oversampling::X2`, `Oversampling::X4`) in `ProcessorConfig`,
  using linear-phase symmetric half-band AVX2 FIR filters with exact latency reporting and click-free swap support.
- `--oversampling 1|2|4` and `--resampler standard|low-latency` options in `nam_bench`.

### Changed

- Sample-rate converter (`src/resampler.cpp`) now uses a hybrid half-band + polyphase cascade for 4x host-to-model ratios (192 kHz),
  mirrored power-of-two input rings instead of per-block `memmove`, 8-wide phase padding in rational polyphase stages, and block `memcpy`
  in the output FIFO.

## [1.0.0] - 2026-11-22

First stable release. It has the content of the release candidate 1.0.0-rc.1; only the version number differs.

### Added

- Runtime for NAM A2 models (A2-Full with 8 channels and A2-Lite with 3 channels) for x86-64 processors with AVX2 and FMA.
- `Model`: loading from a file or from memory, with validation of the architecture, the weights and the file size.
- `Processor`: block processing with float and double buffers, any block size from 0 samples; the output does not depend on the block partitioning.
- Sample-rate conversion between the host rate and the model rate (`Standard` and `LowLatency` quality) with exact latency (`latency_samples()`).
- Model and variant swap during processing with a cross-fade (`prepare_swap`, `commit_swap`, `service`).
- Automatic switching between A2-Full and A2-Lite based on the measured load (`AdaptiveConfig`), disabled by default.
- Per-block timing statistics (`PerfStats`, `stats()`).
- `CpuUnsupported` error for processors without AVX2 or FMA (`check_cpu()`).
- CMake package (`find_package(namturbo CONFIG REQUIRED)`, target `namturbo::namturbo`); CMake options `NAMTURBO_BUILD_TESTS`, `NAMTURBO_INSTALL`,
  `NAMTURBO_WERROR`, `NAMTURBO_BASELINE`, `NAMTURBO_BASELINE_AVX2`, `NAMTURBO_PROFILE`.
- Test suite, benchmark program (`nam_bench`), accuracy tools (`accuracy`, `variant_compare`, `rate_check.py`), two-instance real-time test
  (`two_instance`), and examples (`consumer`, `realtime_host`).
- Documentation: README, integration guide, API reference, model compatibility, accuracy, results, technique notes, contributing guide, security policy.

### Notes

- Tests and benchmarks on Windows 11 with MSVC 19.44 and clang-cl 19.1.5 (AMD Ryzen 5 7535HS) and with MSVC 19.44 (Intel Core Ultra 5 245K).
- Continuous integration: Windows (MSVC, clang-cl) and Linux (Ubuntu 24.04, GCC 13.3, Clang 18.1) build with warnings as errors and pass the tests.
  Sanitizer builds (AddressSanitizer, UndefinedBehaviorSanitizer, ThreadSanitizer) pass the tests. Benchmarks were run on Windows only. macOS (Intel)
  has not been tested.

## [1.0.0-rc.1] - 2026-11-22

First release candidate. See 1.0.0 for the content.
