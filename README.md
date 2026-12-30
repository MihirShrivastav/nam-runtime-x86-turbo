# nam-turbo-runtime (`namturbo`)

Ultra-efficient, zero-dependency C++20 real-time inference runtime for **Neural Amp Modeler (NAM)** on **x86-64 (AVX2 + FMA)** and **ARM64 / AArch64 (NEON + FMA)**.

Runs **A2-Full**, **A2-Lite**, **`Linear` (FIR / IR)**, and **`Sequential`** composite models — mono or multichannel (up to 8 channels, including `1->2` and `2->2`) — across Windows, macOS (Apple Silicon), and Linux (x64 & ARM64).

## Why `namturbo`

- **2x to 8.4x faster** than the NAM Core `v0.7.0` A2 fast path on mono A2 models (up to **10.9x faster** on partitioned-FFT cabinet IRs and **21x faster** on multichannel A2-Lite).
- **Cross-architecture SIMD:** Dedicated hand-tuned **AVX2 + FMA** kernels for x86-64 and **NEON + FMA** kernels for Apple Silicon, Linux ARM64 (Neoverse, Cortex-A, Raspberry Pi 4/5), and Windows ARM64 (Snapdragon / Oryon).
- **Strict real-time safety:** Zero allocations, zero frees, zero locks, and zero exceptions on the audio thread — verified by allocator-interception tests and ThreadSanitizer.
- **Built-in DSP infrastructure:** Linear-phase sample-rate conversion (`44.1` / `48` / `88.2` / `96` / `192` kHz), optional **2x and 4x phase-interleaved oversampling**, click-free background model & variant swaps, automatic load-driven `Full <-> Lite` adaptive switching, exact `+0.0f` idle silence gating, and lock-free latency/CPU telemetry.
- **Drop-in CMake library:** Pure C++20 with no runtime dependencies (`namturbo::namturbo`), two public classes (`Model` and `Processor`), float32 and float64 APIs, and bit-exact block-split invariance across all buffer sizes.

### Reference Plugin: NAM Evo

[NAM Evo](https://github.com/MihirShrivastav/nam-evo-plugin) is a guitar and bass amp/cabinet modeling plugin (VST3, CLAP, LV2, and Standalone) built on `namturbo`, demonstrating live A2-Full / A2-Lite / Auto adaptive switching, 2x/4x oversampling, gapless background model swaps, and real-time CPU telemetry.

## Performance

All benchmarks compare `namturbo` against the **NAM Core `v0.7.0`** A2 fast path (`NAM_ENABLE_A2_FAST`, same compiler and SIMD flags) at **48 kHz**. A speed-up of `3.0x` means one third of the CPU time (`-67%` CPU). Full per-buffer, multi-rate, oversampling, and soak-test tables: [docs/RESULTS.md](docs/RESULTS.md).

### x86-64 (AVX2 + FMA)

<!-- results:start -->

Speed-up over the NAM Core A2 fast path, 48 kHz, model `test-amp-and-cab.nam`, median of 5 runs. A speed-up of 3x means one third of the processing time. Further rates and details: [docs/RESULTS.md](docs/RESULTS.md).

**A2-Full** (buffer size in samples)

| Machine and compiler | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| AMD Ryzen 5 7535HS, clang-cl 19.1.5 |  |  | 2.8x | 2.5x | 2.4x | 2.4x |
| AMD Ryzen 5 7535HS, MSVC 19.44 | 4.0x | 4.1x | 3.7x | 3.5x | 3.4x | 3.4x |
| Intel Core Ultra 5 245K, MSVC 19.44 | 4.2x | 3.6x | 3.4x | 3.3x | 3.2x | 3.1x |

**A2-Lite** (buffer size in samples)

| Machine and compiler | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| AMD Ryzen 5 7535HS, clang-cl 19.1.5 |  |  | 4.6x | 5.1x | 5.4x | 5.2x |
| AMD Ryzen 5 7535HS, MSVC 19.44 | 4.6x | 5.5x | 6.7x | 7.8x | 7.6x | 8.1x |
| Intel Core Ultra 5 245K, MSVC 19.44 | 4.1x | 5.3x | 6.9x | 7.3x | 7.6x | 7.5x |

<!-- results:end -->

### ARM64 / AArch64 (NEON + FMA)

Speed-up over the NAM Core `v0.7.0` A2 fast path at 48 kHz (`test-amp-and-cab.nam`, 2.0 s audio, median of 5 runs):

| Platform & Compiler | A2-Full buf 32 / 64 / 128 / 256 | A2-Full p50 @ buf 64 | A2-Lite buf 32 / 64 / 128 / 256 | A2-Lite p50 @ buf 64 |
|---|---:|---:|---:|---:|
| **macOS ARM64 (Apple Silicon, AppleClang)** | **3.0x / 2.7x / 2.7x / 2.6x** | **19.7 us** (68x RT) | **2.4x / 2.2x / 2.2x / 2.2x** | **3.4-3.5 us** (381-395x RT) |
| **Linux ARM64 (Neoverse N2, Clang)** | **2.7x / 2.5x / 2.3x / 2.2x** | **34.5 us** (39x RT) | **2.1x / 2.1x / 2.1x / 2.1x** | **6.4 us** (208x RT) |
| **Linux ARM64 (Neoverse N2, GCC)** | **2.4x / 2.2x / 2.1x / 2.0x** | **35.4 us** (38x RT) | **3.0x / 3.0x / 3.1x / 3.1x** | **6.7 us** (198x RT) |

### Linear, Sequential & Multichannel (x86-64, buf 64)

Head-to-head against NAM Core `v0.7.0` (48 kHz, MSVC 19.44, Windows 11):

| Case (buf 64) | Intel Core Ultra 5 245K | AMD Ryzen 5 7535HS | Max Diff vs Core |
|---|---:|---:|---:|
| Linear 2048-tap FFT (`1->1` / `1->2`) | **7.3x-8.7x faster** (`0.73` / `1.37` us, `-88.5%` CPU) | **7.1x-8.2x faster** (`1.34` / `2.32` us, `-87.8%` CPU) | `8.21e-08` |
| Linear 4096-tap FFT (`1->2`) | **10.5x faster** (`1.41` us, `-90.4%` CPU) | **10.1x faster** (`2.46` us, `-90.1%` CPU) | `8.21e-08` |
| Linear 48000-tap 1s Reverb (`1->2`) | **8.2x faster** (`4.03` us, `-87.7%` CPU) | **6.8x faster** (`6.90` us, `-85.3%` CPU) | `1.03e-07` |
| Multichannel A2-Full (`1->2` / `2->2`) | **3.5x faster** (`12.3` / `12.4` us, `-71.5%` CPU) | **4.1x-4.6x faster** (`23.4` / `24.0` us, `-78.2%` CPU) | `5.59e-09` |
| Multichannel A2-Lite (`1->2` / `2->2`) | **15.0x-15.7x faster** (`2.45` / `2.44` us, `-93.6%` CPU) | **20.3x-20.9x faster** (`4.11` / `4.10` us, `-95.2%` CPU) | `6.52e-09` |
| Sequential: A2-Full + 2048 IR (`1->2`) | **3.9x faster** (`13.8` us, `-74.1%` CPU) | **4.0x faster** (`26.2` us, `-75.2%` CPU) | `6.11e-09` |
| Sequential: A2-Lite + 2048 IR (`1->2`) | **7.0x faster** (`3.78` us, `-85.6%` CPU) | **7.2x faster** (`6.51` us, `-86.1%` CPU) | `4.13e-09` |

### Oversampling & Real-Time Headroom

Phase-interleaved **2x** and **4x** oversampling (`Standard` half-band filters, 48 kHz, buf 64) suppresses high-gain nonlinear aliasing while preserving generous real-time headroom:

- **x86-64:** A2-Full at **2x OS** (`23.9 us` Intel / `47.3 us` AMD) and A2-Lite at **4x OS** (`9.9 us` Intel / `18.2 us` AMD) both run **faster than NAM Core at 1x**.
- **Apple Silicon:** A2-Full at **4x OS** runs in **`78.9 us`** (`16.9x` RT, `5.9%` load); A2-Lite at **4x OS** runs in **`15.3 us`** (`87.4x` RT, `1.1%` load).
- **Two-instance real-time soak test (60 s per buffer size, 157,500 blocks):** **0 missed deadlines** across `A2-Full + A2-Full` (`24.4 us` p50 / `1.8%` load on Intel) and `A2-Full + A2-Lite` (`14.9 us` p50 / `1.1%` load).

## Features

- **Model architectures:** A2-Full (8 channels), A2-Lite (3 channels), plain or slimmable `.nam` containers, `Linear` (direct FIR for `<= 512` taps, zero-latency uniformly partitioned FFT overlap-save for `> 512` taps), and nested `Sequential` chains (e.g. `A2 Amp -> Linear Stereo Cab IR`).
- **Multichannel:** Native `1->1`, `1->2`, `2->2`, `2->1`, and up to 8-channel processing via `Processor::process_multi`, with per-channel resampling, oversampling, and click-free swaps.
- **Any block size, float or double:** Works from 1-sample blocks upward with bit-identical output regardless of block partitioning.
- **Sample-rate conversion & oversampling:** Rational polyphase FIR and hybrid half-band cascades (`Standard` 96 dB / `LowLatency` 72 dB) with exact integer latency reporting (`latency_samples()`).
- **Click-free live swaps:** `prepare_swap()` warms and replays history on a control thread; `commit_swap()` hands off atomically and cross-fades cleanly on the audio thread; `service()` frees retired engines off-thread.
- **Adaptive quality mode:** Optional load-driven automatic switching between A2-Full and A2-Lite (`AdaptiveConfig`), disabled by default.
- **Monitoring & typed errors:** Lock-free per-block telemetry (mean, p99, max, missed deadlines) and structured `namturbo::Error` reporting for invalid files, unsupported architectures, or missing CPU SIMD support.

## Engine Architecture Highlights

- **A2-Full:** Frame-major 256-bit AVX2/FMA (`T = 6` frames/tile, two-level accumulation, direct ring-to-ring residual) on x86-64; channel-major 128-bit NEON/FMA (`FV = 2` = 8 frames/tile, 16 independent FMA chains in 20/32 vector registers, `DirectZeroFirst` hardware FMA, fused 4-channel `1x1` residual, zero-reduction 32-frame head) on ARM64 — zero inner-loop spills across AppleClang, Clang, GCC, and MSVC.
- **A2-Lite:** Channel-major layout (`8` frames/reg on AVX2, `4` frames/reg and `32` frames/tile on NEON) keeping all SIMD lanes full for 3 channels with fused convolution, activation, head sum, and ring-to-ring residual updates.
- **Mirrored rings & cache hygiene:** Power-of-two per-layer history rings with mirrored tails (zero wrap branches) and L1D conflict-free channel stride guards, plus shared immutable prepacked weights across stereo instances and oversampling phases.
- **Linear & Resampler SIMD:** Register-carried `vextq_f32` sliding windows on ARM64 and broadcast-tap AVX2 kernels on x86-64 for Direct FIR, symmetric half-band oversamplers, and 48<->96 kHz polyphase stages, plus a vectorized 256-point Radix-4 Real-to-Complex RFFT.
- **Denormals & idle fast-path:** Single `MXCSR` FTZ/DAZ (x86-64) or `FPCR.FZ` (ARM64) guard per `Processor::process` callback, restored on return; after 6347 consecutive `+0.0f` samples, silent blocks bypass inference with bit-identical wake-up.

See [docs/technique-notes.md](docs/technique-notes.md) for implementation details.

## Quick Start

Build and test:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

Integrate via CMake (`add_subdirectory` or `FetchContent`):

```cmake
add_subdirectory(nam-turbo-runtime)
target_link_libraries(my_plugin PRIVATE namturbo::namturbo)
```

Or from an installed package:

```bash
cmake --install build --config Release --prefix <prefix>
```

```cmake
find_package(namturbo CONFIG REQUIRED)
target_link_libraries(my_plugin PRIVATE namturbo::namturbo)
```

Minimal usage (from [examples/consumer/main.cpp](examples/consumer/main.cpp)):

```cpp
#include "namturbo/namturbo.h"

auto model = namturbo::Model::load("amp.nam");        // control thread

namturbo::Processor processor(model);                 // mono or multichannel stream
namturbo::ProcessorConfig config;
config.sample_rate = 48000.0;                         // host sample rate
config.max_block = 256;                               // largest block passed to process()
processor.prepare(config);                            // control thread, before playback

processor.process(in, out, n);                        // audio thread, every block (noexcept)
```

`Model::load` and `Processor::prepare` throw `namturbo::Error`; `Processor::process` and `Processor::process_multi` never throw. See [docs/integration-guide.md](docs/integration-guide.md) for threading, swaps, oversampling, monitoring, and stereo setup.

## Requirements & Verified Platforms

| Requirement | Details |
|---|---|
| **CPU** | **x86-64** with AVX2 + FMA (Intel Haswell+, AMD Excavator/Zen+), or **ARM64 / AArch64** with NEON + FMA (Apple Silicon M1-M4, Linux ARMv8.0-A+, Windows ARM64) |
| **Compiler** | C++20: MSVC (Visual Studio 2022), clang-cl, AppleClang, GCC 13+, or Clang 18+ |
| **Build system** | CMake 3.16 or newer |
| **Models** | NAM A2 (A2-Full, A2-Lite; plain or slimmable), `Linear` (FIR / IR), and `Sequential` chains (1-8 channels) |

| Platform (CI & Hardware) | Verification |
|---|---|
| **Windows 11 x64** (Intel Ultra 5 245K & AMD Ryzen 5 7535HS — MSVC, clang-cl) | Full test suite, precision tests, soak tests, and benchmarks passed |
| **macOS ARM64** (Apple Silicon — AppleClang, GitHub Actions) | `-Werror` build, full test suite, precision checks, and A/B benchmarks passed |
| **Linux ARM64** (Ubuntu 24.04 Neoverse — GCC & Clang, GitHub Actions) | `-Werror` build, full test suite, precision checks, and A/B benchmarks passed |
| **Windows ARM64** (MSVC `/W4 /WX`, GitHub Actions) | Build and full test suite passed |
| **Linux x64** (Ubuntu 24.04 — GCC, Clang, ASan+UBSan, TSan, GitHub Actions) | `-Werror` builds and sanitizer test suites passed |
| **macOS Intel (x86-64)** | Expected to build cleanly via AVX2 path; not tested in CI |

## Accuracy

Measured against both the NAM Core A2 fast path and a float64 reference implementation (ESR in dB):

- **x86-64 & ARM64 parity:** Typical error against the NAM Core A2 fast path is **-125 dB to -132 dB** ESR (below `-103.5 dB` even on extreme high-gain captures).
- **Float64 reference:** Matches or exceeds NAM Core across broadband and 20-level DC sweeps (`precision_probe`), with bit-exact block-split invariance across all buffer sizes.

See [docs/accuracy.md](docs/accuracy.md).

## Limitations

- Supports NAM **A2**, **`Linear`**, and **`Sequential`** models (legacy A1 / LSTM / ConvNet architectures are rejected with `ErrorCode::NotA2`).
- Requires **x86-64 (AVX2 + FMA)** or **ARM64 / AArch64 (NEON + FMA)**; 32-bit ARMv7 and pre-AVX2 x86 CPUs are not supported.
- The sample-rate converter and oversampler are linear-phase (`Standard` adds ~2.6-2.8 ms for SRC or 63/71 samples for 2x/4x OS at 48 kHz; `LowLatency` adds ~1 ms for SRC or 23/29 samples for 2x/4x OS).
- Model loudness and calibration metadata are reported in `ModelInfo` (with pure `noexcept` helper functions) and are not automatically applied to the audio signal.

## Documentation

| Document | Contents |
|---|---|
| [docs/integration-guide.md](docs/integration-guide.md) | Integrating `namturbo` in a plugin or real-time host |
| [docs/api-reference.md](docs/api-reference.md) | Public classes, functions, real-time and thread-safety guarantees |
| [docs/model-compatibility.md](docs/model-compatibility.md) | Supported and rejected `.nam` model schemas |
| [docs/accuracy.md](docs/accuracy.md) | Precision measurements and verification method |
| [docs/RESULTS.md](docs/RESULTS.md) | Complete x86-64 and ARM64 benchmark tables |
| [docs/technique-notes.md](docs/technique-notes.md) | Internal AVX2 and NEON engine architecture |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Build options, code layout, and contribution guidelines |
| [CHANGELOG.md](CHANGELOG.md) | Release history |

## Acknowledgements

`nam-turbo-runtime` implements the A2, `Linear`, and `Sequential` architectures and reads the `.nam` format of [Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler), created by Steven Atkinson. [NAM Core](https://github.com/sdatkinson/NeuralAmpModelerCore) is the reference implementation and baseline for accuracy tests and benchmarks. Thanks to Steven Atkinson, all NAM Core contributors, and the capture-making community.

## Licence

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE). `tests/data/test-amp-and-cab.nam` is authored by the repository maintainer under the same MIT licence.
