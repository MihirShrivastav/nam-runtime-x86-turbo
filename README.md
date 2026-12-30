# namturbo

High-efficiency real-time runtime for Neural Amp Modeler (NAM) A2, `Linear`, and `Sequential` models on **x86-64 (AVX2 + FMA)** and **ARM64 / AArch64 (NEON + FMA — Apple Silicon, Linux ARM64, Windows ARM64)**.

## Overview

namturbo executes NAM A2 models (A2-Full and A2-Lite), `Linear` (FIR / IR) models, and composite `Sequential` chains — in mono or multichannel (up to 8 channels, including `1->2` mono-to-stereo and `2->2` stereo-to-stereo) — in real time across x86-64 and ARM64. On **x86-64**, inference is **3.2x to 8.4x faster** than the NAM Core `v0.7.0` A2 fast path on mono A2, **6.7x to 10.9x faster** on `Linear` partitioned FFT IRs & 1s reverbs, **3.7x to 7.9x faster** on `Sequential` amp+cab chains, and up to **21x faster** on multichannel A2-Lite. On **ARM64**, inference is **2.6x to 3.0x faster** than NAM Core on Apple Silicon (`19.7 us` / 68x RT for A2-Full and `3.5 us` / 376x RT for A2-Lite at buf 64) and **2.0x to 3.1x faster** on Linux ARM64 (see [Results](#results)). The library is written in C++20, has no external dependencies at run time, and is built with CMake.

The interface consists of `Model` (immutable weights loaded from a `.nam` file) and `Processor` (state and engine for one mono or multichannel stream).
`Processor::process` and `Processor::process_multi` are real-time safe.

### Reference plugin: NAM Evo

[NAM Evo](https://github.com/MihirShrivastav/nam-evo-plugin) is a guitar and bass amp/cabinet plugin (VST3 and Standalone) built on `namturbo` to exhibit its real-time features in a full DAW and standalone rig — including A2-Full / A2-Lite / Auto adaptive switching, live 2x/4x phase-interleaved oversampling, gapless background model swaps, exact `+0.0f` idle silence gating, and live CPU/deadline telemetry. Prebuilt Windows x64 downloads are available on the [NAM Evo Releases](https://github.com/MihirShrivastav/nam-evo-plugin/releases/latest) page.

## Features

- A2-Full (8 channels) and A2-Lite (3 channels), from plain or slimmable model files.
- `Linear` (FIR / impulse response) `.nam` models: direct AVX2/FMA FIR for short kernels (`<= 512` taps) and zero-latency Uniformly Partitioned FFT Overlap-Save for long IRs (`> 512` taps), with zero external dependencies.
- `Sequential` composite `.nam` chains (e.g. `A2 Amp -> Linear Stereo Cab IR`) with automatic chain prewarming and slimmable `Full`/`Lite` switching.
- Native multichannel models (`1->2`, `2->2`, `2->1`, up to 8 input/output channels) via `Processor::process_multi` and `ModelInfo::in_channels` / `out_channels`, with full per-channel resampling, oversampling, and click-free swaps.
- Float and double buffers. Block sizes from 1 sample. The output does not depend on the block partitioning.
- Built-in sample-rate conversion (polyphase FIR and hybrid half-band cascades, two quality settings) for host rates other than the model
  rate, plus optional 2x and 4x phase-interleaved oversampling around the network. The latency is reported in samples.
- Model and variant swap during processing, with a cross-fade. Preparation takes place on a control thread.
- Optional automatic switch between A2-Full and A2-Lite, driven by the measured load.
- Per-block timing statistics (mean, 99th percentile, maximum, missed deadlines), readable from any thread.
- No allocation, deallocation, locking or exceptions on the audio thread. The test suite checks allocation and deallocation, including during swaps.
- Typed errors for invalid files, non-A2 architectures and CPUs without AVX2 or FMA. The loader is tested with damaged and hostile input.

## Optimizations

- **A2-Full engine.** On x86-64 (`a2_avx2.cpp`), one time frame of 8 channels is one 256-bit AVX2 register (`T = 6` frames/tile, two-level FMA accumulation). On ARM64 (`a2_neon.cpp`), a channel-major NEON layout (`4` consecutive frames per 128-bit register, `FV = 2` = 8 frames/tile, 16 independent FMA chains in 20/32 vector registers with `DirectZeroFirst` hardware FMA, fused 4-channel `1x1` residual, and zero-reduction 32-frame head) saturates both 4-pipe Apple Silicon and 2-pipe Neoverse/Cortex-A cores with zero inner-loop spills.
- **A2-Lite engine.** Channel-major layout (`8` frames/register on AVX2, `4` frames/register and `32` frames/tile on NEON) so all SIMD lanes stay full with 3 channels. Convolution, activation, head accumulation and residual update run fused per tile directly ring-to-ring.
- **History rings.** Per-layer power-of-two rings with a mirrored tail and L1D conflict-free channel stride guards. Every tap reads a contiguous window; the inner loops contain no wrap branches.
- **Denormals and idle silence.** FTZ/DAZ (x86 MXCSR) or `FPCR.FZ` (ARM64) is set once per `Processor::process` block and restored on return. After 6347 consecutive exact-zero samples, silent blocks skip inference and output the exact steady-state silence value (bit-identical on wake-up).
- **Shared prepacked weights.** Loaded models prepack weights once (16B/64B aligned) and share them read-only across stereo processors and 2x/4x oversampling phases.
- **Resampler.** Rational polyphase filters and symmetric half-band oversamplers use AVX2 (x86-64) or register-carried `vextq_f32` sliding-window NEON (ARM64) kernels. Both stages share one design grid, so the total delay is an exact integer number of host samples.
- **Linear & Sequential engines.** Short `Linear` kernels (`<= 512` taps) use output-vectorized AVX2 or `vextq_f32` NEON direct FIR over a contiguous sliding buffer; longer IRs switch automatically to a zero-latency Uniformly Partitioned FFT (`256`-sample direct head + `256`-point vectorized Radix-4 Real-to-Complex RFFT tail with shared multichannel input FFT and branchless 4x-unrolled FDL). `Sequential` chains use 64-byte aligned ping-pong slabs pre-allocated in `reset()` and chain-prewarm across stages for exact parity with NAM Core.
- **Audio thread.** Swaps are prepared on a control thread and published with a single atomic exchange. Retired engines are freed by
  `Processor::service`.

See [docs/technique-notes.md](docs/technique-notes.md).

## Results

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

*Baseline note: Both MSVC 19.44 machines (Intel Core Ultra 5 245K on P-core 0 and AMD Ryzen 5 7535HS on logical core 2) were measured against `NeuralAmpModelerCore v0.7.0` (`98e6836`); the legacy AMD `clang-cl` row reflects `v0.6.0` (`d3189ed`). Prior `v1.2.0`/`v1.3.0` results are archived in [docs/RESULTS-old.md](docs/RESULTS-old.md).*

**ARM64 / AArch64 NEON + FMA (v1.5.0).** Speed-up over the NAM Core `v0.7.0` A2 fast path at 48 kHz (`test-amp-and-cab.nam`, 2.0 s audio, median of 5 runs on GitHub Actions ARM64 runners; full tables including 4x oversampling in [docs/RESULTS.md](docs/RESULTS.md)):

| Platform & Compiler | A2-Full buf 32 / 64 / 128 / 256 | A2-Full p50 @ buf 64 | A2-Lite buf 32 / 64 / 128 / 256 | A2-Lite p50 @ buf 64 |
|---|---:|---:|---:|---:|
| **macOS ARM64 (Apple Silicon, AppleClang)** | **3.0x / 2.7x / 2.7x / 2.6x** | **19.7 us** (68x RT) | **2.4x / 2.2x / 2.1x / 2.2x** | **3.6 us** (370x RT) |
| **Linux ARM64 (Neoverse N2, Clang)** | **2.7x / 2.5x / 2.3x / 2.2x** | **34.5 us** (39x RT) | **2.1x / 2.1x / 2.1x / 2.1x** | **6.4 us** (208x RT) |
| **Linux ARM64 (Neoverse N2, GCC)** | **2.4x / 2.2x / 2.1x / 2.0x** | **35.4 us** (38x RT) | **3.0x / 3.0x / 3.1x / 3.1x** | **6.7 us** (198x RT) |

**Linear, Sequential & Multichannel (v1.4.0).** Head-to-head against `NeuralAmpModelerCore v0.7.0` (`/O2 /arch:AVX2` + `NAM_ENABLE_A2_FAST`, 48 kHz, MSVC 19.44, Windows 11; full Intel & AMD tables in [docs/RESULTS.md](docs/RESULTS.md)):

| Case (buf 64) | Intel Ultra 5 245K (`namturbo` vs Core) | AMD Ryzen 5 7535HS (`namturbo` vs Core) | Max Diff vs Core |
|---|---:|---:|---:|
| Linear 2048-tap FFT (`1->1` / `1->2`) | **7.3x–8.7x faster** (`0.73` / `1.37` us, `-88.5%` CPU) | **7.1x–8.2x faster** (`1.34` / `2.32` us, `-87.8%` CPU) | `8.21e-08` |
| Linear 4096-tap FFT (`1->2`) | **10.5x faster** (`1.41` us, `-90.4%` CPU) | **10.1x faster** (`2.46` us, `-90.1%` CPU) | `8.21e-08` |
| Linear 48000-tap 1s Reverb (`1->2`) | **8.2x faster** (`4.03` us, `-87.7%` CPU) | **6.8x faster** (`6.90` us, `-85.3%` CPU) | `1.03e-07` |
| Multichannel A2-Full (`1->2` / `2->2`) | **3.5x faster** (`12.3` / `12.4` us, `-71.5%` CPU) | **4.1x–4.6x faster** (`23.4` / `24.0` us, `-78.2%` CPU) | `5.59e-09` |
| Multichannel A2-Lite (`1->2` / `2->2`) | **15.0x–15.7x faster** (`2.45` / `2.44` us, `-93.6%` CPU) | **20.3x–20.9x faster** (`4.11` / `4.10` us, `-95.2%` CPU) | `6.52e-09` |
| Sequential: A2-Full + 2048 IR (`1->2`) | **3.9x faster** (`13.8` us, `-74.1%` CPU) | **4.0x faster** (`26.2` us, `-75.2%` CPU) | `6.11e-09` |
| Sequential: A2-Lite + 2048 IR (`1->2`) | **7.0x faster** (`3.78` us, `-85.6%` CPU) | **7.2x faster** (`6.51` us, `-86.1%` CPU) | `4.13e-09` |

**Oversampling.** Because the 1x engine uses a fraction of the time of NAM Core, that headroom can be spent on phase-interleaved oversampling
to suppress nonlinear aliasing on high-gain amplifiers and distortion pedals without exceeding the cost of NAM Core at 1x. At 48 kHz with
`Standard` half-band filters (MSVC 19.44, buf 64):

- **A2-Full at 2x oversampling** is **1.7x–1.8x faster** than the NAM Core A2 fast path at 1x on both tested CPUs (`23.9 us` / 1.8% load on Intel, `47.3 us` / 3.5% load on AMD).
- **A2-Lite at 2x oversampling** is **3.3x–3.5x faster** than NAM Core at 1x (`4.9 us` / 0.4% load on Intel, `8.2 us` / 0.6% load on AMD); **A2-Lite at 4x oversampling** remains **1.6x faster** than NAM Core at 1x on both machines (`9.9 us` / 0.7% load on Intel, `18.2 us` / 1.4% load on AMD).

Two instances on one audio thread (A2-Full with A2-Full, and A2-Full with A2-Lite), paced to real time, buffer sizes 64, 128 and 256, 60 s
per setting: 0 of 157,500 blocks exceeded the deadline on each machine. On the Intel machine (buf 64), `A2-Full + A2-Full` runs at **24.4 us** p50 / **36.4 us** p99 (**3.45x** faster than NAM Core, 1.8% of the deadline), and `A2-Full + A2-Lite` runs at **14.9 us** p50 (**4.26x** faster, 1.1% of the deadline).

Method, load at 44.1 and 96 kHz, the two-instance test and the second model: [docs/RESULTS.md](docs/RESULTS.md). The results apply to the machines
and compilers listed there.

## Quick start

Build and test:

    cmake -S . -B build
    cmake --build build --config Release
    ctest --test-dir build -C Release

CMake integration, as a subdirectory or with FetchContent:

    add_subdirectory(namturbo)
    target_link_libraries(my_plugin PRIVATE namturbo::namturbo)

or from an installed copy:

    cmake --install build --config Release --prefix <folder>

    find_package(namturbo CONFIG REQUIRED)
    target_link_libraries(my_plugin PRIVATE namturbo::namturbo)

Minimal program (from [examples/consumer/main.cpp](examples/consumer/main.cpp)):

```cpp
#include "namturbo/namturbo.h"

auto model = namturbo::Model::load("amp.nam");        // control thread

namturbo::Processor processor(model);                 // one processor per mono stream
namturbo::ProcessorConfig config;
config.sample_rate = 48000.0;                         // host sample rate
config.max_block = 256;                               // largest block passed to process()
processor.prepare(config);                            // control thread, before playback

processor.process(in, out, n);                        // audio thread, every block
```

`Model::load` and `Processor::prepare` throw `namturbo::Error`; `what()` is a complete sentence. `Processor::process` does not throw.

Threading, latency, swaps, monitoring and stereo: [docs/integration-guide.md](docs/integration-guide.md).

## Requirements

| | |
|---|---|
| Processor | **x86-64** with AVX2 and FMA (Intel Haswell+, AMD Excavator/Zen+), or **ARM64 / AArch64** with NEON + FMA (Apple Silicon M1–M4, Linux ARM64 ARMv8.0-A+, Windows ARM64) |
| Compiler | C++20: MSVC (Visual Studio 2022), clang-cl, AppleClang, GCC 13+ or Clang 18+ |
| Build system | CMake 3.16 or newer |
| Models | NAM A2 models (A2-Full, A2-Lite; plain or slimmable), `Linear` (FIR / IR), and `Sequential` chains (mono or multichannel up to 8 channels). Legacy A1 / LSTM / ConvNet architectures are not supported. |

### Test results

| Platform | Status |
|---|---|
| Windows 11 x64, AMD Ryzen 5 7535HS (MSVC 19.44, clang-cl 19.1.5) & Intel Core Ultra 5 245K (MSVC 19.44) | Tests and benchmarks passed |
| GitHub Actions: **macOS ARM64 (Apple Silicon, AppleClang)** | Build (`-Werror`), full test suite, precision checks, and A/B benchmarks passed |
| GitHub Actions: **Linux ARM64 (Ubuntu 24.04 Neoverse, GCC & Clang)** | Build (`-Werror`), full test suite, precision checks, and A/B benchmarks passed |
| GitHub Actions: **Windows ARM64 (MSVC)** | Build (`/W4 /WX`) and full test suite passed |
| GitHub Actions: Windows x64 (MSVC, clang-cl) and Linux x64 (Ubuntu 24.04, GCC & Clang) | Build with warnings as errors and full test suite passed |
| GitHub Actions: Linux x64 (Clang) ASan + UBSan and TSan | Sanitizer builds passed all tests |
| macOS (Intel) | Not tested |

## Accuracy

Reference implementations: the NAM Core A2 fast path and a float64 implementation of the network. The error is the energy of the difference
divided by the energy of the signal, in dB.

- Six A2 captures and five guitar recordings, 60 combinations: error against the NAM Core A2 fast path of -103.5 dB or lower; typical values
  are around -125 dB. The largest errors occur on the high-gain capture.
- Against the float64 implementation, A2-Lite has the same error as the NAM Core A2 fast path; the error of A2-Full is about 2 dB higher.

See [docs/accuracy.md](docs/accuracy.md).

## Limitations

- A2, `Linear`, and `Sequential` models only (legacy A1 / LSTM / ConvNet architectures are rejected with `ErrorCode::NotA2`).
- Requires x86-64 with AVX2 + FMA or ARM64 (AArch64) with NEON + FMA (32-bit ARMv7 and pre-AVX2 x86 are not supported).
- Mono models (`1->1`) use `Processor::process` (or two processors sharing one `Model` for dual-mono stereo); native multichannel models (`1->2`, `2->2`, `2->1`, up to 8 channels) use `Processor::process_multi`.
- A2-Lite has the level of A2-Full but a different waveform: for the model of this repository the error of A2-Lite against A2-Full is -12 dB
  to -17 dB (see [docs/accuracy.md](docs/accuracy.md)). Automatic switching to A2-Lite is disabled by default.
- The sample-rate converter and oversampler are linear-phase. Sample-rate conversion delay is 2.6 ms to 2.8 ms (`Standard`) or about 1 ms
  (`LowLatency`) at host rates of 44.1 kHz and above; 2x and 4x oversampling at 48 kHz add 63 / 71 samples (`Standard`) or 23 / 29 samples
  (`LowLatency`).
- The network runs at the sample rate of the model (normally 48 kHz). Other host rates are converted before and after the network.
- Loudness and level metadata of a model file are reported in `ModelInfo` and are not applied to the signal.

## Documentation

| | |
|---|---|
| [docs/integration-guide.md](docs/integration-guide.md) | Use in a plug-in or another real-time program |
| [docs/api-reference.md](docs/api-reference.md) | Classes and functions, real-time and thread-safety rules |
| [docs/model-compatibility.md](docs/model-compatibility.md) | Accepted and rejected model files |
| [docs/accuracy.md](docs/accuracy.md) | Accuracy and method |
| [docs/RESULTS.md](docs/RESULTS.md) | Benchmark results and method |
| [docs/technique-notes.md](docs/technique-notes.md) | Engine implementation |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Build, test, change requirements |
| [CHANGELOG.md](CHANGELOG.md) | Version history |

## Acknowledgements

namturbo implements the A2 network and reads the model file format of [Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler),
created by Steven Atkinson. [NAM Core](https://github.com/sdatkinson/NeuralAmpModelerCore) is the reference implementation of the network and the
baseline for the accuracy tests and benchmarks of this project. Thanks to Steven Atkinson and to all contributors to Neural Amp Modeler and NAM Core
for the architecture, the open file format, and the reference code, and for the community of capture makers whose work these models come from.

## Licence

MIT, see [LICENSE](LICENSE). `tests/data/test-amp-and-cab.nam` was made by the author of this repository and has the same licence.
Third-party material: [NOTICE](NOTICE).
