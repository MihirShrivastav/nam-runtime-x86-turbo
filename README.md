# namturbo

Runtime for Neural Amp Modeler (NAM) A2 models on x86-64 CPUs with AVX2 and FMA.

## Overview

namturbo executes NAM A2 models (A2-Full and A2-Lite), `Linear` (FIR / IR) models, and composite `Sequential` chains — in mono or multichannel (up to 8 channels, including `1->2` mono-to-stereo and `2->2` stereo-to-stereo) — in real time. Inference is 2.4x to 7x faster than the NAM Core A2 fast path on mono A2, 1.7x to 3.1x faster on `Linear` direct/FFT convolution, 3.8x to 4.2x faster on `Sequential` amp+cab chains, and up to 16.9x faster on multichannel A2-Lite (see [Results](#results)). The library is written in C++20, has no external dependencies at run time, and is built with CMake.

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

- **A2-Full engine.** One time frame of 8 channels is one 256-bit register. Convolutions use fused multiply-add. Each loaded weight vector is
  applied to a tile of 6 frames.
- **A2-Lite engine.** A register holds 8 consecutive frames of one channel, so that all lanes are used with 3 channels. Convolution,
  activation, head accumulation and residual update are computed per tile, and intermediate values stay in registers.
- **History rings.** Per-layer power-of-two rings with a mirrored tail. Every tap reads a contiguous window; the inner loops contain no wrap
  branches.
- **Two-level accumulation.** The products of one tap are summed first and then added to the running sum. Cost: about 3% of the block time.
  Effect: the rounding error is 7 dB lower (see [Accuracy](#accuracy)).
- **Denormals and idle silence.** FTZ and DAZ are set during `process` and the previous state is restored on return. After 6347 consecutive
  exact-zero samples, silent blocks skip inference and output the exact steady-state silence value (bit-identical on wake-up).
- **Shared prepacked weights.** Loaded models prepack weights once and share them read-only across stereo processors and 2x/4x oversampling
  phases.
- **Resampler.** Rational polyphase filters evaluate only the retained output samples, with AVX2 dot products. Both stages share one design
  grid, so that the total delay is an integer number of host samples.
- **Linear & Sequential engines.** Short `Linear` kernels (`<= 512` taps) use AVX2/FMA direct FIR over a contiguous sliding buffer; longer IRs switch automatically to a zero-latency Uniformly Partitioned FFT (`256`-sample AVX2 direct head + `512`-point radix-2 FFT tail with AVX2 complex FMA accumulation). `Sequential` chains pre-allocate intermediate channel buffers in `reset()` and chain-prewarm across stages for exact parity with NAM Core.
- **Audio thread.** Swaps are prepared on a control thread and published with a single atomic exchange. Retired engines are freed by
  `Processor::service`.

See [docs/technique-notes.md](docs/technique-notes.md).

## Results

<!-- results:start -->

Speed-up over the NAM Core A2 fast path, 48 kHz, model `test-amp-and-cab.nam`, median of 5 runs. A speed-up of 3x means one third of the processing time. Further rates and details: [docs/RESULTS.md](docs/RESULTS.md).

**A2-Full** (buffer size in samples)

| Machine and compiler | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| AMD Ryzen 5 7535HS, clang-cl 19.1.5 | 2.8x | 2.5x | 2.4x | 2.4x |
| AMD Ryzen 5 7535HS, MSVC 19.44 | 3.5x | 3.2x | 3.2x | 3.2x |
| Intel Core Ultra 5 245K, MSVC 19.44 | 3.2x | 3.0x | 2.8x | 2.8x |

**A2-Lite** (buffer size in samples)

| Machine and compiler | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|
| AMD Ryzen 5 7535HS, clang-cl 19.1.5 | 4.6x | 5.1x | 5.4x | 5.2x |
| AMD Ryzen 5 7535HS, MSVC 19.44 | 5.2x | 5.8x | 6.1x | 6.2x |
| Intel Core Ultra 5 245K, MSVC 19.44 | 5.4x | 5.8x | 6.4x | 6.5x |

<!-- results:end -->

*Baseline note: AMD Ryzen 5 7535HS (MSVC 19.44, 48 kHz) was refreshed against `NeuralAmpModelerCore v0.7.0` (`98e6836`); Intel Core Ultra 5 245K and AMD `clang-cl` rows reflect `v0.6.0` (`d3189ed`).*

**Linear, Sequential & Multichannel (v1.3.0).** Head-to-head against `NeuralAmpModelerCore` (compiled with `/O2 /arch:AVX2` + `NAM_ENABLE_A2_FAST`, 48 kHz, MSVC 19.44, Windows 11; full table in [docs/RESULTS.md](docs/RESULTS.md)):

| Case | Buf 64 (`namturbo` vs Core) | Buf 256 (`namturbo` vs Core) | Max Diff vs Core |
|---|---:|---:|---:|
| Linear 256-tap Direct (`1->1`, `1->2`) | **1.7x faster** (`1.06` / `2.08` us) | **1.8x faster** (`3.94` / `7.76` us) | `1.69e-08` |
| Linear 2048–4096-tap FFT (`1->1`, `1->2`) | **2.4x–3.0x faster** (`3.92`–`8.05` us) | **2.5x–3.1x faster** (`15.4`–`31.6` us) | `4.55e-08` |
| Linear 48000-tap 1s Reverb FFT (`1->2`) | **2.1x faster** (`20.9` us, 1.5% CPU) | **2.5x faster** (`76.5` us, 1.4% CPU) | `6.69e-08` |
| Multichannel A2-Full (`1->2`, `2->2`) | **4.8x–5.1x faster** (`25.5` / `27.3` us) | **4.4x–4.6x faster** (`98.1` / `105.0` us) | `7.45e-09` |
| Multichannel A2-Lite (`1->2`, `2->2`) | **15.2x–16.0x faster** (`5.52` / `5.87` us) | **16.3x–16.9x faster** (`17.7` / `18.7` us) | `7.45e-09` |
| Sequential: A2-Full + 2048 Stereo IR (`1->2`) | **4.2x faster** (`33.5` us, 2.5% CPU) | **4.1x faster** (`129.9` us, 2.4% CPU) | `6.00e-09` |
| Sequential: A2-Lite + 2048 Stereo IR (`1->2`) | **3.8x faster** (`12.8` us, 1.0% CPU) | **3.9x faster** (`48.6` us, 0.9% CPU) | `2.97e-09` |

**Oversampling.** Because the 1x engine uses a fraction of the time of NAM Core, that headroom, for instance, can be spent on phase-interleaved oversampling
to suppress nonlinear aliasing on high-gain amplifiers and distortion pedals without exceeding the cost of NAM Core at 1x. At 48 kHz with
`Standard` half-band filters (MSVC 19.44, `test-amp-and-cab.nam`):

- **A2-Full at 2x oversampling** is 1.2x to 1.7x faster than the NAM Core A2 fast path at 1x on both tested CPUs (2.0% to 2.1% load on Intel,
  2.8% to 3.8% on AMD).
- **A2-Lite at 2x oversampling** is 2.0x to 3.1x faster than NAM Core at 1x; **A2-Lite at 4x oversampling** remains 1.2x to 1.5x faster than
  NAM Core at 1x on the Intel machine (0.8% to 1.0% load) and 1.1x to 1.2x faster at buffer sizes 128 to 512 on the AMD machine.

Two instances on one audio thread (A2-Full with A2-Full, and A2-Full with A2-Lite), paced to real time, buffer sizes 64, 128 and 256, 60 s
per setting: 0 of 157,500 blocks exceeded the deadline on each machine. The slowest block used 32% of the deadline on the AMD machine
and 13% on the Intel machine (A2-Full with A2-Full, buffer size 64).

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
| Processor | x86-64 with AVX2 and FMA (Intel Haswell or newer, AMD Excavator or Zen and newer) |
| Compiler | C++20: MSVC (Visual Studio 2022), clang-cl, GCC 13 or Clang 18 |
| Build system | CMake 3.16 or newer |
| Models | NAM A2 models (A2-Full, A2-Lite; plain or slimmable), `Linear` (FIR / IR), and `Sequential` chains (mono or multichannel up to 8 channels). Legacy A1 / LSTM / ConvNet architectures are not supported. |

### Test results

| Platform | Status |
|---|---|
| Windows 11, AMD Ryzen 5 7535HS, MSVC 19.44 and clang-cl 19.1.5 | Tests and benchmarks passed |
| Windows 11, Intel Core Ultra 5 245K, MSVC 19.44 | Tests and benchmarks passed |
| GitHub Actions: Windows Server 2022 (MSVC, clang-cl) and Linux, Ubuntu 24.04 (GCC 13.3, Clang 18.1) | Build with warnings as errors and tests passed; no benchmarks |
| GitHub Actions: Linux, Ubuntu 24.04, Clang 18.1 | AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer builds passed the tests |
| macOS (Intel) | Not tested |
| ARM | Not supported (AVX2 required) |

## Accuracy

Reference implementations: the NAM Core A2 fast path and a float64 implementation of the network. The error is the energy of the difference
divided by the energy of the signal, in dB.

- Six A2 captures and five guitar recordings, 60 combinations: error against the NAM Core A2 fast path of -103.5 dB or lower; typical values
  are around -125 dB. The largest errors occur on the high-gain capture.
- Against the float64 implementation, A2-Lite has the same error as the NAM Core A2 fast path; the error of A2-Full is about 2 dB higher.

See [docs/accuracy.md](docs/accuracy.md).

## Limitations

- A2, `Linear`, and `Sequential` models only (legacy A1 / LSTM / ConvNet architectures are rejected with `ErrorCode::NotA2`).
- x86-64 with AVX2 and FMA only.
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
