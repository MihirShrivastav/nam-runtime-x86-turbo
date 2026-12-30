## ARM64 / AArch64 NEON + FMA (v1.5.0)

Head-to-head comparison of `namturbo` NEON + FMA against `NeuralAmpModelerCore v0.7.0` (`98e6836`, compiled with `-O3` and `NAM_ENABLE_A2_FAST`), 48 kHz host and model rate, 2.0 s audio, median of 5 runs on GitHub Actions ARM64 runners.

### macOS ARM64 (Apple Silicon, AppleClang)

| Model | Variant | Buffer | `namturbo` p50 (us) | `namturbo` p99 (us) | `NAM Core` p50 (us) | Speed-up | Real-time factor |
|---|---|---:|---:|---:|---:|---:|---:|
| `test-amp-and-cab.nam` | A2-Full | 32 | 10.29 | 14.79 | 31.62 | **2.99x** | 64.8x |
| `test-amp-and-cab.nam` | A2-Full | 64 | **19.67** | 25.42 | 53.21 | **2.72x** | 67.8x |
| `test-amp-and-cab.nam` | A2-Full | 128 | 40.00 | 50.40 | 105.75 | **2.65x** | 66.7x |
| `test-amp-and-cab.nam` | A2-Full | 256 | 80.54 | 108.22 | 207.92 | **2.59x** | 66.2x |
| `test-amp-and-cab.nam` | A2-Lite | 32 | 1.88 | 2.58 | 4.54 | **2.42x** | 355.6x |
| `test-amp-and-cab.nam` | A2-Lite | 64 | **3.60** | 4.92 | 7.92 | **2.16x** | 369.9x |
| `test-amp-and-cab.nam` | A2-Lite | 128 | 7.08 | 9.38 | 15.21 | **2.13x** | 376.5x |
| `test-amp-and-cab.nam` | A2-Lite | 256 | 13.83 | 19.09 | 29.96 | **2.17x** | 385.6x |
| `a2-example.nam` | A2-Full | 32 | 10.75 | 14.75 | 32.50 | **3.02x** | 62.0x |
| `a2-example.nam` | A2-Full | 64 | 20.54 | 27.04 | 56.46 | **2.74x** | 64.9x |
| `a2-example.nam` | A2-Full | 128 | 40.25 | 54.34 | 108.12 | **2.70x** | 66.3x |
| `a2-example.nam` | A2-Full | 256 | 79.88 | 100.17 | 202.04 | **2.53x** | 66.8x |
| `a2-example.nam` | A2-Lite | 32 | 1.88 | 2.62 | 4.54 | **2.42x** | 355.6x |
| `a2-example.nam` | A2-Lite | 64 | **3.54** | 4.88 | 7.75 | **2.16x** | 376.4x |
| `a2-example.nam` | A2-Lite | 128 | 6.96 | 9.13 | 14.96 | **2.14x** | 383.3x |
| `a2-example.nam` | A2-Lite | 256 | 13.71 | 17.68 | 29.92 | **2.18x** | 389.1x |

4x phase-interleaved oversampling at 48 kHz (buf 64, `a2-example.nam`): A2-Full **87.12 us** (15.3x RT, 6.5% load); A2-Lite **16.17 us** (82.5x RT, 1.2% load).

### Linux ARM64 (Neoverse N2 — Clang & GCC, Ubuntu 24.04)

| Compiler | Variant | Buffer | `namturbo` p50 (us) | `NAM Core` p50 (us) | Speed-up | Real-time factor |
|---|---|---:|---:|---:|---:|---:|
| Clang (`ubuntu-24.04-arm`) | A2-Full | 32 | 17.53 | 47.41 | **2.68x** | 38.0x |
| Clang (`ubuntu-24.04-arm`) | A2-Full | 64 | **34.50** | 85.94 | **2.49x** | 38.7x |
| Clang (`ubuntu-24.04-arm`) | A2-Full | 128 | 69.24 | 159.15 | **2.30x** | 38.5x |
| Clang (`ubuntu-24.04-arm`) | A2-Full | 256 | 138.54 | 306.39 | **2.21x** | 38.5x |
| Clang (`ubuntu-24.04-arm`) | A2-Lite | 32 | 3.38 | 6.96 | **2.06x** | 197.5x |
| Clang (`ubuntu-24.04-arm`) | A2-Lite | 64 | **6.42** | 13.35 | **2.08x** | 207.6x |
| Clang (`ubuntu-24.04-arm`) | A2-Lite | 128 | 12.41 | 26.06 | **2.10x** | 214.9x |
| Clang (`ubuntu-24.04-arm`) | A2-Lite | 256 | 24.73 | 51.44 | **2.08x** | 215.7x |
| GCC (`ubuntu-24.04-arm`) | A2-Full | 32 | 18.02 | 42.79 | **2.40x** | 37.0x |
| GCC (`ubuntu-24.04-arm`) | A2-Full | 64 | **35.39** | 77.46 | **2.20x** | 37.7x |
| GCC (`ubuntu-24.04-arm`) | A2-Full | 128 | 70.69 | 144.42 | **2.05x** | 37.7x |
| GCC (`ubuntu-24.04-arm`) | A2-Full | 256 | 142.50 | 281.41 | **1.97x** | 37.4x |
| GCC (`ubuntu-24.04-arm`) | A2-Lite | 32 | 3.56 | 10.57 | **2.96x** | 187.3x |
| GCC (`ubuntu-24.04-arm`) | A2-Lite | 64 | **6.74** | 20.54 | **3.04x** | 197.9x |
| GCC (`ubuntu-24.04-arm`) | A2-Lite | 128 | 13.05 | 40.30 | **3.09x** | 204.4x |
| GCC (`ubuntu-24.04-arm`) | A2-Lite | 256 | 25.75 | 79.84 | **3.10x** | 207.1x |

4x phase-interleaved oversampling at 48 kHz (buf 64, `a2-example.nam`, Clang): A2-Full **156.83 us** (8.5x RT, 11.8% load); A2-Lite **27.92 us** (47.8x RT, 2.1% load).

**ARM64 Correctness (all 3 runners):** Error against the NAM Core fast path is **-132.1 dB** ESR on `a2-example.nam` Full (**-129.0 dB** Lite) and **-130.0 dB** ESR on `test-amp-and-cab.nam` Full (**-127.3 dB** Lite). `precision_probe` 20-level DC mean matches or beats NAM Core (**-115.5 dB** vs **-115.5 dB**), with bit-exact block-split invariance across all buffer sizes.
