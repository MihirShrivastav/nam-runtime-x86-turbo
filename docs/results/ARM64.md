## ARM64 / AArch64 (NEON + FMA)

Head-to-head comparison of `namturbo` NEON + FMA against `NeuralAmpModelerCore v0.7.0` (`98e6836`, compiled with `-O3` and `NAM_ENABLE_A2_FAST`), 48 kHz host and model rate, 2.0 s audio, median of 5 runs on GitHub Actions ARM64 runners.

### macOS ARM64 (Apple Silicon, AppleClang)

| Model | Variant | Buffer | `namturbo` p50 (us) | `namturbo` p99 (us) | `NAM Core` p50 (us) | Speed-up | Real-time factor |
|---|---|---:|---:|---:|---:|---:|---:|
| `test-amp-and-cab.nam` | A2-Full | 32 | 10.29 | 14.79 | 31.62 | **2.99x** | 64.8x |
| `test-amp-and-cab.nam` | A2-Full | 64 | **19.67** | 25.42 | 53.21 | **2.72x** | 67.8x |
| `test-amp-and-cab.nam` | A2-Full | 128 | **38.46** | 50.40 | 105.75 | **2.71x** | 69.3x |
| `test-amp-and-cab.nam` | A2-Full | 256 | **79.29** | 108.22 | 207.92 | **2.59x** | 67.3x |
| `test-amp-and-cab.nam` | A2-Lite | 32 | **1.79** | 2.58 | 4.54 | **2.44x** | 372.0x |
| `test-amp-and-cab.nam` | A2-Lite | 64 | **3.50** | 4.92 | 7.92 | **2.21x** | 381.0x |
| `test-amp-and-cab.nam` | A2-Lite | 128 | 7.00 | 9.38 | 15.21 | **2.15x** | 381.0x |
| `test-amp-and-cab.nam` | A2-Lite | 256 | **13.58** | 19.09 | 29.96 | **2.17x** | 392.6x |
| `a2-example.nam` | A2-Full | 32 | 10.75 | 14.75 | 32.50 | **3.02x** | 62.0x |
| `a2-example.nam` | A2-Full | 64 | **20.50** | 27.04 | 56.46 | **2.84x** | 65.0x |
| `a2-example.nam` | A2-Full | 128 | 40.25 | 54.34 | 108.12 | **2.70x** | 66.3x |
| `a2-example.nam` | A2-Full | 256 | 79.88 | 100.17 | 202.04 | **2.53x** | 66.8x |
| `a2-example.nam` | A2-Lite | 32 | 1.88 | 2.62 | 4.54 | **2.42x** | 355.6x |
| `a2-example.nam` | A2-Lite | 64 | **3.38** | 4.88 | 7.75 | **2.18x** | 395.1x |
| `a2-example.nam` | A2-Lite | 128 | **6.75** | 9.13 | 14.96 | **2.22x** | 395.1x |
| `a2-example.nam` | A2-Lite | 256 | 13.71 | 17.68 | 29.92 | **2.21x** | 389.1x |

4x phase-interleaved oversampling at 48 kHz (buf 64, `a2-example.nam`): A2-Full **78.88 us** (**16.9x** RT, 5.9% load); A2-Lite **15.25 us** (**87.4x** RT, 1.1% load).

### Linux ARM64 (Neoverse N2 - Clang & GCC, Ubuntu 24.04)

| Compiler | Variant | Buffer | `namturbo` p50 (us) | `NAM Core` p50 (us) | Speed-up | Real-time factor |
|---|---|---:|---:|---:|---:|---:|
| Clang (`ubuntu-24.04-arm`) | A2-Full | 32 | 17.50 | 47.41 | **2.70x** | 38.1x |
| Clang (`ubuntu-24.04-arm`) | A2-Full | 64 | **34.31** | 85.94 | **2.51x** | 38.9x |
| Clang (`ubuntu-24.04-arm`) | A2-Full | 128 | 68.44 | 159.15 | **2.33x** | 39.0x |
| Clang (`ubuntu-24.04-arm`) | A2-Full | 256 | 138.14 | 306.39 | **2.23x** | 38.6x |
| Clang (`ubuntu-24.04-arm`) | A2-Lite | 32 | 3.38 | 6.96 | **2.06x** | 197.5x |
| Clang (`ubuntu-24.04-arm`) | A2-Lite | 64 | **6.42** | 13.35 | **2.08x** | 207.6x |
| Clang (`ubuntu-24.04-arm`) | A2-Lite | 128 | **12.38** | 26.06 | **2.11x** | 215.5x |
| Clang (`ubuntu-24.04-arm`) | A2-Lite | 256 | **24.72** | 51.44 | **2.09x** | 215.8x |
| GCC (`ubuntu-24.04-arm`) | A2-Full | 32 | 18.02 | 42.79 | **2.40x** | 37.0x |
| GCC (`ubuntu-24.04-arm`) | A2-Full | 64 | **35.39** | 77.46 | **2.20x** | 37.7x |
| GCC (`ubuntu-24.04-arm`) | A2-Full | 128 | 70.67 | 144.42 | **2.06x** | 37.7x |
| GCC (`ubuntu-24.04-arm`) | A2-Full | 256 | 142.27 | 281.41 | **1.98x** | 37.5x |
| GCC (`ubuntu-24.04-arm`) | A2-Lite | 32 | **3.53** | 10.57 | **3.04x** | 189.0x |
| GCC (`ubuntu-24.04-arm`) | A2-Lite | 64 | **6.74** | 20.54 | **3.06x** | 197.9x |
| GCC (`ubuntu-24.04-arm`) | A2-Lite | 128 | **13.03** | 40.30 | **3.13x** | 204.6x |
| GCC (`ubuntu-24.04-arm`) | A2-Lite | 256 | **25.70** | 79.84 | **3.12x** | 207.5x |

4x phase-interleaved oversampling at 48 kHz (buf 64, `a2-example.nam`):
- **Clang:** A2-Full **155.00 us** (8.6x RT, 11.6% load); A2-Lite **27.92 us** (47.8x RT, 2.1% load).
- **GCC:** A2-Full **160.92 us** (8.3x RT, 12.1% load); A2-Lite **29.96 us** (44.5x RT, 2.2% load).

**ARM64 Correctness (all 3 runners):** Error against the NAM Core fast path is **-132.1 dB** ESR on `a2-example.nam` Full (**-129.0 dB** Lite) and **-130.0 dB** ESR on `test-amp-and-cab.nam` Full (**-127.3 dB** Lite). `precision_probe` 20-level DC mean matches or beats NAM Core (**-115.5 dB** vs **-115.5 dB**), with bit-exact block-split invariance across all buffer sizes.
