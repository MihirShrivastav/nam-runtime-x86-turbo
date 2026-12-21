# `namturbo` Performance Optimization Roadmap

> Generated from a 4-perspective microarchitectural & algorithmic audit of `namturbo v1.3.0` (`A2-Full AVX2`, `A2-Lite AVX2`, `Linear FFT & Sequential`, and `Processor / Resampler`).
>
> **Core Invariants (must hold for every change):**
> - Zero allocation, deallocation, locking, or exceptions on the audio thread (`test_realtime`, `test_swap`).
> - Bit-exact block-split invariance (`avx2_block_split_invariance`) and float32 machine-epsilon parity vs `NeuralAmpModelerCore v0.7.0` (`ESR <= -125 dB` on A2, `<= 1e-7` on Linear/Sequential).
> - `cpu_features.cpp` must remain compiled without AVX2/FMA flags so non-AVX2 CPUs fail gracefully with `Error::UnsupportedCpu`.

---

## Executive Summary & Estimated Ceiling

| Subsystem | Current Lead vs `NAM Core v0.7.0` | Est. Additional Gain | Projected Lead |
|---|---:|---:|---:|
| **A2-Full (1x)** | 3.2x–3.5x (MSVC), 2.4x–2.8x (Clang) | **+35–55%** (MSVC), **+25–40%** (Clang) | **~4.3x–5.0x** |
| **A2-Lite (1x)** | 5.2x–6.2x (MSVC), 4.6x–5.4x (Clang) | **+30–45%** (MSVC), **+20–30%** (Clang) | **~7.0x–8.5x** |
| **2x / 4x Oversampling** | 1.2x–3.1x faster than Core @ 1x | **2.5x–3.5x** on half-band filters | Nearly free OS overhead |
| **Linear Direct FIR (`<= 512` taps)** | 1.7x–1.8x | **2.5x–4.0x** | **~4.5x–7.0x** |
| **Linear FFT (`2048–4096` taps)** | 2.4x–3.1x | **3.0x–5.0x** | **~8x–14x** |
| **Linear Long Reverb (`48000` taps)** | 2.1x–2.5x | **2x–3x** (Tier 2), **8x–12x** (w/ NUPC) | **~5x–25x** |
| **Sequential (`A2 + 2048 IR 1->2`)** | 3.8x–4.2x | **+25–45%** | **~5.0x–6.0x** |

---

## Tier 1 — Immediate Quick Wins (Low Complexity, High ROI)

### 1.1 Enable `/arch:AVX2` on MSVC for AVX2 Translation Units
- **Files:** `CMakeLists.txt:54-60`
- **Root Cause:** `if(NOT MSVC OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")` only sets `-mavx2;-mfma` on Clang/GCC, leaving MSVC builds of `src/a2_avx2.cpp`, `src/a2_lite_avx2.cpp`, `src/resampler.cpp`, and `src/linear_engine.cpp` compiled **without `/arch:AVX2`**. Scalar code interleaved with 256-bit intrinsics emits legacy non-VEX SSE instructions, causing AVX-SSE transition penalties on Intel and suboptimal `vmovss` + `vbroadcastss` sequences.
- **Fix:** Add an `else()` branch applying `COMPILE_OPTIONS "/arch:AVX2"` strictly to those 4 AVX2 translation units (leaving `cpu_features.cpp` untouched).
- **Impact:** **+5–15% on MSVC** (Intel & AMD). **ESR Risk:** None (bit-identical).

### 1.2 4-Way `t`-Tiled AVX2 Accumulators in Half-Band Oversampling Filters
- **Files:** `src/resampler.cpp:214-224, 261-271, 359-369, 433-443`
- **Root Cause:** `HalfBandUp2x` and `HalfBandDown2x` use a single `__m256 acc` across `k = 0..M_-1` (`M_ = 32` for `Standard`), hitting a 4-cycle FMA loop-carried dependency (~12.5% of peak FMA throughput) and repeating `_mm256_set1_ps(c[k])` every 8 samples.
- **Fix:** Tile the outer `t` loop by 4× (`t += 32`) with 4 independent `__m256` accumulators (`acc0..acc3`) sharing each broadcast `vc`, with 2× and 1× tails. Also vectorize the scalar interleave/de-interleave loops in 4× `Oversampler` (`src/resampler.cpp:407-415, 581-594, 610-629`).
- **Impact:** **2.5x–3.5x speedup** on all 2x/4x oversampling and 192 kHz outer stages. **ESR Risk:** None (100% bit-identical).

### 1.3 Fix Guaranteed YMM Register Spills in A2-Full & A2-Lite
- **Files:** `src/a2_avx2.cpp:447-454, 485-492`; `src/a2_lite_avx2.cpp:360-370, 413-432`
- **Root Cause:**
  - `a2_avx2.cpp`: `layer_rest` preloads `w1[8]` (18 live YMMs > 16) and `run_head` preloads `hw[16]` (24 live YMMs > 16), forcing stack spills on every tile.
  - `a2_lite_avx2.cpp`: `head_tile<T>` uses `__m256 acc[T]` and `process_multi` uses `__m256 rv[kMaxIoChannels]`, which MSVC demotes to the stack.
- **Fix:** Stream `l1x1` and `head_w` from L1D inside the inner loop in A2-Full; replace `acc[T]` with named `__m256 a0..a7` registers (`8 -> 4 -> 2 -> 1`) in A2-Lite.
- **Impact:** **+2–6%** overall (up to 2× faster head on MSVC). **ESR Risk:** None (bit-identical).

### 1.4 64-Byte Cache-Line Alignment, Contiguous Weight Slab, `__restrict` & `FORCEINLINE`
- **Files:** `src/engine_util.h:59-64`, `src/a2_packed.h:16-31`, `src/a2_avx2.cpp`, `src/a2_lite_avx2.cpp`
- **Root Cause:**
  - `AlignedFloats` aligns to 32B instead of 64B (50% cache-line split probability on 256B weight taps).
  - `PackedA2FullLayer` lacks `alignas(64)` (`conv_b[8]` splits a cache line), and 23 separate `L.W` heap allocations break contiguous L2 streaming.
  - Hot kernels lack `__restrict` (`NAMTURBO_RESTRICT`), `NAMTURBO_FORCEINLINE`, and `_mm256_broadcast_ss(&mem)`, preventing broadcast hoisting (e.g., 36 vs 12 `l1x1` broadcasts/tile in A2-Lite `finish_vector`) and `disp8` pointer biasing.
- **Fix:** Upgrade `AlignedFloats` to 64B, add `alignas(64)` + single contiguous `W` slab for `PackedA2Full`, add `NAMTURBO_RESTRICT` & `NAMTURBO_FORCEINLINE`, prune dead `switch` cases, and use `_mm256_broadcast_ss`.
- **Impact:** **+5–10%** combined. **ESR Risk:** None (bit-identical).

### 1.5 Runtime Wrapper & Denormal Cleanups (`Processor`, `Monitor`, `LinearEngine`)
- **Files:** `src/engine_util.h:100-114`, `src/processor.cpp:436-446, 853-867`, `src/monitor.h:92-98`, `src/linear_engine.cpp:237`, `src/a2_avx2.cpp:176-206`, `src/a2_lite_avx2.cpp:237-267`
- **Root Cause & Fixes:**
  1. **Conditional `ScopedNoDenormals`:** Skip `_mm_setcsr` (`LDMXCSR`) when `(saved_ & 0x8040u) == 0x8040u`, and hoist one guard to `Processor::process_multi` + `LinearEngine::process_multi` (eliminates 8–16 serializing stalls/block in 4x OS and protects `LinearEngine` reverb tails from Intel denormal slowdowns).
  2. **Cached EMA `alpha` & fast `Monitor::bucket_of`:** Cache `std::exp(-block_ns / ema_tau_ns)` on `(n, tau_ns)` and precompute `1.0 / std::log(1.05)` (eliminates ~100 cycles/block of transcendental math when monitoring/adaptive is active).
  3. **Early-exit `is_all_pos_zero`:** Check `in[0]` / first 8 floats before scanning the full block on active audio.
  4. **AVX2 f64 ↔ f32 conversion:** Use `_mm256_cvtpd_ps` / `_mm256_cvtps_pd` in `Processor::process_multi(double)`.
  5. **False sharing:** Separate audio-thread vs control-thread fields in `Processor::Impl` with `alignas(64)`.
- **Impact:** **+3–8%** at 32/64-sample buffers & 4x OS + denormal safety. **ESR Risk:** None.

---

## Tier 2 — Core Engine & DSP Upgrades (Medium Complexity, Massive Gains)

### 2.1 A2-Full: `kConvTile = 8` (L1D `acc[0..7]` keeping bit-exact two-level sum) + Fused `LeakyReLU`/`HS` Epilogue
- **Files:** `src/a2_avx2.cpp:96-143, 395-406, 427-445`
- **Root Cause:** `kConvTile = 6` runs 6 FMAs (3 cyc) against a 4-cycle FMA latency (25% FMA bubble), fills 16/16 YMMs, and leaves remainder tiles on every power-of-2 buffer (`64 = 10×6 + 4`). Separate `conv -> Z_ -> act/HS -> A_ -> 1x1` passes generate 184 KB/block of unnecessary L1D traffic.
- **Fix:** Move to `kConvTile = 8` holding `part[0..7]` in 8 YMMs and `acc[0..7]` in a 64B-aligned stack scratchpad (touched only once per tap `k`, every 64 FMAs = 32 cyc), freeing 8 YMMs for load pipelining. Fuse `LeakyReLU` + `HS` accumulation (templated `<bool First, bool Last>`) into `conv_tile` epilogue to delete `Z_` completely.
- **Impact:** **+16–25%** on A2-Full. **ESR Risk:** None (100% bit-identical two-level sum).

### 2.2 A2-Full & A2-Lite: Eliminate `X_` Round-Trip & Inter-Layer `ring_write` Copies
- **Files:** `src/a2_lite_avx2.cpp:96-137, 350-385, 436-438`; `src/a2_avx2.cpp:75-90, 303-341, 421-424, 478`
- **Root Cause:** Every block executes 24 (A2-Full) to 72 (A2-Lite) `ring_write` copies through `X_`, even though `x_old` is already hot in `states_[l].ring` from tap `K-1`. `a2_lite_avx2::ring_write` also has a store-to-load forwarding hazard copying the mirror from `ring` instead of `src`.
- **Fix:** Write `rechannel` directly to `states_[0].ring`, `residual` directly to `states_[l+1].ring`, and last-layer `HS` directly to `head_ring_`, with a small inline AVX2 mirror-fixup only when near wrap (`wp + n > R` or `wp < M`).
- **Impact:** **+8–15%** (A2-Lite), **+4–8%** (A2-Full). **ESR Risk:** None (bit-identical).

### 2.3 A2-Lite: `FV = 4` Tile Width (32 Frames/Tile) + `D = 1` Contiguous Mirror
- **Files:** `src/a2_lite_avx2.cpp:146-215, 393-409, 413-440`
- **Root Cause:** `FV = 3` (24 frames) leaves remainder tiles on `32, 64, 128` (`n=32` runs an `FV=1` tail at 4 loads : 3 FMAs). `D = 1` layers (33 conv taps + 16 head taps) chase `base[K]`/`hb[16]` pointers unnecessarily.
- **Fix:** Add `FV = 4` (`12 acc + 3 wb + 1 h = 16` YMMs, 0.58 loads/FMA; keep `FV=3` for `n=48`) and verify zero spills on MSVC. Extend `D = 1` ring mirrors by `lookback` floats so `base[k] == base[0] + k` with zero wrap. Unroll `j = 0..2` on Clang/GCC.
- **Impact:** **+10–18%** on A2-Lite. **ESR Risk:** None (bit-identical).

### 2.4 Linear Engine: 256-pt AVX2 Radix-4 RFFT + Shared Multichannel FDL + Broadcast-Tap Tiled FIR
- **Files:** `src/linear_engine.cpp`, `src/linear_engine.h`, `src/sequential_engine.cpp`
- **Root Cause:**
  1. `Radix2Fft512` is a 100% scalar 512-point complex FFT on real audio (2× wasted work + scalar butterflies + un-fused `1/N` pass).
  2. `1->2` computes forward FFT and FDL **twice** on identical mono input; `2->1` runs 2 IFFTs instead of summing in frequency domain; `2->2` loads shared kernel partitions twice.
  3. Direct FIR (`dot_avx2`) uses 2 accumulators and pays `hsum256_ps` every single sample; FFT head loop interleaves sample-by-sample with `cur_block`.
  4. FDL complex MAC reloads/stores `acc_re/im` on every partition (187× for 48k reverb) with a wrap branch.
- **Fix:**
  1. Implement **256-point AVX2 Radix-4 Real-to-Complex RFFT** (pre-multiply `1/N` into kernel partitions) — halves FFT size, FDL RAM, and FDL MAC FLOPs.
  2. Split `InputFftState` (per `in_ch_`) from output state so `1->2` runs 1 forward RFFT + shared FDL, `2->1` runs 1 IFFT, and `2->2` fuses shared kernel loads.
  3. Replace `dot_avx2` with **output-vectorized broadcast-tap FIR** (16–32 outputs in registers, zero `hsum256_ps`, chunked FFT head, shared `1->2` history).
  4. 4×-unrolled, branchless 2-range FDL MAC with 64B-aligned `AlignedFloats` + ping-pong `stage_bufs_` in `SequentialEngine`.
- **Impact:** **3x–5x** on 2k–4k IRs, **2.5x–4x** on Direct FIR, **2x–3x** on 48k reverb, **+25–40%** on `Sequential`. **ESR Risk:** None (`< 1e-7`).

### 2.5 Resampler & Multichannel A2 Specializations
- **Files:** `src/resampler.cpp:477-525, 673-710`, `src/processor.cpp:454-484, 544-548`, `src/a2_avx2.cpp:312-360, 483-506`, `src/a2_lite_avx2.cpp:180-197, 441-457`
- **Fixes:**
  1. Specialized symmetric/tiled AVX2 `1:2` & `2:1` kernels for 96 kHz & 192 kHz inner stages (**2x–3x** on 96 kHz).
  2. Share immutable 162 KB 44.1 kHz filter tables across stereo channels with fused 2-channel `PolyphaseStage` (eliminates 324 KB L1/L2 thrashing).
  3. Fold `in_ch > 1` mixin into A2-Full `conv_tile` init (deletes 23 extra `Z_` passes on `2->2`) and fuse 2-output-channel head loops in A2-Full & A2-Lite.
- **Impact:** **2x–3x** on 96 kHz, **+5–10%** on stereo A2. **ESR Risk:** None / `< 1 ULP`.

---

## Tier 3 — Specialized / High-Complexity

### 3.1 Non-Uniform Partitioned Convolution (NUPC) for Very Long IRs (`> 4096` taps)
- **Files:** `src/linear_engine.cpp`
- **Approach:** 3-tier zero-latency Gardner schedule (`256` direct head → `7×256` → `6×1024` → `10×4096` RFFT partitions) with sub-block work spreading across 256-sample ticks to avoid callback spikes.
- **Impact:** **3x–5x** on 48,000-tap (1 s) reverbs on top of Tier 2.4 (~8× fewer FDL MACs/sample). **Complexity:** High.

### 3.2 `n = 1` Scalar-FMA Fast Path & Swap Catch-Up p99 Smoothing
- **Files:** `src/a2_lite_avx2.cpp`, `src/processor.cpp:26-28, 202-213, 305-322`
- **Approach:** Dedicated `_mm_fmadd_ss` single-frame path for block size `n = 1` (**2x–3x** at `n = 1`); lower `kCatchUpTarget` (512 → 128) and remove redundant acquire fence in audio-thread `copy_history_local` to cut swap p99 spikes.

---

## Suggested Execution Order (Phased PRs)

1. **PR 1 (`perf/tier1-quick-wins`):** Items `1.1` (`/arch:AVX2` on MSVC), `1.2` (4-way tiled Half-Band OS), `1.3` (YMM spill fixes), `1.4` (64B alignment + `__restrict` + `FORCEINLINE`), `1.5` (conditional `ScopedNoDenormals`, cached EMA/Monitor, AVX2 f64↔f32, `is_all_pos_zero` early-exit).
2. **PR 2 (`perf/linear-rfft-tiled-fir`):** Item `2.4` (256-pt AVX2 Radix-4 RFFT + shared multichannel FDL + broadcast-tap tiled FIR + 4×-unrolled FDL).
3. **PR 3 (`perf/a2-full-tile8-fusion`):** Items `2.1` (`kConvTile = 8` + fused `LeakyReLU`/`HS`), `2.2` (A2-Full direct ring-to-ring), `2.5` (A2-Full stereo mixin/head).
4. **PR 4 (`perf/a2-lite-fv4-direct-ring`):** Items `2.2` (A2-Lite direct ring-to-ring + STLF fix), `2.3` (`FV = 4` + `D = 1` contiguous mirror), `2.5` (A2-Lite `head_tile_2oc`).
5. **PR 5 (`perf/resampler-multichannel`):** Item `2.5` (96/192 kHz symmetric/tiled kernels + shared-table stereo 44.1 kHz).
6. **PR 6 (`perf/linear-nupc`, optional):** Item `3.1` (Non-uniform partitioning for `> 4096`-tap reverbs).
