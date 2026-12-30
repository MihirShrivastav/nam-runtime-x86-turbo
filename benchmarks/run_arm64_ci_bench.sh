#!/usr/bin/env bash
set -euo pipefail

LABEL="$1"
SLUG="$2"
RUNS="$3"
DURATION="$4"
COMPARE_BASE="${5:-}"
HEAD_LABEL="${6:-head}"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNAMTURBO_BASELINE=ON -DNAMTURBO_WERROR=ON
cmake --build build --target nam_bench precision_probe two_instance --parallel

mkdir -p bench-results
./build/precision_probe tests/data/a2-example.nam 1.0 | tee "bench-results/precision_full_${SLUG}.log"
./build/precision_probe tests/data/a2-example.nam 0.0 | tee "bench-results/precision_lite_${SLUG}.log"

./build/nam_bench --model tests/data/a2-example.nam --buffers 32,64,128,256 --runs "$RUNS" --seconds "$DURATION" \
  | tee "bench-results/nam_bench_a2-example_${SLUG}.md"
./build/nam_bench --model tests/data/test-amp-and-cab.nam --buffers 32,64,128,256 --runs "$RUNS" --seconds "$DURATION" \
  | tee "bench-results/nam_bench_amp-and-cab_${SLUG}.md"

if [ -n "$COMPARE_BASE" ]; then
  HEAD_SHA=$(git rev-parse HEAD)
  BASE_SHA=""
  # Try fetching as a branch/tag ref first (fast path on shallow clones).
  if git fetch --depth=1 origin "$COMPARE_BASE" 2>/dev/null; then
    BASE_SHA=$(git rev-parse --verify "FETCH_HEAD^{commit}" 2>/dev/null || echo "")
  fi
  # Fall back for raw short/full commit SHAs by checking locally or deepening history.
  if [ -z "$BASE_SHA" ]; then
    BASE_SHA=$(git rev-parse --verify "${COMPARE_BASE}^{commit}" 2>/dev/null || echo "")
  fi
  if [ -z "$BASE_SHA" ]; then
    git fetch --unshallow origin 2>/dev/null || git fetch origin --depth=200 2>/dev/null || true
    BASE_SHA=$(git rev-parse --verify "origin/${COMPARE_BASE}^{commit}" 2>/dev/null || git rev-parse --verify "${COMPARE_BASE}^{commit}" 2>/dev/null || echo "")
  fi
  if [ -n "$BASE_SHA" ] && [ "$BASE_SHA" != "$HEAD_SHA" ]; then
    git worktree remove --force base-src 2>/dev/null || rm -rf base-src
    git worktree add --detach base-src "$BASE_SHA"
    rm -rf base-src/external/NeuralAmpModelerCore
    ln -s "$PWD/external/NeuralAmpModelerCore" base-src/external/NeuralAmpModelerCore
    cmake -S base-src -B base-build -DCMAKE_BUILD_TYPE=Release -DNAMTURBO_BASELINE=ON -DNAMTURBO_WERROR=ON
    cmake --build base-build --target nam_bench --parallel
    python3 benchmarks/ab_compare.py \
      --base-bin ./base-build/nam_bench \
      --head-bin ./build/nam_bench \
      --model tests/data/a2-example.nam \
      --buffers 32,64,128,256 \
      --rounds "$RUNS" \
      --seconds "$DURATION" \
      --base-label "$COMPARE_BASE" \
      --head-label "$HEAD_LABEL" | tee "bench-results/ab_a2-example_${SLUG}.md"
    python3 benchmarks/ab_compare.py \
      --base-bin ./base-build/nam_bench \
      --head-bin ./build/nam_bench \
      --model tests/data/test-amp-and-cab.nam \
      --buffers 32,64,128,256 \
      --rounds "$RUNS" \
      --seconds "$DURATION" \
      --base-label "$COMPARE_BASE" \
      --head-label "$HEAD_LABEL" | tee "bench-results/ab_amp-and-cab_${SLUG}.md"
    python3 benchmarks/ab_compare.py \
      --base-bin ./base-build/nam_bench \
      --head-bin ./build/nam_bench \
      --model tests/data/a2-example.nam \
      --buffers 64 \
      --oversampling 4 \
      --rounds "$RUNS" \
      --seconds "$DURATION" \
      --base-label "$COMPARE_BASE" \
      --head-label "$HEAD_LABEL" | tee "bench-results/ab_os4_${SLUG}.md"
  else
    echo "Skipping A/B (base ref '$COMPARE_BASE' matches HEAD $HEAD_SHA)."
  fi
fi

if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "## ${LABEL}"
    echo ""
    if [ -f "bench-results/ab_a2-example_${SLUG}.md" ]; then
      echo "### Interleaved A/B vs ${COMPARE_BASE} (a2-example.nam)"
      cat "bench-results/ab_a2-example_${SLUG}.md"
      echo ""
      echo "### Interleaved A/B vs ${COMPARE_BASE} (test-amp-and-cab.nam)"
      cat "bench-results/ab_amp-and-cab_${SLUG}.md"
      echo ""
      echo "### Interleaved A/B vs ${COMPARE_BASE} (4x oversampling, buf 64)"
      cat "bench-results/ab_os4_${SLUG}.md"
      echo ""
    fi
    echo "### a2-example.nam (vs NAM Core)"
    cat "bench-results/nam_bench_a2-example_${SLUG}.md"
    echo ""
    echo "### test-amp-and-cab.nam (vs NAM Core)"
    cat "bench-results/nam_bench_amp-and-cab_${SLUG}.md"
  } >> "$GITHUB_STEP_SUMMARY"
fi
