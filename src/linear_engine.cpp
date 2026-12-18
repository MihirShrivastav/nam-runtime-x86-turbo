#include "linear_engine.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace namturbo
{
namespace
{
constexpr int kDirectThreshold = 512;
constexpr int kPartBlock = 256;
constexpr int kFftSize = kPartBlock * 2; // 512
constexpr int kFftLog2 = 9;
constexpr double kPi = 3.14159265358979323846;

inline float hsum256_ps(__m256 v) noexcept
{
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

// Dot product of two float arrays of length `len_pad8` (a multiple of 8).
inline float dot_avx2(const float* a, const float* b, int len_pad8) noexcept
{
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= len_pad8; i += 16)
  {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
  }
  for (; i + 8 <= len_pad8; i += 8)
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  return hsum256_ps(_mm256_add_ps(acc0, acc1));
}

// Iterative radix-2 complex FFT (N = 512) with precomputed bit-reversal and twiddle tables.
// Zero allocations during forward/inverse transforms.
struct Radix2Fft512
{
  int bitrev[kFftSize]{};
  float tw_re[kFftSize / 2]{};
  float tw_im[kFftSize / 2]{};

  Radix2Fft512() noexcept
  {
    for (int i = 0; i < kFftSize; ++i)
    {
      int x = i;
      int r = 0;
      for (int b = 0; b < kFftLog2; ++b)
      {
        r = (r << 1) | (x & 1);
        x >>= 1;
      }
      bitrev[i] = r;
    }
    for (int k = 0; k < kFftSize / 2; ++k)
    {
      const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(kFftSize);
      tw_re[k] = static_cast<float>(std::cos(ang));
      tw_im[k] = static_cast<float>(std::sin(ang));
    }
  }

  void transform(float* re, float* im, bool inverse) const noexcept
  {
    for (int i = 0; i < kFftSize; ++i)
    {
      const int j = bitrev[i];
      if (i < j)
      {
        std::swap(re[i], re[j]);
        std::swap(im[i], im[j]);
      }
    }

    const float sign = inverse ? -1.0f : 1.0f;
    for (int len = 2; len <= kFftSize; len <<= 1)
    {
      const int half = len >> 1;
      const int stride = kFftSize / len;
      for (int i = 0; i < kFftSize; i += len)
      {
        for (int j = 0; j < half; ++j)
        {
          const float wr = tw_re[j * stride];
          const float wi = sign * tw_im[j * stride];
          const int u = i + j;
          const int v = u + half;
          const float tr = wr * re[v] - wi * im[v];
          const float ti = wr * im[v] + wi * re[v];
          re[v] = re[u] - tr;
          im[v] = im[u] - ti;
          re[u] += tr;
          im[u] += ti;
        }
      }
    }

    if (inverse)
    {
      constexpr float inv_n = 1.0f / static_cast<float>(kFftSize);
      const __m256 scale = _mm256_set1_ps(inv_n);
      for (int i = 0; i < kFftSize; i += 8)
      {
        _mm256_storeu_ps(re + i, _mm256_mul_ps(_mm256_loadu_ps(re + i), scale));
        _mm256_storeu_ps(im + i, _mm256_mul_ps(_mm256_loadu_ps(im + i), scale));
      }
    }
  }
};

class LinearEngine final : public A2Engine
{
public:
  explicit LinearEngine(std::shared_ptr<const LinearWeights> weights)
    : weights_(std::move(weights))
  {
    if (!weights_ || weights_->receptive_field <= 0 ||
        static_cast<int>(weights_->impulse.size()) != weights_->receptive_field)
    {
      throw std::invalid_argument("LinearEngine: invalid weights");
    }

    bias_ = weights_->bias;
    const int L = weights_->receptive_field;
    use_fft_ = (L > kDirectThreshold);

    const int head_len = use_fft_ ? kPartBlock : L;
    head_len_ = head_len;
    head_pad8_ = ((head_len_ + 7) / 8) * 8;
    h_head_rev_.assign(static_cast<std::size_t>(head_pad8_), 0.0f);
    for (int i = 0; i < head_len_; ++i)
      h_head_rev_[static_cast<std::size_t>(i)] = weights_->impulse[static_cast<std::size_t>(head_len_ - 1 - i)];

    if (use_fft_)
    {
      const int tail_taps = L - kPartBlock;
      num_parts_ = (tail_taps + kPartBlock - 1) / kPartBlock;
      part_re_.resize(static_cast<std::size_t>(num_parts_) * kFftSize, 0.0f);
      part_im_.resize(static_cast<std::size_t>(num_parts_) * kFftSize, 0.0f);

      float tmp_re[kFftSize];
      float tmp_im[kFftSize];
      for (int p = 0; p < num_parts_; ++p)
      {
        std::memset(tmp_re, 0, sizeof(tmp_re));
        std::memset(tmp_im, 0, sizeof(tmp_im));
        const int start = (p + 1) * kPartBlock;
        const int count = std::min(kPartBlock, L - start);
        for (int i = 0; i < count; ++i)
          tmp_re[i] = weights_->impulse[static_cast<std::size_t>(start + i)];
        fft_.transform(tmp_re, tmp_im, false);
        std::memcpy(part_re_.data() + static_cast<std::size_t>(p) * kFftSize, tmp_re, sizeof(tmp_re));
        std::memcpy(part_im_.data() + static_cast<std::size_t>(p) * kFftSize, tmp_im, sizeof(tmp_im));
      }
    }
  }

  void reset(int max_block) override
  {
    reset(max_block, true);
  }

  void reset(int max_block, bool /*prewarm*/) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("LinearEngine: max_block out of range");
    max_block_ = max_block;

    // Sliding history buffer for direct head FIR: [0 .. head_len_-2] history + [head_len_-1 .. head_len_-1+max_block-1] input
    // + trailing pad for safe 8-wide AVX2 loads.
    hist_buf_.assign(static_cast<std::size_t>(head_pad8_ + max_block_ + 16), 0.0f);

    if (use_fft_)
    {
      fdl_re_.assign(static_cast<std::size_t>(num_parts_) * kFftSize, 0.0f);
      fdl_im_.assign(static_cast<std::size_t>(num_parts_) * kFftSize, 0.0f);
      prev_block_.assign(kPartBlock, 0.0f);
      cur_block_.assign(kPartBlock, 0.0f);
      tail_out_.assign(kPartBlock, 0.0f);
      fdl_head_ = 0;
      block_pos_ = 0;
    }
    ready_ = true;
  }

  void process(const float* in, float* out, int n) override
  {
    if (!ready_ || !in || !out || n < 1 || n > max_block_)
      throw std::invalid_argument("LinearEngine: invalid process call");

    const int hist_len = head_len_ - 1;
    std::memcpy(hist_buf_.data() + hist_len, in, static_cast<std::size_t>(n) * sizeof(float));

    const float* h_ptr = h_head_rev_.data();
    const float* x_base = hist_buf_.data();

    if (!use_fft_)
    {
      for (int i = 0; i < n; ++i)
        out[i] = bias_ + dot_avx2(h_ptr, x_base + i, head_pad8_);
    }
    else
    {
      for (int i = 0; i < n; ++i)
      {
        const float x_cur = x_base[hist_len + i];
        const float y_head = dot_avx2(h_ptr, x_base + i, head_pad8_);
        out[i] = bias_ + y_head + tail_out_[static_cast<std::size_t>(block_pos_)];

        cur_block_[static_cast<std::size_t>(block_pos_)] = x_cur;
        ++block_pos_;
        if (block_pos_ == kPartBlock)
        {
          advance_fft_block();
          block_pos_ = 0;
        }
      }
    }

    if (hist_len > 0)
      std::memmove(hist_buf_.data(), hist_buf_.data() + n, static_cast<std::size_t>(hist_len) * sizeof(float));
  }

  int prewarm_samples() const override
  {
    return std::max(0, weights_->receptive_field - 1);
  }

private:
  void advance_fft_block() noexcept
  {
    // Build 512-sample overlap-save input frame: [prev_block_, cur_block_].
    float frame_re[kFftSize];
    float frame_im[kFftSize];
    std::memcpy(frame_re, prev_block_.data(), kPartBlock * sizeof(float));
    std::memcpy(frame_re + kPartBlock, cur_block_.data(), kPartBlock * sizeof(float));
    std::memset(frame_im, 0, sizeof(frame_im));

    fft_.transform(frame_re, frame_im, false);

    // Push spectrum into frequency-domain delay line.
    const std::size_t head_off = static_cast<std::size_t>(fdl_head_) * kFftSize;
    std::memcpy(fdl_re_.data() + head_off, frame_re, sizeof(frame_re));
    std::memcpy(fdl_im_.data() + head_off, frame_im, sizeof(frame_im));

    // Accumulate complex spectra across all tail partitions using AVX2/FMA.
    float acc_re[kFftSize];
    float acc_im[kFftSize];
    std::memset(acc_re, 0, sizeof(acc_re));
    std::memset(acc_im, 0, sizeof(acc_im));

    for (int p = 0; p < num_parts_; ++p)
    {
      int fdl_idx = fdl_head_ - p;
      if (fdl_idx < 0)
        fdl_idx += num_parts_;
      const float* xr = fdl_re_.data() + static_cast<std::size_t>(fdl_idx) * kFftSize;
      const float* xi = fdl_im_.data() + static_cast<std::size_t>(fdl_idx) * kFftSize;
      const float* hr = part_re_.data() + static_cast<std::size_t>(p) * kFftSize;
      const float* hi = part_im_.data() + static_cast<std::size_t>(p) * kFftSize;

      for (int k = 0; k < kFftSize; k += 8)
      {
        const __m256 vxr = _mm256_loadu_ps(xr + k);
        const __m256 vxi = _mm256_loadu_ps(xi + k);
        const __m256 vhr = _mm256_loadu_ps(hr + k);
        const __m256 vhi = _mm256_loadu_ps(hi + k);
        __m256 ar = _mm256_loadu_ps(acc_re + k);
        __m256 ai = _mm256_loadu_ps(acc_im + k);

        ar = _mm256_fmadd_ps(vxr, vhr, ar);
        ar = _mm256_fnmadd_ps(vxi, vhi, ar);
        ai = _mm256_fmadd_ps(vxr, vhi, ai);
        ai = _mm256_fmadd_ps(vxi, vhr, ai);

        _mm256_storeu_ps(acc_re + k, ar);
        _mm256_storeu_ps(acc_im + k, ai);
      }
    }

    fft_.transform(acc_re, acc_im, true);
    // Overlap-save: valid linear convolution output for the upcoming B samples is the second half [B .. 2B-1].
    std::memcpy(tail_out_.data(), acc_re + kPartBlock, kPartBlock * sizeof(float));

    std::memcpy(prev_block_.data(), cur_block_.data(), kPartBlock * sizeof(float));
    ++fdl_head_;
    if (fdl_head_ == num_parts_)
      fdl_head_ = 0;
  }

  std::shared_ptr<const LinearWeights> weights_;
  float bias_ = 0.0f;
  bool use_fft_ = false;
  int head_len_ = 1;
  int head_pad8_ = 8;
  std::vector<float> h_head_rev_;
  std::vector<float> hist_buf_;

  Radix2Fft512 fft_;
  int num_parts_ = 0;
  std::vector<float> part_re_, part_im_;
  std::vector<float> fdl_re_, fdl_im_;
  std::vector<float> prev_block_, cur_block_, tail_out_;
  int fdl_head_ = 0;
  int block_pos_ = 0;

  int max_block_ = 0;
  bool ready_ = false;
};
} // namespace

std::unique_ptr<A2Engine> make_linear_engine(std::shared_ptr<const LinearWeights> weights)
{
  return std::make_unique<LinearEngine>(std::move(weights));
}
} // namespace namturbo
