#include "linear_engine.h"
#include "engine_util.h"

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

struct PreparedKernel
{
  std::vector<float> h_head_rev;
  std::vector<float> part_re;
  std::vector<float> part_im;
};

struct PathState
{
  std::vector<float> hist_buf;
  std::vector<float> fdl_re, fdl_im;
  std::vector<float> prev_block, cur_block, tail_out;
  int fdl_head = 0;
  int block_pos = 0;

  void reset(int head_pad8, int max_block, bool use_fft, int num_parts)
  {
    hist_buf.assign(static_cast<std::size_t>(head_pad8 + max_block + 16), 0.0f);
    if (use_fft)
    {
      fdl_re.assign(static_cast<std::size_t>(num_parts) * kFftSize, 0.0f);
      fdl_im.assign(static_cast<std::size_t>(num_parts) * kFftSize, 0.0f);
      prev_block.assign(kPartBlock, 0.0f);
      cur_block.assign(kPartBlock, 0.0f);
      tail_out.assign(kPartBlock, 0.0f);
      fdl_head = 0;
      block_pos = 0;
    }
  }
};

class LinearEngine final : public A2Engine
{
public:
  explicit LinearEngine(std::shared_ptr<const LinearWeights> weights)
    : weights_(std::move(weights))
  {
    if (!weights_ || weights_->receptive_field <= 0)
      throw std::invalid_argument("LinearEngine: invalid weights");

    in_ch_ = weights_->in_channels;
    out_ch_ = weights_->out_channels;
    if (in_ch_ < 1 || in_ch_ > kMaxIoChannels || out_ch_ < 1 || out_ch_ > kMaxIoChannels)
      throw std::invalid_argument("LinearEngine: channel count out of range");
    if (in_ch_ != out_ch_ && in_ch_ != 1 && out_ch_ != 1)
      throw std::invalid_argument("LinearEngine: unsupported channel shape");

    const int expected_kernels = (in_ch_ == out_ch_) ? 1 : std::max(in_ch_, out_ch_);
    const int expected_biases = (in_ch_ == out_ch_) ? 1 : out_ch_;
    if (static_cast<int>(weights_->impulses.size()) != expected_kernels ||
        static_cast<int>(weights_->biases.size()) != expected_biases)
    {
      throw std::invalid_argument("LinearEngine: kernel/bias count mismatch");
    }

    const int L = weights_->receptive_field;
    use_fft_ = (L > kDirectThreshold);
    head_len_ = use_fft_ ? kPartBlock : L;
    head_pad8_ = ((head_len_ + 7) / 8) * 8;
    num_parts_ = use_fft_ ? ((L - kPartBlock + kPartBlock - 1) / kPartBlock) : 0;

    kernels_.resize(static_cast<std::size_t>(expected_kernels));
    float tmp_re[kFftSize];
    float tmp_im[kFftSize];

    for (int k = 0; k < expected_kernels; ++k)
    {
      const auto& imp = weights_->impulses[static_cast<std::size_t>(k)];
      if (static_cast<int>(imp.size()) != L)
        throw std::invalid_argument("LinearEngine: impulse length mismatch");

      PreparedKernel& pk = kernels_[static_cast<std::size_t>(k)];
      pk.h_head_rev.assign(static_cast<std::size_t>(head_pad8_), 0.0f);
      for (int i = 0; i < head_len_; ++i)
        pk.h_head_rev[static_cast<std::size_t>(i)] = imp[static_cast<std::size_t>(head_len_ - 1 - i)];

      if (use_fft_)
      {
        pk.part_re.resize(static_cast<std::size_t>(num_parts_) * kFftSize, 0.0f);
        pk.part_im.resize(static_cast<std::size_t>(num_parts_) * kFftSize, 0.0f);
        for (int p = 0; p < num_parts_; ++p)
        {
          std::memset(tmp_re, 0, sizeof(tmp_re));
          std::memset(tmp_im, 0, sizeof(tmp_im));
          const int start = (p + 1) * kPartBlock;
          const int count = std::min(kPartBlock, L - start);
          for (int i = 0; i < count; ++i)
            tmp_re[i] = imp[static_cast<std::size_t>(start + i)];
          fft_.transform(tmp_re, tmp_im, false);
          std::memcpy(pk.part_re.data() + static_cast<std::size_t>(p) * kFftSize, tmp_re, sizeof(tmp_re));
          std::memcpy(pk.part_im.data() + static_cast<std::size_t>(p) * kFftSize, tmp_im, sizeof(tmp_im));
        }
      }
    }

    const int num_paths = std::max(in_ch_, out_ch_);
    paths_.resize(static_cast<std::size_t>(num_paths));
  }

  int in_channels() const override { return in_ch_; }
  int out_channels() const override { return out_ch_; }

  void reset(int max_block) override
  {
    reset(max_block, true);
  }

  void reset(int max_block, bool /*prewarm*/) override
  {
    if (max_block < 1 || max_block > kMaxEngineBlock)
      throw std::invalid_argument("LinearEngine: max_block out of range");
    max_block_ = max_block;
    for (auto& path : paths_)
      path.reset(head_pad8_, max_block_, use_fft_, num_parts_);
    if (in_ch_ != out_ch_)
      scratch_.assign(static_cast<std::size_t>(max_block_), 0.0f);
    ready_ = true;
  }

  void process(const float* in, float* out, int n) override
  {
    if (in_ch_ != 1 || out_ch_ != 1)
      throw std::invalid_argument("LinearEngine: mono process() requires a 1->1 model");
    const float* in_ptrs[kMaxIoChannels] = {in};
    float* out_ptrs[kMaxIoChannels] = {out};
    process_multi(in_ptrs, out_ptrs, n);
  }

  void process_multi(const float* const* in, float* const* out, int n) override
  {
    if (!ready_ || !in || !out || n < 1 || n > max_block_)
      throw std::invalid_argument("LinearEngine: invalid process call");
    engine_util::ScopedNoDenormals no_denormals;

    if (in_ch_ == out_ch_)
    {
      // Equal-channel: shared kernel[0] and bias[0] across all channels.
      const float bias = weights_->biases[0];
      for (int c = 0; c < in_ch_; ++c)
        run_path(paths_[static_cast<std::size_t>(c)], kernels_[0], in[c], out[c], n, bias, false);
    }
    else if (in_ch_ == 1)
    {
      // One-to-many (e.g. mono -> stereo): copy in[0] to scratch_ first so in[0] == out[0] is safe.
      std::memcpy(scratch_.data(), in[0], static_cast<std::size_t>(n) * sizeof(float));
      for (int oc = 0; oc < out_ch_; ++oc)
        run_path(paths_[static_cast<std::size_t>(oc)], kernels_[static_cast<std::size_t>(oc)],
                 scratch_.data(), out[oc], n, weights_->biases[static_cast<std::size_t>(oc)], false);
    }
    else
    {
      // Many-to-one (e.g. stereo -> mono): accumulate into scratch_ first for aliasing safety.
      const float bias = weights_->biases[0];
      run_path(paths_[0], kernels_[0], in[0], scratch_.data(), n, bias, false);
      for (int ic = 1; ic < in_ch_; ++ic)
        run_path(paths_[static_cast<std::size_t>(ic)], kernels_[static_cast<std::size_t>(ic)],
                 in[ic], scratch_.data(), n, 0.0f, true);
      std::memcpy(out[0], scratch_.data(), static_cast<std::size_t>(n) * sizeof(float));
    }
  }

  int prewarm_samples() const override
  {
    return std::max(0, weights_->receptive_field - 1);
  }

private:
  void run_path(PathState& st, const PreparedKernel& pk, const float* in, float* out, int n, float bias, bool accumulate) noexcept
  {
    const int hist_len = head_len_ - 1;
    std::memcpy(st.hist_buf.data() + hist_len, in, static_cast<std::size_t>(n) * sizeof(float));

    const float* h_ptr = pk.h_head_rev.data();
    const float* x_base = st.hist_buf.data();

    if (!use_fft_)
    {
      if (accumulate)
      {
        for (int i = 0; i < n; ++i)
          out[i] += bias + dot_avx2(h_ptr, x_base + i, head_pad8_);
      }
      else
      {
        for (int i = 0; i < n; ++i)
          out[i] = bias + dot_avx2(h_ptr, x_base + i, head_pad8_);
      }
    }
    else
    {
      for (int i = 0; i < n; ++i)
      {
        const float x_cur = x_base[hist_len + i];
        const float y = bias + dot_avx2(h_ptr, x_base + i, head_pad8_) + st.tail_out[static_cast<std::size_t>(st.block_pos)];
        if (accumulate)
          out[i] += y;
        else
          out[i] = y;

        st.cur_block[static_cast<std::size_t>(st.block_pos)] = x_cur;
        ++st.block_pos;
        if (st.block_pos == kPartBlock)
        {
          advance_fft_block(st, pk);
          st.block_pos = 0;
        }
      }
    }

    if (hist_len > 0)
      std::memmove(st.hist_buf.data(), st.hist_buf.data() + n, static_cast<std::size_t>(hist_len) * sizeof(float));
  }

  void advance_fft_block(PathState& st, const PreparedKernel& pk) noexcept
  {
    float frame_re[kFftSize];
    float frame_im[kFftSize];
    std::memcpy(frame_re, st.prev_block.data(), kPartBlock * sizeof(float));
    std::memcpy(frame_re + kPartBlock, st.cur_block.data(), kPartBlock * sizeof(float));
    std::memset(frame_im, 0, sizeof(frame_im));

    fft_.transform(frame_re, frame_im, false);

    const std::size_t head_off = static_cast<std::size_t>(st.fdl_head) * kFftSize;
    std::memcpy(st.fdl_re.data() + head_off, frame_re, sizeof(frame_re));
    std::memcpy(st.fdl_im.data() + head_off, frame_im, sizeof(frame_im));

    float acc_re[kFftSize];
    float acc_im[kFftSize];
    std::memset(acc_re, 0, sizeof(acc_re));
    std::memset(acc_im, 0, sizeof(acc_im));

    for (int p = 0; p < num_parts_; ++p)
    {
      int fdl_idx = st.fdl_head - p;
      if (fdl_idx < 0)
        fdl_idx += num_parts_;
      const float* xr = st.fdl_re.data() + static_cast<std::size_t>(fdl_idx) * kFftSize;
      const float* xi = st.fdl_im.data() + static_cast<std::size_t>(fdl_idx) * kFftSize;
      const float* hr = pk.part_re.data() + static_cast<std::size_t>(p) * kFftSize;
      const float* hi = pk.part_im.data() + static_cast<std::size_t>(p) * kFftSize;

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
    std::memcpy(st.tail_out.data(), acc_re + kPartBlock, kPartBlock * sizeof(float));

    std::memcpy(st.prev_block.data(), st.cur_block.data(), kPartBlock * sizeof(float));
    ++st.fdl_head;
    if (st.fdl_head == num_parts_)
      st.fdl_head = 0;
  }

  std::shared_ptr<const LinearWeights> weights_;
  int in_ch_ = 1;
  int out_ch_ = 1;
  bool use_fft_ = false;
  int head_len_ = 1;
  int head_pad8_ = 8;
  int num_parts_ = 0;

  Radix2Fft512 fft_;
  std::vector<PreparedKernel> kernels_;
  std::vector<PathState> paths_;
  std::vector<float> scratch_;

  int max_block_ = 0;
  bool ready_ = false;
};
} // namespace

std::unique_ptr<A2Engine> make_linear_engine(std::shared_ptr<const LinearWeights> weights)
{
  return std::make_unique<LinearEngine>(std::move(weights));
}
} // namespace namturbo
