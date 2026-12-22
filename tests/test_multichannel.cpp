#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <json.hpp>
#include <string>
#include <vector>

#include "a2_dispatch.h"
#include "a2_ref.h"
#include "a2_weights.h"
#include "namturbo/namturbo.h"

using json = nlohmann::json;

namespace
{
int g_failures = 0;

void check(bool cond, const char* expr, int line)
{
  if (!cond)
  {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    ++g_failures;
  }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<float> make_signal(int n, float freq = 0.037f, float phase = 0.0f)
{
  std::vector<float> x(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i)
    x[static_cast<std::size_t>(i)] = 0.35f * std::sin(freq * float(i) + phase) + 0.12f * std::cos(0.113f * float(i) - phase);
  return x;
}

std::vector<float> make_ir(int len, float decay, float freq)
{
  std::vector<float> h(static_cast<std::size_t>(len));
  for (int i = 0; i < len; ++i)
    h[static_cast<std::size_t>(i)] = std::exp(-decay * float(i)) * std::cos(freq * float(i)) * 0.12f;
  return h;
}

std::vector<float> ref_fir(const std::vector<float>& x, const std::vector<float>& h, float bias)
{
  const int n = static_cast<int>(x.size());
  const int L = static_cast<int>(h.size());
  std::vector<float> y(static_cast<std::size_t>(n), 0.0f);
  for (int i = 0; i < n; ++i)
  {
    double acc = bias;
    const int kmax = std::min(L, i + 1);
    for (int k = 0; k < kmax; ++k)
      acc += static_cast<double>(h[static_cast<std::size_t>(k)]) * static_cast<double>(x[static_cast<std::size_t>(i - k)]);
    y[static_cast<std::size_t>(i)] = static_cast<float>(acc);
  }
  return y;
}

json make_linear_json(int in_ch, int out_ch, const std::vector<std::vector<float>>& impulses, const std::vector<float>& biases, bool has_bias, double sr = 48000.0)
{
  std::vector<float> weights;
  for (const auto& imp : impulses)
    weights.insert(weights.end(), imp.begin(), imp.end());
  if (has_bias)
    weights.insert(weights.end(), biases.begin(), biases.end());
  return json{
    {"version", "0.6.0"},
    {"architecture", "Linear"},
    {"sample_rate", sr},
    {"config", {
      {"receptive_field", static_cast<int>(impulses[0].size())},
      {"bias", has_bias},
      {"in_channels", in_ch},
      {"out_channels", out_ch}
    }},
    {"weights", weights}
  };
}

json make_a2_json(int C, int in_ch, int out_ch, uint32_t seed, double sr = 48000.0)
{
  auto next_w = [&seed]() -> float {
    seed = seed * 1664525u + 1013904223u;
    const float u = static_cast<float>(seed & 0xFFFFu) / 65535.0f;
    return (u * 2.0f - 1.0f) * 0.04f;
  };

  json ks = json::array();
  json ds = json::array();
  json acts = json::array();
  for (int i = 0; i < namturbo::kLayers; ++i)
  {
    ks.push_back(namturbo::kKernelSizes[static_cast<std::size_t>(i)]);
    ds.push_back(namturbo::kDilations[static_cast<std::size_t>(i)]);
    acts.push_back(json{{"type", "LeakyReLU"}, {"negative_slope", 0.01}});
  }

  std::vector<float> weights;
  // rechannel: C * in_ch
  for (int i = 0; i < C * in_ch; ++i)
    weights.push_back(next_w());
  for (int l = 0; l < namturbo::kLayers; ++l)
  {
    const int k = namturbo::kKernelSizes[static_cast<std::size_t>(l)];
    for (int i = 0; i < k * C * C; ++i) weights.push_back(next_w()); // conv
    for (int i = 0; i < C; ++i) weights.push_back(next_w() * 0.2f);  // conv_b
    for (int i = 0; i < C * in_ch; ++i) weights.push_back(next_w()); // mixin
    for (int i = 0; i < C * C; ++i) weights.push_back(next_w());     // l1x1
    for (int i = 0; i < C; ++i) weights.push_back(next_w() * 0.2f);  // l1x1_b
  }
  for (int i = 0; i < out_ch * C * namturbo::kHeadK; ++i) weights.push_back(next_w()); // head_w
  for (int i = 0; i < out_ch; ++i) weights.push_back(next_w() * 0.5f);                 // head_b
  weights.push_back(0.5f);                                                             // head_scale

  return json{
    {"version", "0.6.0"},
    {"architecture", "WaveNet"},
    {"sample_rate", sr},
    {"config", {
      {"head_scale", 0.5},
      {"layers", json::array({
        json{
          {"input_size", in_ch},
          {"condition_size", in_ch},
          {"channels", C},
          {"bottleneck", C},
          {"kernel_sizes", ks},
          {"dilations", ds},
          {"activation", acts},
          {"layer1x1", {{"active", true}, {"groups", 1}}},
          {"head", {{"out_channels", out_ch}, {"kernel_size", namturbo::kHeadK}, {"bias", true}}}
        }
      })}
    }},
    {"weights", weights}
  };
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b)
{
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

void test_linear_multichannel_case(int taps)
{
  const int N = 3000;
  const std::vector<float> x0 = make_signal(N, 0.037f, 0.1f);
  const std::vector<float> x1 = make_signal(N, 0.061f, 1.3f);
  const std::vector<float> h0 = make_ir(taps, 0.008f, 0.19f);
  const std::vector<float> h1 = make_ir(taps, 0.006f, 0.31f);
  const int blocks[] = {1, 7, 64, 256, 333, 512};

  // 1 -> 2 (mono to stereo)
  {
    const std::string text = make_linear_json(1, 2, {h0, h1}, {0.03f, -0.05f}, true).dump();
    auto model = namturbo::Model::load(text.data(), text.size());
    CHECK(model->info().in_channels == 1);
    CHECK(model->info().out_channels == 2);

    namturbo::Processor proc(model);
    namturbo::ProcessorConfig cfg;
    cfg.sample_rate = 48000.0;
    cfg.max_block = 512;
    proc.prepare(cfg);

    // Test with in-place aliasing on channel 0 (out0 == in0)
    std::vector<float> y0 = x0;
    std::vector<float> y1(static_cast<std::size_t>(N), 0.0f);
    int pos = 0, bi = 0;
    while (pos < N)
    {
      const int k = std::min(N - pos, blocks[bi++ % 6]);
      const float* in_ptrs[1] = {y0.data() + pos};
      float* out_ptrs[2] = {y0.data() + pos, y1.data() + pos};
      proc.process_multi(in_ptrs, out_ptrs, k);
      pos += k;
    }

    const auto ref0 = ref_fir(x0, h0, 0.03f);
    const auto ref1 = ref_fir(x0, h1, -0.05f);
    CHECK(max_diff(y0, ref0) < 1e-4f);
    CHECK(max_diff(y1, ref1) < 1e-4f);
  }

  // 2 -> 2 (stereo to stereo, shared kernel + bias)
  {
    const std::string text = make_linear_json(2, 2, {h0}, {0.02f}, true).dump();
    auto model = namturbo::Model::load(text.data(), text.size());
    CHECK(model->info().in_channels == 2);
    CHECK(model->info().out_channels == 2);

    namturbo::Processor proc(model);
    namturbo::ProcessorConfig cfg;
    cfg.sample_rate = 48000.0;
    cfg.max_block = 512;
    proc.prepare(cfg);

    std::vector<float> y0(static_cast<std::size_t>(N), 0.0f), y1(static_cast<std::size_t>(N), 0.0f);
    int pos = 0, bi = 0;
    while (pos < N)
    {
      const int k = std::min(N - pos, blocks[bi++ % 6]);
      const float* in_ptrs[2] = {x0.data() + pos, x1.data() + pos};
      float* out_ptrs[2] = {y0.data() + pos, y1.data() + pos};
      proc.process_multi(in_ptrs, out_ptrs, k);
      pos += k;
    }

    CHECK(max_diff(y0, ref_fir(x0, h0, 0.02f)) < 1e-4f);
    CHECK(max_diff(y1, ref_fir(x1, h0, 0.02f)) < 1e-4f);
  }

  // 2 -> 1 (stereo to mono, summed)
  {
    const std::string text = make_linear_json(2, 1, {h0, h1}, {-0.04f}, true).dump();
    auto model = namturbo::Model::load(text.data(), text.size());
    CHECK(model->info().in_channels == 2);
    CHECK(model->info().out_channels == 1);

    namturbo::Processor proc(model);
    namturbo::ProcessorConfig cfg;
    cfg.sample_rate = 48000.0;
    cfg.max_block = 512;
    proc.prepare(cfg);

    std::vector<float> y0(static_cast<std::size_t>(N), 0.0f);
    int pos = 0, bi = 0;
    while (pos < N)
    {
      const int k = std::min(N - pos, blocks[bi++ % 6]);
      const float* in_ptrs[2] = {x0.data() + pos, x1.data() + pos};
      float* out_ptrs[1] = {y0.data() + pos};
      proc.process_multi(in_ptrs, out_ptrs, k);
      pos += k;
    }

    const auto r0 = ref_fir(x0, h0, -0.04f);
    const auto r1 = ref_fir(x1, h1, 0.0f);
    std::vector<float> ref(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i)
      ref[static_cast<std::size_t>(i)] = r0[static_cast<std::size_t>(i)] + r1[static_cast<std::size_t>(i)];
    CHECK(max_diff(y0, ref) < 1e-4f);
  }
}

void test_a2_multichannel_parity(int C, int in_ch, int out_ch, uint32_t seed)
{
  const std::string text = make_a2_json(C, in_ch, out_ch, seed).dump();
  const namturbo::A2File parsed = namturbo::parse_a2_file(text.data(), text.size());
  const namturbo::A2Weights& w = (C == 8) ? *parsed.full : *parsed.lite;
  CHECK(w.in_channels == in_ch);
  CHECK(w.out_channels == out_ch);

  auto ref = namturbo::make_a2_ref(w);
  auto avx = (C == 8) ? namturbo::make_a2_simd(w) : namturbo::make_a2_lite_simd(w);
  ref->reset(256);
  avx->reset(256);

  const int N = 1024;
  std::vector<std::vector<float>> xs(static_cast<std::size_t>(in_ch));
  for (int ic = 0; ic < in_ch; ++ic)
    xs[static_cast<std::size_t>(ic)] = make_signal(N, 0.041f + 0.017f * float(ic), 0.5f * float(ic));

  std::vector<std::vector<float>> y_ref(static_cast<std::size_t>(out_ch), std::vector<float>(static_cast<std::size_t>(N), 0.0f));
  std::vector<std::vector<float>> y_avx(static_cast<std::size_t>(out_ch), std::vector<float>(static_cast<std::size_t>(N), 0.0f));

  const int blocks[] = {1, 13, 64, 127, 256};
  int pos = 0, bi = 0;
  while (pos < N)
  {
    const int k = std::min(N - pos, blocks[bi++ % 5]);
    const float* in_ptrs[namturbo::kMaxIoChannels] = {};
    float* ref_ptrs[namturbo::kMaxIoChannels] = {};
    float* avx_ptrs[namturbo::kMaxIoChannels] = {};
    for (int ic = 0; ic < in_ch; ++ic)
      in_ptrs[ic] = xs[static_cast<std::size_t>(ic)].data() + pos;
    for (int oc = 0; oc < out_ch; ++oc)
    {
      ref_ptrs[oc] = y_ref[static_cast<std::size_t>(oc)].data() + pos;
      avx_ptrs[oc] = y_avx[static_cast<std::size_t>(oc)].data() + pos;
    }
    ref->process_multi(in_ptrs, ref_ptrs, k);
    avx->process_multi(in_ptrs, avx_ptrs, k);
    pos += k;
  }

  for (int oc = 0; oc < out_ch; ++oc)
    CHECK(max_diff(y_ref[static_cast<std::size_t>(oc)], y_avx[static_cast<std::size_t>(oc)]) < 1e-4f);
}

void test_sequential_multichannel_and_processor()
{
  // Sequential: Mono A2 (1->1) -> Stereo Linear Cab (1->2)
  const json amp = make_a2_json(8, 1, 1, 42u);
  const auto ir_l = make_ir(1024, 0.007f, 0.17f);
  const auto ir_r = make_ir(1024, 0.005f, 0.29f);
  const json cab = make_linear_json(1, 2, {ir_l, ir_r}, {0.01f, -0.01f}, true);
  const json seq = {
    {"version", "0.6.0"},
    {"architecture", "Sequential"},
    {"sample_rate", 48000.0},
    {"config", {{"models", json::array({amp, cab})}}},
    {"weights", json::array()}
  };

  const std::string seq_s = seq.dump();
  const std::string amp_s = amp.dump();
  const std::string cab_s = cab.dump();
  auto m_seq = namturbo::Model::load(seq_s.data(), seq_s.size());
  auto m_amp = namturbo::Model::load(amp_s.data(), amp_s.size());
  auto m_cab = namturbo::Model::load(cab_s.data(), cab_s.size());

  CHECK(m_seq->info().in_channels == 1);
  CHECK(m_seq->info().out_channels == 2);

  namturbo::Processor p_seq(m_seq), p_amp(m_amp), p_cab(m_cab);
  namturbo::ProcessorConfig cfg;
  cfg.sample_rate = 48000.0;
  cfg.max_block = 256;
  p_seq.prepare(cfg);
  p_amp.prepare(cfg);
  p_cab.prepare(cfg);

  const int N = 1500;
  const auto x = make_signal(N);
  std::vector<float> y_seq_l(static_cast<std::size_t>(N)), y_seq_r(static_cast<std::size_t>(N));
  std::vector<float> mid(static_cast<std::size_t>(N)), y_ref_l(static_cast<std::size_t>(N)), y_ref_r(static_cast<std::size_t>(N));

  const float* in1[1] = {x.data()};
  float* out2_seq[2] = {y_seq_l.data(), y_seq_r.data()};
  p_seq.process_multi(in1, out2_seq, N);

  // Prewarm standalone p_cab with p_amp's zero-input DC output to match Sequential's chain prewarm.
  {
    std::vector<float> zeros(1024, 0.0f), dc(1024, 0.0f), sink_l(1024, 0.0f), sink_r(1024, 0.0f);
    p_amp.process(zeros.data(), dc.data(), 1024);
    const float* dc1[1] = {dc.data()};
    float* sink2[2] = {sink_l.data(), sink_r.data()};
    p_cab.process_multi(dc1, sink2, 1024);
  }
  p_amp.process(x.data(), mid.data(), N);
  const float* mid1[1] = {mid.data()};
  float* out2_ref[2] = {y_ref_l.data(), y_ref_r.data()};
  p_cab.process_multi(mid1, out2_ref, N);

  CHECK(max_diff(y_seq_l, y_ref_l) < 1e-4f);
  CHECK(max_diff(y_seq_r, y_ref_r) < 1e-4f);

  // Oversampling X2 + Sample-Rate Conversion (44.1 kHz -> 48 kHz) + live swap on 1->2 Sequential model
  namturbo::ProcessorConfig cfg_os;
  cfg_os.sample_rate = 44100.0;
  cfg_os.max_block = 256;
  cfg_os.oversampling = namturbo::Oversampling::X2;
  cfg_os.swap_fade_ms = 5.0;
  p_seq.prepare(cfg_os);

  std::vector<double> xd(static_cast<std::size_t>(N)), ydl(static_cast<std::size_t>(N)), ydr(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i)
    xd[static_cast<std::size_t>(i)] = static_cast<double>(x[static_cast<std::size_t>(i)]);
  const double* ind[1] = {xd.data()};
  double* outd[2] = {ydl.data(), ydr.data()};
  p_seq.process_multi(ind, outd, 512);

  // Prepare & commit a swap to another 1->2 model
  const json seq2 = {
    {"version", "0.6.0"},
    {"architecture", "Sequential"},
    {"sample_rate", 48000.0},
    {"config", {{"models", json::array({make_a2_json(3, 1, 1, 99u), cab})}}},
    {"weights", json::array()}
  };
  const std::string seq2_s = seq2.dump();
  auto m_seq2 = namturbo::Model::load(seq2_s.data(), seq2_s.size());
  auto ticket = p_seq.prepare_swap(m_seq2, namturbo::Variant::Lite);
  CHECK(static_cast<bool>(ticket));
  CHECK(p_seq.commit_swap(std::move(ticket)));

  const double* ind2[1] = {xd.data() + 512};
  double* outd2[2] = {ydl.data() + 512, ydr.data() + 512};
  p_seq.process_multi(ind2, outd2, N - 512);
  p_seq.service();
  CHECK(p_seq.swaps_completed() == 1);
  for (int i = 0; i < N; ++i)
    CHECK(std::isfinite(ydl[static_cast<std::size_t>(i)]) && std::isfinite(ydr[static_cast<std::size_t>(i)]));

  // Swapping to a model with mismatched channel count (2->2) must throw Unsupported
  bool threw_ch_swap = false;
  try
  {
    const std::string s22 = make_a2_json(8, 2, 2, 7u).dump();
    auto m22 = namturbo::Model::load(s22.data(), s22.size());
    (void)p_seq.prepare_swap(m22, namturbo::Variant::Full);
  }
  catch (const namturbo::Error& e)
  {
    threw_ch_swap = (e.code() == namturbo::ErrorCode::Unsupported);
  }
  CHECK(threw_ch_swap);
}

void test_error_cases()
{
  // Linear 2->3 rejected
  bool threw_lin = false;
  try
  {
    const auto h = make_ir(16, 0.1f, 0.2f);
    const std::string s = make_linear_json(2, 3, {h, h, h}, {}, false).dump();
    (void)namturbo::Model::load(s.data(), s.size());
  }
  catch (const namturbo::Error& e)
  {
    threw_lin = (e.code() == namturbo::ErrorCode::UnsupportedShape);
  }
  CHECK(threw_lin);

  // Sequential mismatched adjacent channels (1->2 into 1->1) rejected
  bool threw_seq = false;
  try
  {
    const auto h = make_ir(16, 0.1f, 0.2f);
    const json s1 = make_linear_json(1, 2, {h, h}, {}, false);
    const json s2 = make_linear_json(1, 1, {h}, {}, false);
    const json seq = {
      {"version", "0.6.0"},
      {"architecture", "Sequential"},
      {"sample_rate", 48000.0},
      {"config", {{"models", json::array({s1, s2})}}},
      {"weights", json::array()}
    };
    const std::string s = seq.dump();
    (void)namturbo::Model::load(s.data(), s.size());
  }
  catch (const namturbo::Error& e)
  {
    threw_seq = (e.code() == namturbo::ErrorCode::UnsupportedShape);
  }
  CHECK(threw_seq);
}
} // namespace

int main()
{
  if (!namturbo::check_cpu().supported)
  {
    std::printf("SKIP: AVX2+FMA not supported\n");
    return 77;
  }

  test_linear_multichannel_case(64);    // Direct AVX2 FIR
  test_linear_multichannel_case(2048);  // Zero-latency Partitioned FFT
  test_a2_multichannel_parity(8, 1, 2, 101u);
  test_a2_multichannel_parity(8, 2, 2, 202u);
  test_a2_multichannel_parity(8, 2, 1, 303u);
  test_a2_multichannel_parity(3, 1, 2, 404u);
  test_a2_multichannel_parity(3, 2, 2, 505u);
  test_a2_multichannel_parity(3, 2, 1, 606u);
  test_sequential_multichannel_and_processor();
  test_error_cases();

  if (g_failures == 0)
  {
    std::printf("ALL MULTICHANNEL TESTS PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "%d FAILURE(S)\n", g_failures);
  return 1;
}
