#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <json.hpp>

#include "namturbo/cpu.h"
#include "namturbo/error.h"
#include "namturbo/model.h"
#include "namturbo/processor.h"

namespace
{
using json = nlohmann::json;

int g_failures = 0;

void check(bool cond, const char* msg)
{
  if (!cond)
  {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

std::vector<float> make_signal(int n)
{
  std::vector<float> x(static_cast<std::size_t>(n));
  unsigned int s = 0x12345678u;
  for (int i = 0; i < n; ++i)
  {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>(s >> 8) / static_cast<float>(1u << 24);
    x[static_cast<std::size_t>(i)] = (u * 2.0f - 1.0f) * 0.5f;
  }
  return x;
}

std::vector<float> make_ir(int L)
{
  std::vector<float> h(static_cast<std::size_t>(L));
  for (int i = 0; i < L; ++i)
  {
    const float decay = std::exp(-static_cast<float>(i) / (0.25f * static_cast<float>(L) + 1.0f));
    h[static_cast<std::size_t>(i)] = decay * std::cos(0.17f * static_cast<float>(i) + 0.3f) * 0.15f;
  }
  if (L > 0)
    h[0] += 0.5f;
  return h;
}

std::vector<float> ref_fir(const std::vector<float>& x, const std::vector<float>& h, float bias)
{
  const int N = static_cast<int>(x.size());
  const int L = static_cast<int>(h.size());
  std::vector<float> y(static_cast<std::size_t>(N), 0.0f);
  for (int n = 0; n < N; ++n)
  {
    double acc = static_cast<double>(bias);
    const int kmax = std::min(n + 1, L);
    for (int k = 0; k < kmax; ++k)
      acc += static_cast<double>(h[static_cast<std::size_t>(k)]) *
             static_cast<double>(x[static_cast<std::size_t>(n - k)]);
    y[static_cast<std::size_t>(n)] = static_cast<float>(acc);
  }
  return y;
}

json make_linear_json(const std::vector<float>& h, bool has_bias, float bias, double sr = 48000.0)
{
  std::vector<float> w = h;
  if (has_bias)
    w.push_back(bias);
  return json{
      {"version", "0.7.0"},
      {"architecture", "Linear"},
      {"config", {{"receptive_field", static_cast<int>(h.size())}, {"bias", has_bias}, {"in_channels", 1}, {"out_channels", 1}}},
      {"weights", w},
      {"sample_rate", sr}};
}

std::vector<float> run_processor_chunked(const std::shared_ptr<const namturbo::Model>& model,
                                         const std::vector<float>& in,
                                         const std::vector<int>& block_sizes,
                                         namturbo::Variant variant = namturbo::Variant::Full)
{
  namturbo::Processor proc(model);
  namturbo::ProcessorConfig cfg{};
  cfg.sample_rate = model->info().sample_rate;
  cfg.max_block = 4096;
  cfg.variant = variant;
  proc.prepare(cfg);

  const int N = static_cast<int>(in.size());
  std::vector<float> out(static_cast<std::size_t>(N), 0.0f);
  int pos = 0;
  std::size_t bi = 0;
  while (pos < N)
  {
    const int bs = std::min(block_sizes[bi % block_sizes.size()], N - pos);
    proc.process(in.data() + pos, out.data() + pos, bs);
    pos += bs;
    ++bi;
  }
  return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b)
{
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

void test_linear_direct_and_fft()
{
  const auto x = make_signal(4096);

  // 1. Short Direct AVX2 FIR (64 taps + bias) across odd block sizes
  {
    const auto h = make_ir(64);
    const float bias = 0.03125f;
    const std::string s = make_linear_json(h, true, bias).dump();
    auto m = namturbo::Model::load(s.data(), s.size());
    check(m->has(namturbo::Variant::Full) && m->has(namturbo::Variant::Lite), "Linear model supports both Full and Lite");

    const auto y = run_processor_chunked(m, x, {1, 7, 64, 257, 1024});
    const auto y_ref = ref_fir(x, h, bias);
    const float err = max_abs_diff(y, y_ref);
    check(err < 1e-5f, "Direct Linear FIR matches scalar reference (< 1e-5)");
  }

  // 2. Long Partitioned FFT FIR (2048 taps + bias) across arbitrary block sizes
  {
    const auto h = make_ir(2048);
    const float bias = -0.025f;
    const std::string s = make_linear_json(h, true, bias).dump();
    auto m = namturbo::Model::load(s.data(), s.size());

    const auto y = run_processor_chunked(m, x, {1, 13, 128, 256, 513, 1000});
    const auto y_ref = ref_fir(x, h, bias);
    const float err = max_abs_diff(y, y_ref);
    check(err < 1e-4f, "Partitioned FFT Linear (2048 taps) matches scalar reference (< 1e-4)");
  }

  // 3. Very long Partitioned FFT FIR (5000 taps, non-power-of-two)
  {
    const auto x_long = make_signal(7000);
    const auto h = make_ir(5000);
    const std::string s = make_linear_json(h, false, 0.0f).dump();
    auto m = namturbo::Model::load(s.data(), s.size());

    const auto y = run_processor_chunked(m, x_long, {37, 256, 300, 1024});
    const auto y_ref = ref_fir(x_long, h, 0.0f);
    const float err = max_abs_diff(y, y_ref);
    check(err < 1e-4f, "Partitioned FFT Linear (5000 taps) matches scalar reference (< 1e-4)");
  }
}

void test_sequential_linear_chain()
{
  const auto x = make_signal(3000);
  const auto h1 = make_ir(96);
  const auto h2 = make_ir(1024);

  const json seq{
      {"version", "0.7.0"},
      {"architecture", "Sequential"},
      {"config", {{"models", json::array({make_linear_json(h1, true, 0.01f), make_linear_json(h2, false, 0.0f)})}}},
      {"weights", json::array()},
      {"sample_rate", 48000.0}};
  const std::string s = seq.dump();
  auto m = namturbo::Model::load(s.data(), s.size());

  const auto y = run_processor_chunked(m, x, {33, 128, 512});
  // Chain-prewarm reference: prepend silence of length >= h1.size() + h2.size() so stage 2 settles to stage 1's DC.
  const std::size_t pw = h1.size() + h2.size();
  std::vector<float> x_ext(pw, 0.0f);
  x_ext.insert(x_ext.end(), x.begin(), x.end());
  const auto y1 = ref_fir(x_ext, h1, 0.01f);
  const auto y2 = ref_fir(y1, h2, 0.0f);
  const std::vector<float> y_ref(y2.begin() + static_cast<std::ptrdiff_t>(pw), y2.end());
  check(max_abs_diff(y, y_ref) < 1e-4f, "Sequential Linear -> Linear matches chained scalar references");
}

void test_sequential_a2_plus_linear(const char* a2_path)
{
  if (!a2_path || a2_path[0] == '\0')
    return;
  std::ifstream ifs(a2_path, std::ios::binary);
  if (!ifs)
    return;
  const std::string a2_text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  const json a2_json = json::parse(a2_text);

  const auto h_cab = make_ir(1024);
  const double sr = a2_json.value("sample_rate", 48000.0);
  const json seq{
      {"version", "0.7.0"},
      {"architecture", "Sequential"},
      {"config", {{"models", json::array({a2_json, make_linear_json(h_cab, false, 0.0f, sr)})}}},
      {"weights", json::array()},
      {"sample_rate", sr}};
  const std::string seq_text = seq.dump();

  auto m_seq = namturbo::Model::load(seq_text.data(), seq_text.size());
  auto m_a2 = namturbo::Model::load(a2_text.data(), a2_text.size());
  check(m_seq->has(namturbo::Variant::Full) && m_seq->has(namturbo::Variant::Lite),
        "Sequential Slimmable A2 + Linear preserves both Full and Lite variants");

  const auto x = make_signal(2048);
  const std::size_t pw = h_cab.size();
  std::vector<float> x_ext(pw, 0.0f);
  x_ext.insert(x_ext.end(), x.begin(), x.end());
  for (auto var : {namturbo::Variant::Full, namturbo::Variant::Lite})
  {
    const auto y_seq = run_processor_chunked(m_seq, x, {64, 256, 128}, var);
    const auto y_a2 = run_processor_chunked(m_a2, x_ext, {64, 256, 128}, var);
    const auto y_cab = ref_fir(y_a2, h_cab, 0.0f);
    const std::vector<float> y_ref(y_cab.begin() + static_cast<std::ptrdiff_t>(pw), y_cab.end());
    check(max_abs_diff(y_seq, y_ref) < 1e-4f, "Sequential A2 + Linear matches A2 followed by Linear");
  }
}

void test_error_handling()
{
  // Empty Sequential models
  try
  {
    const std::string s = R"({"version":"0.7.0","architecture":"Sequential","config":{"models":[]},"weights":[]})";
    (void)namturbo::Model::load(s.data(), s.size());
    check(false, "Empty Sequential must throw");
  }
  catch (const namturbo::Error& e)
  {
    check(e.code() == namturbo::ErrorCode::InvalidFile, "Empty Sequential throws InvalidFile");
  }

  // Sample rate mismatch in Sequential
  try
  {
    const auto h = make_ir(16);
    const json seq{
        {"version", "0.7.0"},
        {"architecture", "Sequential"},
        {"config", {{"models", json::array({make_linear_json(h, false, 0.0f, 48000.0), make_linear_json(h, false, 0.0f, 44100.0)})}}},
        {"weights", json::array()}};
    const std::string s = seq.dump();
    (void)namturbo::Model::load(s.data(), s.size());
    check(false, "Mismatched Sequential sample rates must throw");
  }
  catch (const namturbo::Error& e)
  {
    check(e.code() == namturbo::ErrorCode::InvalidFile, "Mismatched Sequential sample rates throws InvalidFile");
  }

  // Wrong Linear weight count
  try
  {
    const std::string s = R"({"version":"0.7.0","architecture":"Linear","config":{"receptive_field":4,"bias":true},"weights":[1,2,3,4]})";
    (void)namturbo::Model::load(s.data(), s.size());
    check(false, "Linear wrong weight count must throw");
  }
  catch (const namturbo::Error& e)
  {
    check(e.code() == namturbo::ErrorCode::InvalidFile, "Linear wrong weight count throws InvalidFile");
  }
}
} // namespace

int main(int argc, char** argv)
{
  if (!namturbo::check_cpu().supported)
  {
    std::fprintf(stderr, "CPU lacks AVX2/FMA, skipping\n");
    return 77;
  }

  test_linear_direct_and_fft();
  test_sequential_linear_chain();
  test_sequential_a2_plus_linear(argc > 1 ? argv[1] : nullptr);
  test_error_handling();

  if (g_failures > 0)
  {
    std::fprintf(stderr, "%d test(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_sequential_linear: ALL PASSED\n");
  return 0;
}
