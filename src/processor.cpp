#include "namturbo/processor.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "a2_dispatch.h"
#include "a2_engine.h"
#include "engine_util.h"
#include "linear_engine.h"
#include "model_impl.h"
#include "monitor.h"
#include "namturbo/cpu.h"
#include "namturbo/error.h"
#include "resampler.h"
#include "sequential_engine.h"

#if defined(__SANITIZE_THREAD__)
  #define NAMTURBO_TSAN 1
#elif defined(__has_feature)
  #if __has_feature(thread_sanitizer)
    #define NAMTURBO_TSAN 1
  #endif
#endif

namespace namturbo
{
namespace
{
constexpr std::size_t kHistoryCapacity = 32768;  // samples of engine input kept (model rate); a power of two
constexpr std::uint64_t kCatchUpTarget = 512;    // prepare_swap() stops replaying when fewer samples than this have arrived since
constexpr std::uint64_t kCommitMaxGap = 1024;    // commit_swap() refuses a ticket whose engine is further behind than this ...
constexpr std::uint64_t kAdoptMaxGap = 4096;     // ... and the audio thread drops one that is further behind than this
constexpr int kRetireCapacity = 8;               // engines that can wait to be freed by service()
constexpr int kReplayExtra = 64;                 // samples replayed beyond the receptive field
constexpr int kMaxPhases = 4;                    // 1x, 2x, or 4x phase-interleaved engines

int oversampling_factor(Oversampling os)
{
  switch (os)
  {
    case Oversampling::Off: return 1;
    case Oversampling::X2: return 2;
    case Oversampling::X4: return 4;
  }
  throw Error(ErrorCode::InvalidArgument, "oversampling must be Off, X2, or X4");
}

// An engine (or 2 / 4 phase-interleaved engines when oversampling) together with what keeps it valid: the model whose weights
// it uses and, for a swap, how far it has been brought up to date.
struct Slot
{
  std::shared_ptr<const Model> model;
  Variant variant = Variant::Full;
  std::array<std::unique_ptr<A2Engine>, kMaxPhases> engines;
  int num_engines = 1;
  std::uint64_t history_end = 0; // number of model-rate samples of input each engine has been given
  std::uint64_t generation = 0;  // of the processor's prepare() it was made for
  const void* owner = nullptr;   // the processor it was made for
};
} // namespace

struct SwapTicket::Impl
{
  std::unique_ptr<Slot> slot;
};

SwapTicket::SwapTicket() = default;
SwapTicket::SwapTicket(SwapTicket&&) noexcept = default;
SwapTicket& SwapTicket::operator=(SwapTicket&&) noexcept = default;
SwapTicket::~SwapTicket() = default;
SwapTicket::operator bool() const noexcept
{
  return impl_ && impl_->slot;
}

#if defined(_MSC_VER)
  #pragma warning(push)
  #pragma warning(disable : 4324) // structure padded due to alignas(64)
#endif
struct Processor::Impl
{
  std::shared_ptr<const Model> model; // the current model used by prepare()
  std::atomic<const ModelInfo*> current_info{nullptr}; // active model metadata (audio-thread safe)
  // The engine that makes the sound; null before prepare(). After prepare() only the audio thread touches this pointer: it replaces it when a
  // swap is taken. Control threads must not read it (it is momentarily null during the replacement); they use `prepared`.
  std::unique_ptr<Slot> active;
  std::atomic<bool> prepared{false};  // true once prepare() has succeeded; read by control threads instead of `active`
  Slot* incoming = nullptr;           // the engine being faded in (audio thread)
  std::atomic<Slot*> pending{nullptr}; // a committed engine that the audio thread has not taken yet
  std::atomic<bool> fading{false};

  // Engines taken out of use wait here for service() to free them: one writer (the audio thread), one reader (service()).
  Slot* retired[kRetireCapacity] = {};
  std::atomic<std::uint32_t> retire_head{0}, retire_tail{0};

  std::vector<std::unique_ptr<RateConverter>> converters; // size max(in_ch, out_ch) if host rate != model rate, else empty
  std::vector<std::unique_ptr<Oversampler>> oversamplers; // size max(in_ch, out_ch) if os_factor > 1, else empty
  int in_ch = 1;
  int out_ch = 1;
  int os_factor = 1;                        // 1, 2, or 4
  int max_block = 0;                        // largest block at the host rate
  int engine_block = 0;                     // largest block given to an engine at once (at the model rate)
  int model_hz = 0;
  int latency = 0;
  std::atomic<int> variant{static_cast<int>(Variant::Full)};
  std::atomic<std::uint64_t> generation{0};
  std::atomic<std::uint64_t> completed{0}, dropped{0};

  std::array<std::vector<float>, kMaxIoChannels> in_f, out_f;               // scratch for the double version
  std::array<std::vector<float>, kMaxIoChannels> model_in_buf, model_out_buf; // signal at the model rate (with converters)
  std::array<std::vector<float>, kMaxIoChannels> scratch_in, scratch_out;   // engine_block each: fade & replay scratch
  std::array<std::array<std::vector<float>, kMaxIoChannels>, kMaxPhases> phase_in, phase_out; // engine_block each when os_factor > 1

  // The engine input of the last kHistoryCapacity samples per phase & input channel, as rings.
  // Under ThreadSanitizer we store std::atomic<float> with relaxed ops so TSan validates our
  // seqlock-style ring without false positives; in Release builds plain float + memcpy enables
  // vectorized block copies while preserving the exact same release/acquire sequence protocol.
#if defined(NAMTURBO_TSAN)
  using HistoryRing = std::vector<std::atomic<float>>;
#else
  using HistoryRing = std::vector<float>;
#endif
  std::array<std::array<HistoryRing, kMaxIoChannels>, kMaxPhases> history;
  std::atomic<std::uint64_t> history_pos{0}; // number of samples ever written; one release store per block

  std::vector<float> fade_table;
  int fade_len = 0, fade_pos = 0;

  Monitor monitor;
  bool monitoring = false;
  double ns_per_sample = 0.0;        // duration of one host sample

  // adaptive mode: audio-thread-hot fields isolated on their own cache line from control-thread fields
  alignas(64) std::atomic<bool> adaptive_on{false};
  std::atomic<double> load_ema{0.0};
  std::atomic<double> ema_tau_ns{300e6};      // read by the audio thread, changed by prepare() and by set_adaptive() while audio runs
  int cached_ema_n = 0;                       // audio thread only: cached exp(-block_ns / tau)
  double cached_ema_tau_ns = 0.0;
  double cached_ema_alpha = 0.0;

  alignas(64) AdaptiveConfig adaptive;        // control thread from here on
  std::shared_ptr<const Model> control_model; // the model most recently committed (or the one the processor was prepared with)
  double cost_ratio = 0.0;                    // cost of A2-Full per sample divided by that of A2-Lite, measured; 0 = unknown
  bool policy_downgraded = false;             // the adaptive mode, not the program, chose the current variant
  std::optional<std::chrono::steady_clock::time_point> above_since, below_since;

  ~Impl() { discard_swaps(); }

  SwapTicket make_ticket(std::shared_ptr<const Model> model, Variant variant);
  bool commit_ticket(SwapTicket&& ticket);
  void run_policy();

  // ---- control thread ---------------------------------------------------------------------------------------------------------

  static std::unique_ptr<A2Engine> make_engine(const Model& model, Variant variant, int engine_block, bool prewarm = true)
  {
    try
    {
      std::unique_ptr<A2Engine> engine = model.impl_->make_engine_raw(variant);
      engine->reset(engine_block, prewarm);
      return engine;
    }
    catch (const std::invalid_argument& e)
    {
      throw Error(ErrorCode::InvalidArgument, e.what());
    }
    catch (const std::runtime_error& e)
    {
      throw Error(ErrorCode::CpuUnsupported, e.what());
    }
  }

  static double measure_cost_ratio(const Model& model)
  {
    if (!model.info().has_full || !model.info().has_lite || !model.impl_->has_slimmable_a2())
      return 0.0;
    try
    {
      const int ic = model.info().in_channels;
      const int oc = model.info().out_channels;
      auto time_engine = [ic, oc](std::unique_ptr<A2Engine> engine) {
        engine->reset(64);
        std::vector<float> in(64), out(64);
        for (int i = 0; i < 64; ++i)
          in[static_cast<std::size_t>(i)] = 0.1f * std::sin(0.31f * float(i)) + 0.02f * float((i * 7919) % 13 - 6) / 6.0f;
        const float* in_ptrs[kMaxIoChannels] = {};
        float* out_ptrs[kMaxIoChannels] = {};
        for (int c = 0; c < ic; ++c)
          in_ptrs[c] = in.data();
        for (int c = 0; c < oc; ++c)
          out_ptrs[c] = out.data();
        double best = 1e300;
        for (int trial = 0; trial < 7; ++trial)
        {
          const auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < 150; ++i)
            engine->process_multi(in_ptrs, out_ptrs, 64);
          best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
      };
      const double full = time_engine(model.impl_->make_engine_raw(Variant::Full));
      const double lite = time_engine(model.impl_->make_engine_raw(Variant::Lite));
      return lite > 0.0 ? full / lite : 0.0;
    }
    catch (const std::exception&)
    {
      return 0.0;
    }
  }

  // Frees everything that belongs to swaps. Not while process() runs.
  void discard_swaps()
  {
    delete pending.exchange(nullptr);
    delete incoming;
    incoming = nullptr;
    fading.store(false);
    free_retired();
  }

  void free_retired()
  {
    std::uint32_t tail = retire_tail.load(std::memory_order_relaxed);
    const std::uint32_t head = retire_head.load(std::memory_order_acquire);
    while (tail != head)
    {
      delete retired[tail % kRetireCapacity];
      ++tail;
      retire_tail.store(tail, std::memory_order_release);
    }
  }

  // Copies samples [from, to) of history[phase][ch] into out (to - from at most kHistoryCapacity). Returns false if the audio thread
  // may have overwritten some of them while they were being copied.
  bool copy_history(int phase, int ch, std::uint64_t from, std::uint64_t to, float* out) const
  {
    const auto& ring = history[static_cast<std::size_t>(phase)][static_cast<std::size_t>(ch)];
    const std::size_t n = static_cast<std::size_t>(to - from);
    const std::size_t start = static_cast<std::size_t>(from & (kHistoryCapacity - 1));
    const std::size_t first = std::min(n, kHistoryCapacity - start);
#if defined(NAMTURBO_TSAN)
    for (std::size_t i = 0; i < first; ++i)
      out[i] = ring[start + i].load(std::memory_order_relaxed);
    for (std::size_t i = first; i < n; ++i)
      out[i] = ring[i - first].load(std::memory_order_relaxed);
#else
    std::memcpy(out, ring.data() + start, first * sizeof(float));
    if (first < n)
      std::memcpy(out + first, ring.data(), (n - first) * sizeof(float));
#endif
    std::atomic_thread_fence(std::memory_order_acquire); // the reads above are complete before the position is read again
    return history_pos.load(std::memory_order_relaxed) - from <= kHistoryCapacity;
  }

  // Gives an engine `n` multichannel samples as input and throws the output away (only its state matters).
  void feed(A2Engine& engine, const std::array<std::vector<float>, kMaxIoChannels>& xs, std::size_t n, float* sink) const
  {
    const float* in_ptrs[kMaxIoChannels] = {};
    float* out_ptrs[kMaxIoChannels] = {};
    for (int oc = 0; oc < out_ch; ++oc)
      out_ptrs[oc] = sink;
    for (std::size_t done = 0; done < n;)
    {
      const int k = static_cast<int>(std::min<std::size_t>(n - done, static_cast<std::size_t>(engine_block)));
      for (int ic = 0; ic < in_ch; ++ic)
        in_ptrs[ic] = xs[static_cast<std::size_t>(ic)].data() + done;
      engine.process_multi(in_ptrs, out_ptrs, k);
      done += static_cast<std::size_t>(k);
    }
  }

  // ---- audio thread -----------------------------------------------------------------------------------------------------------

  bool retire_full() const
  {
    return retire_head.load(std::memory_order_relaxed) - retire_tail.load(std::memory_order_acquire) >= kRetireCapacity;
  }

  void retire(Slot* s)
  {
    const std::uint32_t head = retire_head.load(std::memory_order_relaxed);
    retired[head % kRetireCapacity] = s;
    retire_head.store(head + 1, std::memory_order_release);
  }

  void record_history_1x(const float* const* xs, int m)
  {
    const std::uint64_t pos = history_pos.load(std::memory_order_relaxed);
    const std::size_t start = static_cast<std::size_t>(pos & (kHistoryCapacity - 1));
    const std::size_t count = static_cast<std::size_t>(m);
    const std::size_t first = std::min(count, kHistoryCapacity - start);
    for (int ic = 0; ic < in_ch; ++ic)
    {
      auto& ring = history[0][static_cast<std::size_t>(ic)];
      const float* x = xs[ic];
#if defined(NAMTURBO_TSAN)
      for (std::size_t i = 0; i < first; ++i)
        ring[start + i].store(x[i], std::memory_order_relaxed);
      for (std::size_t i = first; i < count; ++i)
        ring[i - first].store(x[i], std::memory_order_relaxed);
#else
      std::memcpy(ring.data() + start, x, first * sizeof(float));
      if (first < count)
        std::memcpy(ring.data(), x + first, (count - first) * sizeof(float));
#endif
    }
    history_pos.store(pos + static_cast<std::uint64_t>(m), std::memory_order_release);
  }

  void record_history_os(int num_phases, int m)
  {
    const std::uint64_t pos = history_pos.load(std::memory_order_relaxed);
    const std::size_t start = static_cast<std::size_t>(pos & (kHistoryCapacity - 1));
    const std::size_t count = static_cast<std::size_t>(m);
    const std::size_t first = std::min(count, kHistoryCapacity - start);
    for (int p = 0; p < num_phases; ++p)
    {
      for (int ic = 0; ic < in_ch; ++ic)
      {
        auto& ring = history[static_cast<std::size_t>(p)][static_cast<std::size_t>(ic)];
        const float* x = phase_in[static_cast<std::size_t>(p)][static_cast<std::size_t>(ic)].data();
#if defined(NAMTURBO_TSAN)
        for (std::size_t i = 0; i < first; ++i)
          ring[start + i].store(x[i], std::memory_order_relaxed);
        for (std::size_t i = first; i < count; ++i)
          ring[i - first].store(x[i], std::memory_order_relaxed);
#else
        std::memcpy(ring.data() + start, x, first * sizeof(float));
        if (first < count)
          std::memcpy(ring.data(), x + first, (count - first) * sizeof(float));
#endif
      }
    }
    history_pos.store(pos + static_cast<std::uint64_t>(m), std::memory_order_release);
  }

  // Makes `s` the active engine and puts the old one in the retire queue (there is room: the caller checked).
  void make_active(Slot* s)
  {
    Slot* old = active.release();
    active.reset(s);
    current_info.store(&s->model->info(), std::memory_order_release);
    retire(old);
    variant.store(static_cast<int>(s->variant), std::memory_order_relaxed);
    completed.fetch_add(1, std::memory_order_relaxed);
  }

  // Takes the engine that commit_swap() published, if there is one and it can be taken now.
  void try_adopt()
  {
    Slot* s = pending.load(std::memory_order_acquire);
    if (!s || retire_full())
      return;
    fading.store(true, std::memory_order_relaxed); // the swap stays "busy" from the moment it leaves `pending`
    if (!pending.compare_exchange_strong(s, nullptr, std::memory_order_acq_rel))
    {
      fading.store(false, std::memory_order_relaxed);
      return; // a newer ticket was committed at this moment; it is taken at the next block
    }
    const std::uint64_t pos = history_pos.load(std::memory_order_relaxed);
    if (s->owner != this || s->generation != generation.load(std::memory_order_relaxed) || s->history_end > pos || pos - s->history_end > kAdoptMaxGap)
    {
      retire(s); // out of date: not used
      dropped.fetch_add(1, std::memory_order_relaxed);
      fading.store(false, std::memory_order_relaxed);
      return;
    }
    // bring the new engine(s) up to the present: the samples that arrived since prepare_swap() stopped replaying
    const float* in_ptrs[kMaxIoChannels] = {};
    float* out_ptrs[kMaxIoChannels] = {};
    for (int ic = 0; ic < in_ch; ++ic)
      in_ptrs[ic] = scratch_in[static_cast<std::size_t>(ic)].data();
    for (int oc = 0; oc < out_ch; ++oc)
      out_ptrs[oc] = scratch_out[static_cast<std::size_t>(oc)].data();

    while (s->history_end < pos)
    {
      const std::size_t k = static_cast<std::size_t>(std::min<std::uint64_t>(pos - s->history_end, static_cast<std::uint64_t>(engine_block)));
      for (int p = 0; p < s->num_engines; ++p)
      {
        for (int ic = 0; ic < in_ch; ++ic)
          copy_history(p, ic, s->history_end, s->history_end + k, scratch_in[static_cast<std::size_t>(ic)].data());
        s->engines[static_cast<std::size_t>(p)]->process_multi_inner(in_ptrs, out_ptrs, static_cast<int>(k));
      }
      s->history_end += k;
    }
    if (fade_len == 0)
    {
      make_active(s);
      fading.store(false, std::memory_order_relaxed);
      return;
    }
    incoming = s;
    fade_pos = 0;
  }

  // Runs the engine(s) on m model-rate multichannel samples (1x path). x and y may alias.
  void process_model_1x(const float* const* x, float* const* y, int m)
  {
    const float* xs[kMaxIoChannels] = {};
    float* ys[kMaxIoChannels] = {};
    const float* sin_ptrs[kMaxIoChannels] = {};
    float* sout_ptrs[kMaxIoChannels] = {};
    for (int ic = 0; ic < in_ch; ++ic)
      sin_ptrs[ic] = scratch_in[static_cast<std::size_t>(ic)].data();
    for (int oc = 0; oc < out_ch; ++oc)
      sout_ptrs[oc] = scratch_out[static_cast<std::size_t>(oc)].data();

    for (int done = 0; done < m;)
    {
      const int k = std::min(m - done, engine_block);
      for (int ic = 0; ic < in_ch; ++ic)
        xs[ic] = x[ic] + done;
      for (int oc = 0; oc < out_ch; ++oc)
        ys[oc] = y[oc] + done;

      if (!incoming)
      {
        active->engines[0]->process_multi_inner(xs, ys, k);
      }
      else
      {
        for (int ic = 0; ic < in_ch; ++ic)
          std::memcpy(scratch_in[static_cast<std::size_t>(ic)].data(), xs[ic], static_cast<std::size_t>(k) * sizeof(float));
        active->engines[0]->process_multi_inner(xs, ys, k);
        incoming->engines[0]->process_multi_inner(sin_ptrs, sout_ptrs, k);
        for (int oc = 0; oc < out_ch; ++oc)
        {
          float* yo = ys[oc];
          const float* so = sout_ptrs[oc];
          for (int i = 0; i < k; ++i)
          {
            const int index = fade_pos + i;
            const float g = index < fade_len ? fade_table[static_cast<std::size_t>(index)] : 1.0f;
            yo[i] = (1.0f - g) * yo[i] + g * so[i];
          }
        }
        fade_pos += k;
        if (fade_pos >= fade_len)
        {
          Slot* s = incoming;
          incoming = nullptr;
          make_active(s);
          fading.store(false, std::memory_order_relaxed);
        }
      }
      done += k;
    }
  }

  // Runs the oversampled (2x or 4x) phase-interleaved engines on m model-rate multichannel samples. x and y may alias.
  void process_model_os(const float* const* x, float* const* y, int m)
  {
    float* sout_ptrs[kMaxIoChannels] = {};
    for (int oc = 0; oc < out_ch; ++oc)
      sout_ptrs[oc] = scratch_out[static_cast<std::size_t>(oc)].data();

    for (int done = 0; done < m;)
    {
      const int k = std::min(m - done, engine_block);
      for (int ic = 0; ic < in_ch; ++ic)
      {
        float* pin_phases[kMaxPhases] = {};
        for (int p = 0; p < os_factor; ++p)
          pin_phases[p] = phase_in[static_cast<std::size_t>(p)][static_cast<std::size_t>(ic)].data();
        oversamplers[static_cast<std::size_t>(ic)]->upsample(x[ic] + done, k, pin_phases);
      }

      if (!incoming)
        try_adopt();
      record_history_os(os_factor, k);

      if (!incoming)
      {
        for (int p = 0; p < os_factor; ++p)
        {
          const float* ein[kMaxIoChannels] = {};
          float* eout[kMaxIoChannels] = {};
          for (int ic = 0; ic < in_ch; ++ic)
            ein[ic] = phase_in[static_cast<std::size_t>(p)][static_cast<std::size_t>(ic)].data();
          for (int oc = 0; oc < out_ch; ++oc)
            eout[oc] = phase_out[static_cast<std::size_t>(p)][static_cast<std::size_t>(oc)].data();
          active->engines[static_cast<std::size_t>(p)]->process_multi_inner(ein, eout, k);
        }
      }
      else
      {
        for (int p = 0; p < os_factor; ++p)
        {
          const float* ein[kMaxIoChannels] = {};
          float* eout[kMaxIoChannels] = {};
          for (int ic = 0; ic < in_ch; ++ic)
            ein[ic] = phase_in[static_cast<std::size_t>(p)][static_cast<std::size_t>(ic)].data();
          for (int oc = 0; oc < out_ch; ++oc)
            eout[oc] = phase_out[static_cast<std::size_t>(p)][static_cast<std::size_t>(oc)].data();
          active->engines[static_cast<std::size_t>(p)]->process_multi_inner(ein, eout, k);
          incoming->engines[static_cast<std::size_t>(p)]->process_multi_inner(ein, sout_ptrs, k);
          for (int oc = 0; oc < out_ch; ++oc)
          {
            float* ys = eout[oc];
            const float* so = sout_ptrs[oc];
            for (int i = 0; i < k; ++i)
            {
              const int index = fade_pos + i;
              const float g = index < fade_len ? fade_table[static_cast<std::size_t>(index)] : 1.0f;
              ys[i] = (1.0f - g) * ys[i] + g * so[i];
            }
          }
        }
        fade_pos += k;
        if (fade_pos >= fade_len)
        {
          Slot* s = incoming;
          incoming = nullptr;
          make_active(s);
          fading.store(false, std::memory_order_relaxed);
        }
      }

      for (int oc = 0; oc < out_ch; ++oc)
      {
        const float* pout_phases[kMaxPhases] = {};
        for (int p = 0; p < os_factor; ++p)
          pout_phases[p] = phase_out[static_cast<std::size_t>(p)][static_cast<std::size_t>(oc)].data();
        oversamplers[static_cast<std::size_t>(oc)]->downsample(pout_phases, k, y[oc] + done);
      }
      done += k;
    }
  }

  // Adds a call that began at `start` and handled n host samples to the statistics.
  void record(std::chrono::steady_clock::time_point start, int n) noexcept
  {
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    const double elapsed_ns = elapsed < 0 ? 0.0 : static_cast<double>(elapsed);
    const double block_ns = ns_per_sample * n;
    if (monitoring)
      monitor.record(static_cast<std::uint64_t>(elapsed_ns), static_cast<std::uint64_t>(block_ns));
    const double tau = ema_tau_ns.load(std::memory_order_relaxed);
    if (n != cached_ema_n || tau != cached_ema_tau_ns)
    {
      cached_ema_n = n;
      cached_ema_tau_ns = tau;
      cached_ema_alpha = 1.0 - std::exp(-block_ns / tau);
    }
    const double previous = load_ema.load(std::memory_order_relaxed);
    load_ema.store(previous + cached_ema_alpha * (elapsed_ns / block_ns - previous), std::memory_order_relaxed);
  }

  // Processes n <= max_block multichannel samples at the host rate. `in` and `out` channels may alias.
  void run_multi(const float* const* in, float* const* out, int n)
  {
    const float* x_ptrs[kMaxIoChannels] = {};
    float* y_ptrs[kMaxIoChannels] = {};
    int m = n;
    if (!converters.empty())
    {
      for (int ic = 0; ic < in_ch; ++ic)
      {
        m = converters[static_cast<std::size_t>(ic)]->to_model(in[ic], n, model_in_buf[static_cast<std::size_t>(ic)].data());
        x_ptrs[ic] = model_in_buf[static_cast<std::size_t>(ic)].data();
      }
      for (int oc = 0; oc < out_ch; ++oc)
        y_ptrs[oc] = model_out_buf[static_cast<std::size_t>(oc)].data();
    }
    else
    {
      for (int ic = 0; ic < in_ch; ++ic)
        x_ptrs[ic] = in[ic];
      for (int oc = 0; oc < out_ch; ++oc)
        y_ptrs[oc] = out[oc];
    }

    if (m > 0)
    {
      if (os_factor == 1)
      {
        if (!incoming)
          try_adopt();
        record_history_1x(x_ptrs, m); // before the engine can overwrite x
        process_model_1x(x_ptrs, y_ptrs, m);
      }
      else
      {
        process_model_os(x_ptrs, y_ptrs, m);
      }
    }

    if (!converters.empty())
    {
      for (int oc = 0; oc < out_ch; ++oc)
        converters[static_cast<std::size_t>(oc)]->to_host(model_out_buf[static_cast<std::size_t>(oc)].data(), m, out[oc], n);
    }
  }
};
#if defined(_MSC_VER)
  #pragma warning(pop)
#endif

Processor::Processor(std::shared_ptr<const Model> model)
  : impl_(std::make_unique<Impl>())
{
  if (!model)
    throw Error(ErrorCode::InvalidArgument, "the model is null");
  impl_->model = std::move(model);
  impl_->in_ch = impl_->model->info().in_channels;
  impl_->out_ch = impl_->model->info().out_channels;
  impl_->current_info.store(&impl_->model->info(), std::memory_order_release);
}

Processor::~Processor() = default;

namespace
{
// The preferred variant if the model has it, otherwise the other one.
Variant usable_variant(const Model& model, Variant wanted)
{
  if (model.has(wanted))
    return wanted;
  return wanted == Variant::Full ? Variant::Lite : Variant::Full;
}

void validate_adaptive(const AdaptiveConfig& c)
{
  if (!(c.low_load > 0.0 && c.low_load < c.high_load))
    throw Error(ErrorCode::InvalidArgument, "the adaptive thresholds must satisfy 0 < low_load < high_load");
  if (!(c.smoothing_ms > 0.0) || !(c.down_after_ms >= 0.0) || !(c.up_after_ms >= 0.0))
    throw Error(ErrorCode::InvalidArgument, "smoothing_ms must be positive and the hold times must not be negative");
}
} // namespace

void Processor::prepare(const ProcessorConfig& config)
{
  if (!(config.sample_rate >= 1000.0 && config.sample_rate <= 2.0e6))
    throw Error(ErrorCode::InvalidArgument, "the sample rate must be between 1 kHz and 2 MHz");
  if (config.max_block < 1 || config.max_block > kMaxEngineBlock)
    throw Error(ErrorCode::InvalidArgument, "max_block must be between 1 and " + std::to_string(kMaxEngineBlock));
  if (!(config.swap_fade_ms >= 0.0 && config.swap_fade_ms <= 100.0))
    throw Error(ErrorCode::InvalidArgument, "swap_fade_ms must be between 0 and 100");
  const CpuSupport cpu = check_cpu();
  if (!cpu.supported)
    throw Error(ErrorCode::CpuUnsupported, cpu.detail);
  const int os_factor = oversampling_factor(config.oversampling);
  validate_adaptive(config.adaptive);

  const std::shared_ptr<const Model>& target_model = impl_->control_model ? impl_->control_model : impl_->model;
  const Model::Impl& m = *target_model->impl_;
  const double host_hz = std::round(config.sample_rate);
  if (std::fabs(config.sample_rate - host_hz) > 1e-3)
    throw Error(ErrorCode::Unsupported, "the sample rate must be a whole number of Hz");
  const double model_hz = std::round(m.info.sample_rate);
  if (std::fabs(m.info.sample_rate - model_hz) > 1e-3)
    throw Error(ErrorCode::Unsupported, "the sample rate of the model is not a whole number of Hz");

  const int in_ch = m.info.in_channels;
  const int out_ch = m.info.out_channels;
  const int max_ch = std::max(in_ch, out_ch);
  const Variant variant = usable_variant(*target_model, config.variant);

  // Everything that can fail is done before the state of the processor changes: if prepare() throws, the processor is as it was.
  std::vector<std::unique_ptr<RateConverter>> converters;
  if (host_hz != model_hz)
  {
    converters.reserve(static_cast<std::size_t>(max_ch));
    for (int c = 0; c < max_ch; ++c)
      converters.push_back(std::make_unique<RateConverter>(static_cast<int>(host_hz), static_cast<int>(model_hz), config.max_block, config.resampler));
  }
  const int engine_block = std::min(!converters.empty() ? converters[0]->max_model_block() : config.max_block, kMaxEngineBlock);

  std::vector<std::unique_ptr<Oversampler>> oversamplers;
  if (os_factor > 1)
  {
    oversamplers.reserve(static_cast<std::size_t>(max_ch));
    for (int c = 0; c < max_ch; ++c)
      oversamplers.push_back(std::make_unique<Oversampler>(os_factor, engine_block, config.resampler));
  }

  auto slot = std::make_unique<Slot>();
  slot->model = target_model;
  slot->variant = variant;
  slot->num_engines = os_factor;
  for (int i = 0; i < os_factor; ++i)
    slot->engines[static_cast<std::size_t>(i)] = Impl::make_engine(*target_model, variant, engine_block);

  const int fade_len = static_cast<int>(std::lround(config.swap_fade_ms * 1e-3 * model_hz));
  std::vector<float> fade_table(static_cast<std::size_t>(fade_len));
  for (int i = 0; i < fade_len; ++i)
    fade_table[static_cast<std::size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(3.14159265358979323846 * (i + 0.5) / fade_len)));

  std::array<std::vector<float>, kMaxIoChannels> in_f, out_f;
  std::array<std::vector<float>, kMaxIoChannels> model_in_buf, model_out_buf;
  std::array<std::vector<float>, kMaxIoChannels> scratch_in, scratch_out;
  for (int ic = 0; ic < in_ch; ++ic)
  {
    in_f[static_cast<std::size_t>(ic)].resize(static_cast<std::size_t>(config.max_block));
    if (!converters.empty())
      model_in_buf[static_cast<std::size_t>(ic)].resize(static_cast<std::size_t>(converters[0]->max_model_block()));
    scratch_in[static_cast<std::size_t>(ic)].resize(static_cast<std::size_t>(engine_block));
  }
  for (int oc = 0; oc < out_ch; ++oc)
  {
    out_f[static_cast<std::size_t>(oc)].resize(static_cast<std::size_t>(config.max_block));
    if (!converters.empty())
      model_out_buf[static_cast<std::size_t>(oc)].resize(static_cast<std::size_t>(converters[0]->max_model_block()));
    scratch_out[static_cast<std::size_t>(oc)].resize(static_cast<std::size_t>(engine_block));
  }

  std::array<std::array<std::vector<float>, kMaxIoChannels>, kMaxPhases> phase_in, phase_out;
  if (os_factor > 1)
  {
    for (int i = 0; i < os_factor; ++i)
    {
      for (int ic = 0; ic < in_ch; ++ic)
        phase_in[static_cast<std::size_t>(i)][static_cast<std::size_t>(ic)].resize(static_cast<std::size_t>(engine_block));
      for (int oc = 0; oc < out_ch; ++oc)
        phase_out[static_cast<std::size_t>(i)][static_cast<std::size_t>(oc)].resize(static_cast<std::size_t>(engine_block));
    }
  }

  std::array<std::array<Impl::HistoryRing, kMaxIoChannels>, kMaxPhases> history;
  for (int i = 0; i < os_factor; ++i)
  {
    for (int ic = 0; ic < in_ch; ++ic)
    {
      auto& ring = history[static_cast<std::size_t>(i)][static_cast<std::size_t>(ic)];
#if defined(NAMTURBO_TSAN)
      ring = Impl::HistoryRing(kHistoryCapacity);
      for (auto& h : ring)
        h.store(0.0f, std::memory_order_relaxed);
#else
      ring.assign(kHistoryCapacity, 0.0f);
#endif
    }
  }
  const double cost_ratio = config.adaptive.enabled ? Impl::measure_cost_ratio(*target_model) : 0.0;

  const int rc_lat = !converters.empty() ? converters[0]->latency_samples() : 0;
  const int os_lat_model = !oversamplers.empty() ? oversamplers[0]->latency_samples() : 0;
  const int os_lat_host = (os_lat_model == 0) ? 0 : static_cast<int>(std::lround(static_cast<double>(os_lat_model) * host_hz / model_hz));

  Impl& p = *impl_;
  p.discard_swaps();
  p.generation.fetch_add(1);
  p.active = std::move(slot);
  p.converters = std::move(converters);
  p.oversamplers = std::move(oversamplers);
  p.in_ch = in_ch;
  p.out_ch = out_ch;
  p.os_factor = os_factor;
  p.in_f = std::move(in_f);
  p.out_f = std::move(out_f);
  p.model_in_buf = std::move(model_in_buf);
  p.model_out_buf = std::move(model_out_buf);
  p.scratch_in = std::move(scratch_in);
  p.scratch_out = std::move(scratch_out);
  p.phase_in = std::move(phase_in);
  p.phase_out = std::move(phase_out);
  p.history = std::move(history);
  p.history_pos.store(0);
  p.fade_table = std::move(fade_table);
  p.fade_len = fade_len;
  p.fade_pos = 0;
  p.max_block = config.max_block;
  p.engine_block = engine_block;
  p.model_hz = static_cast<int>(model_hz);
  p.latency = rc_lat + os_lat_host;
  p.variant.store(static_cast<int>(variant));
  p.completed.store(0);
  p.dropped.store(0);
  p.monitoring = config.monitoring;
  p.ns_per_sample = 1e9 / config.sample_rate;
  p.monitor.reset();
  p.adaptive_on.store(false);
  p.adaptive = config.adaptive;
  p.ema_tau_ns.store(config.adaptive.smoothing_ms * 1e6, std::memory_order_relaxed);
  p.load_ema.store(0.0);
  p.model = target_model;
  p.control_model = target_model;
  p.current_info.store(&target_model->info(), std::memory_order_release);
  p.cost_ratio = cost_ratio;
  p.policy_downgraded = false;
  p.above_since.reset();
  p.below_since.reset();
  p.adaptive_on.store(config.adaptive.enabled);
  p.prepared.store(true, std::memory_order_release);
}

void Processor::reset()
{
  Impl& p = *impl_;
  if (!p.active)
    return;
  p.discard_swaps();
  p.generation.fetch_add(1); // tickets made before the reset belong to the old history
  for (int i = 0; i < p.os_factor; ++i)
  {
    for (int ic = 0; ic < p.in_ch; ++ic)
    {
      auto& ring = p.history[static_cast<std::size_t>(i)][static_cast<std::size_t>(ic)];
#if defined(NAMTURBO_TSAN)
      for (auto& h : ring)
        h.store(0.0f, std::memory_order_relaxed);
#else
      std::fill(ring.begin(), ring.end(), 0.0f);
#endif
    }
    p.active->engines[static_cast<std::size_t>(i)]->reset(p.engine_block);
  }
  p.history_pos.store(0);
  for (auto& os : p.oversamplers)
    os->reset();
  for (auto& conv : p.converters)
    conv->reset();
}

void Processor::process(const float* in, float* out, int n) noexcept
{
  if (n <= 0)
    return;
  if (!impl_->active || impl_->in_ch != 1 || impl_->out_ch != 1)
  {
    std::fill(out, out + n, 0.0f);
    return;
  }
  const float* in_ptrs[kMaxIoChannels] = {in};
  float* out_ptrs[kMaxIoChannels] = {out};
  process_multi(in_ptrs, out_ptrs, n);
}

void Processor::process(const double* in, double* out, int n) noexcept
{
  if (n <= 0)
    return;
  if (!impl_->active || impl_->in_ch != 1 || impl_->out_ch != 1)
  {
    std::fill(out, out + n, 0.0);
    return;
  }
  const double* in_ptrs[kMaxIoChannels] = {in};
  double* out_ptrs[kMaxIoChannels] = {out};
  process_multi(in_ptrs, out_ptrs, n);
}

void Processor::process_multi(const float* const* in, float* const* out, int n) noexcept
{
  if (n <= 0)
    return;
  if (!impl_->active)
  {
    for (int oc = 0; oc < impl_->out_ch; ++oc)
      std::fill(out[oc], out[oc] + n, 0.0f);
    return;
  }
  const bool timed = impl_->monitoring || impl_->adaptive_on.load(std::memory_order_relaxed);
  const auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  engine_util::ScopedNoDenormals no_denormals;
  try
  {
    const float* in_slice[kMaxIoChannels] = {};
    float* out_slice[kMaxIoChannels] = {};
    for (int done = 0; done < n;)
    {
      const int m = std::min(n - done, impl_->max_block);
      for (int ic = 0; ic < impl_->in_ch; ++ic)
        in_slice[ic] = in[ic] + done;
      for (int oc = 0; oc < impl_->out_ch; ++oc)
        out_slice[oc] = out[oc] + done;
      impl_->run_multi(in_slice, out_slice, m);
      done += m;
    }
  }
  catch (...)
  {
    for (int oc = 0; oc < impl_->out_ch; ++oc)
      std::fill(out[oc], out[oc] + n, 0.0f);
  }
  if (timed)
    impl_->record(start, n);
}

void Processor::process_multi(const double* const* in, double* const* out, int n) noexcept
{
  if (n <= 0)
    return;
  if (!impl_->active)
  {
    for (int oc = 0; oc < impl_->out_ch; ++oc)
      std::fill(out[oc], out[oc] + n, 0.0);
    return;
  }
  const bool timed = impl_->monitoring || impl_->adaptive_on.load(std::memory_order_relaxed);
  const auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  engine_util::ScopedNoDenormals no_denormals;
  try
  {
    const float* fin[kMaxIoChannels] = {};
    float* fout[kMaxIoChannels] = {};
    for (int ic = 0; ic < impl_->in_ch; ++ic)
      fin[ic] = impl_->in_f[static_cast<std::size_t>(ic)].data();
    for (int oc = 0; oc < impl_->out_ch; ++oc)
      fout[oc] = impl_->out_f[static_cast<std::size_t>(oc)].data();

    for (int done = 0; done < n;)
    {
      const int m = std::min(n - done, impl_->max_block);
      for (int ic = 0; ic < impl_->in_ch; ++ic)
        convert_f64_to_f32_simd(in[ic] + done, impl_->in_f[static_cast<std::size_t>(ic)].data(), m);
      impl_->run_multi(fin, fout, m);
      for (int oc = 0; oc < impl_->out_ch; ++oc)
        convert_f32_to_f64_simd(impl_->out_f[static_cast<std::size_t>(oc)].data(), out[oc] + done, m);
      done += m;
    }
  }
  catch (...)
  {
    for (int oc = 0; oc < impl_->out_ch; ++oc)
      std::fill(out[oc], out[oc] + n, 0.0);
  }
  if (timed)
    impl_->record(start, n);
}

int Processor::latency_samples() const noexcept
{
  return impl_->latency;
}

Variant Processor::variant() const noexcept
{
  return static_cast<Variant>(impl_->variant.load(std::memory_order_relaxed));
}

const ModelInfo& Processor::model_info() const noexcept
{
  const ModelInfo* info = impl_->current_info.load(std::memory_order_acquire);
  return info ? *info : impl_->model->info();
}

SwapTicket Processor::Impl::make_ticket(std::shared_ptr<const Model> target, Variant wanted)
{
  Impl& p = *this;
  if (!p.prepared.load(std::memory_order_acquire))
    throw Error(ErrorCode::InvalidArgument, "prepare() must be called before prepare_swap()");
  if (!target)
    throw Error(ErrorCode::InvalidArgument, "the model is null");
  const double rate = target->info().sample_rate;
  if (std::lround(rate) != p.model_hz || std::fabs(rate - std::round(rate)) > 1e-3)
    throw Error(ErrorCode::Unsupported, "the new model was trained at " + std::to_string(rate) + " Hz, not at the " + std::to_string(p.model_hz) +
                                          " Hz of the running model; models of different sample rates cannot be swapped");
  if (target->info().in_channels != p.in_ch || target->info().out_channels != p.out_ch)
    throw Error(ErrorCode::Unsupported, "the new model has " + std::to_string(target->info().in_channels) + "->" +
                                          std::to_string(target->info().out_channels) + " channels, not " +
                                          std::to_string(p.in_ch) + "->" + std::to_string(p.out_ch));

  const std::uint64_t made_for = p.generation.load();
  const int phases = p.os_factor;
  const Variant use = usable_variant(*target, wanted);
  auto slot = std::make_unique<Slot>();
  slot->model = target;
  slot->variant = use;
  slot->num_engines = phases;
  // Build phase 0 first to query exact receptive field for prewarm/replay sizing.
  std::unique_ptr<A2Engine> probe;
  int target_rf = 0;
  bool need_prewarm = true;
  try
  {
    probe = target->impl_->make_engine_raw(use);
    target_rf = std::min(probe->prewarm_samples(), static_cast<int>(kHistoryCapacity / 2));
    need_prewarm = p.history_pos.load(std::memory_order_acquire) < static_cast<std::uint64_t>(target_rf);
    probe->reset(p.engine_block, need_prewarm);
  }
  catch (const std::invalid_argument& e)
  {
    throw Error(ErrorCode::InvalidArgument, e.what());
  }
  catch (const std::runtime_error& e)
  {
    throw Error(ErrorCode::CpuUnsupported, e.what());
  }
  slot->engines[0] = std::move(probe);
  for (int i = 1; i < phases; ++i)
    slot->engines[static_cast<std::size_t>(i)] = Impl::make_engine(*target, use, p.engine_block, need_prewarm);
  slot->generation = made_for;
  slot->owner = this;

  const std::uint64_t replay = static_cast<std::uint64_t>(target_rf + kReplayExtra);
  std::array<std::array<std::vector<float>, kMaxIoChannels>, kMaxPhases> local;
  for (int i = 0; i < phases; ++i)
    for (int ic = 0; ic < p.in_ch; ++ic)
      local[static_cast<std::size_t>(i)][static_cast<std::size_t>(ic)].resize(kHistoryCapacity);
  std::vector<float> sink(static_cast<std::size_t>(p.engine_block));
  auto copy_all = [&](std::uint64_t from, std::uint64_t to) {
    for (int i = 0; i < phases; ++i)
      for (int ic = 0; ic < p.in_ch; ++ic)
        if (!p.copy_history(i, ic, from, to, local[static_cast<std::size_t>(i)][static_cast<std::size_t>(ic)].data()))
          return false;
    return true;
  };
  std::uint64_t reached = 0;
  bool replayed = false;
  for (int attempt = 0; attempt < 8 && !replayed; ++attempt)
  {
    const std::uint64_t end = p.history_pos.load(std::memory_order_acquire);
    const std::uint64_t start = end > replay ? end - replay : 0;
    if (!copy_all(start, end))
      continue;
    for (int i = 0; i < phases; ++i)
      p.feed(*slot->engines[static_cast<std::size_t>(i)], local[static_cast<std::size_t>(i)], static_cast<std::size_t>(end - start), sink.data());
    reached = end;
    replayed = true;
  }
  if (!replayed)
    throw Error(ErrorCode::Unsupported, "could not get a consistent copy of the recent input; the audio thread is writing faster than it can be read");
  for (int round = 0; round < 16; ++round)
  {
    const std::uint64_t end = p.history_pos.load(std::memory_order_acquire);
    if (end - reached <= kCatchUpTarget)
      break;
    if (end - reached > kHistoryCapacity / 2 || !copy_all(reached, end))
      continue;
    for (int i = 0; i < phases; ++i)
      p.feed(*slot->engines[static_cast<std::size_t>(i)], local[static_cast<std::size_t>(i)], static_cast<std::size_t>(end - reached), sink.data());
    reached = end;
  }
  slot->history_end = reached;

  SwapTicket ticket;
  ticket.impl_ = std::make_unique<SwapTicket::Impl>();
  ticket.impl_->slot = std::move(slot);
  return ticket;
}

bool Processor::Impl::commit_ticket(SwapTicket&& ticket)
{
  Impl& p = *this;
  if (!ticket.impl_ || !ticket.impl_->slot)
    return false;
  Slot* s = ticket.impl_->slot.get();
  if (s->owner != this || s->generation != p.generation.load())
    return false;
  const std::uint64_t now = p.history_pos.load(std::memory_order_acquire);
  if (now < s->history_end || now - s->history_end > kCommitMaxGap)
    return false;
  std::shared_ptr<const Model> committed = s->model;
  Slot* replaced = p.pending.exchange(ticket.impl_->slot.release(), std::memory_order_acq_rel);
  delete replaced;
  control_model = std::move(committed);
  policy_downgraded = false;
  return true;
}

void Processor::Impl::run_policy()
{
  if (!adaptive_on.load() || !prepared.load(std::memory_order_acquire) || !control_model)
    return;
  if (!control_model->has(Variant::Lite) || !control_model->has(Variant::Full) || cost_ratio <= 0.0)
    return;
  if (pending.load(std::memory_order_acquire) || fading.load(std::memory_order_relaxed))
  {
    above_since.reset();
    below_since.reset();
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  const double load = load_ema.load(std::memory_order_relaxed);
  const Variant current = static_cast<Variant>(variant.load(std::memory_order_relaxed));
  auto held = [&](std::optional<std::chrono::steady_clock::time_point>& since, bool condition, double ms) {
    if (!condition)
    {
      since.reset();
      return false;
    }
    if (!since)
      since = now;
    return std::chrono::duration<double, std::milli>(now - *since).count() >= ms;
  };
  Variant target;
  if (current == Variant::Full)
  {
    below_since.reset();
    if (!held(above_since, load > adaptive.high_load, adaptive.down_after_ms))
      return;
    target = Variant::Lite;
  }
  else if (policy_downgraded)
  {
    above_since.reset();
    if (!held(below_since, load * cost_ratio < adaptive.low_load, adaptive.up_after_ms))
      return;
    target = Variant::Full;
  }
  else
    return;
  SwapTicket ticket = make_ticket(control_model, target);
  if (!commit_ticket(std::move(ticket)))
    return;
  policy_downgraded = (target == Variant::Lite);
  above_since.reset();
  below_since.reset();
  if (adaptive.on_switch)
    adaptive.on_switch(target);
}

SwapTicket Processor::prepare_swap(std::shared_ptr<const Model> model, Variant variant)
{
  return impl_->make_ticket(std::move(model), variant);
}

bool Processor::commit_swap(SwapTicket&& ticket)
{
  return impl_->commit_ticket(std::move(ticket));
}

void Processor::service()
{
  impl_->free_retired();
  try
  {
    impl_->run_policy();
  }
  catch (const Error&)
  {
  }
}

void Processor::set_adaptive(const AdaptiveConfig& config)
{
  Impl& p = *impl_;
  if (!p.prepared.load(std::memory_order_acquire))
    throw Error(ErrorCode::InvalidArgument, "prepare() must be called before set_adaptive()");
  validate_adaptive(config);
  if (config.enabled)
    p.cost_ratio = Impl::measure_cost_ratio(*p.control_model);
  p.adaptive = config;
  p.ema_tau_ns.store(config.smoothing_ms * 1e6, std::memory_order_relaxed);
  p.above_since.reset();
  p.below_since.reset();
  p.adaptive_on.store(config.enabled);
}

double Processor::smoothed_load() const noexcept
{
  return impl_->load_ema.load(std::memory_order_relaxed);
}

bool Processor::swap_busy() const noexcept
{
  return impl_->pending.load(std::memory_order_acquire) != nullptr || impl_->fading.load(std::memory_order_relaxed);
}

std::uint64_t Processor::swaps_completed() const noexcept
{
  return impl_->completed.load(std::memory_order_relaxed);
}

std::uint64_t Processor::swaps_dropped() const noexcept
{
  return impl_->dropped.load(std::memory_order_relaxed);
}

PerfStats Processor::stats() const noexcept
{
  return impl_->monitor.snapshot();
}

void Processor::reset_stats() noexcept
{
  impl_->monitor.reset();
}
} // namespace namturbo
