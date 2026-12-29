// Immutable, 32-byte aligned prepacked A2 weights shared across processors and oversampling phases.
// Header-only and free of AVX2 intrinsics so Model::load() stays safe on CPUs without AVX2/FMA.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>

#include "a2_weights.h"
#include "engine_util.h"

namespace namturbo
{
#if defined(_MSC_VER)
  #pragma warning(push)
  #pragma warning(disable : 4324) // structure padded due to alignas(64)
#endif
struct alignas(64) PackedA2FullLayer
{
  alignas(64) float l1x1[64] = {};
  alignas(32) float conv_b[8] = {};
  alignas(32) float l1x1_b[8] = {};
  alignas(32) float mixin[kMaxIoChannels][8] = {};
  engine_util::AlignedFloats W; // K*64: [tap][in][out], 64-byte aligned
  int K = 0, D = 0, lookback = 0;
};

struct alignas(64) PackedA2Full
{
  alignas(64) float head_w[kMaxIoChannels][kHeadK][8] = {};
  alignas(32) float rechannel[kMaxIoChannels][8] = {};
  float head_b[kMaxIoChannels] = {};
  float head_scale = 0.0f;
  int in_channels = 1, out_channels = 1;
  std::array<PackedA2FullLayer, kLayers> layers{};
};
#if defined(_MSC_VER)
  #pragma warning(pop)
#endif

#if defined(_MSC_VER)
  #pragma warning(push)
  #pragma warning(disable : 4324) // structure padded due to alignas(64)
#endif
struct alignas(64) PackedA2LiteLayer
{
  static constexpr int C = 3;
  static constexpr int kMaxTaps = 15;
  int K = 0, D = 0, lookback = 0;
  float W[kMaxTaps * C * C + 4] = {}; // [tap][in][out] (used by AVX2)
  float conv_b[C] = {}, mixin[kMaxIoChannels][C] = {}, l1x1[C * C] = {}, l1x1_b[C] = {};
  alignas(16) float W_pad4[kMaxTaps][C][4] = {}; // [tap][in][out_0..2, 0] (16B-aligned NEON loads)
  alignas(16) float l1x1_t[C][4] = {};           // [out][in_0..2, 0] (transposed 16B-aligned NEON loads)
};

struct alignas(64) PackedA2Lite
{
  static constexpr int C = 3;
  int in_channels = 1, out_channels = 1;
  float rechannel[kMaxIoChannels][C] = {};
  std::array<PackedA2LiteLayer, kLayers> layers{};
  float head_w[kMaxIoChannels][kHeadK][C] = {};
  alignas(16) float head_w_pad4[kMaxIoChannels][kHeadK][4] = {}; // [oc][tap][ch_0..2, 0]
  float head_b[kMaxIoChannels] = {};
  float head_scale = 0.0f;
};
#if defined(_MSC_VER)
  #pragma warning(pop)
#endif

inline std::shared_ptr<const PackedA2Full> pack_a2_full(const A2Weights& w)
{
  if (w.channels != 8)
    throw std::invalid_argument("pack_a2_full: A2-Full (8 channels) only");
  if (w.in_channels < 1 || w.in_channels > kMaxIoChannels || w.out_channels < 1 || w.out_channels > kMaxIoChannels)
    throw std::invalid_argument("pack_a2_full: io channels out of range");
  std::shared_ptr<PackedA2Full> p(new PackedA2Full());
  p->in_channels = w.in_channels;
  p->out_channels = w.out_channels;
  for (int ic = 0; ic < w.in_channels; ++ic)
    std::copy(w.rechannel[ic].begin(), w.rechannel[ic].begin() + 8, p->rechannel[ic]);
  for (int l = 0; l < kLayers; ++l)
  {
    const A2Layer& src = w.layers[l];
    PackedA2FullLayer& L = p->layers[l];
    L.K = src.k;
    L.D = src.d;
    L.lookback = (src.k - 1) * src.d;
    L.W.assign_zero(static_cast<std::size_t>(src.k) * 64);
    std::copy(src.conv.begin(), src.conv.end(), L.W.data());
    std::copy(src.conv_b.begin(), src.conv_b.begin() + 8, L.conv_b);
    for (int ic = 0; ic < w.in_channels; ++ic)
      std::copy(src.mixin[ic].begin(), src.mixin[ic].begin() + 8, L.mixin[ic]);
    std::copy(src.l1x1.begin(), src.l1x1.end(), L.l1x1);
    std::copy(src.l1x1_b.begin(), src.l1x1_b.begin() + 8, L.l1x1_b);
  }
  for (int oc = 0; oc < w.out_channels; ++oc)
  {
    for (int k = 0; k < kHeadK; ++k)
      std::copy(w.head_w[oc][k].begin(), w.head_w[oc][k].begin() + 8, p->head_w[oc][k]);
    p->head_b[oc] = w.head_b[oc];
  }
  p->head_scale = w.head_scale;
  return p;
}

inline std::shared_ptr<const PackedA2Lite> pack_a2_lite(const A2Weights& w)
{
  constexpr int C = PackedA2Lite::C;
  if (w.channels != C)
    throw std::invalid_argument("pack_a2_lite: A2-Lite (3 channels) only");
  if (w.in_channels < 1 || w.in_channels > kMaxIoChannels || w.out_channels < 1 || w.out_channels > kMaxIoChannels)
    throw std::invalid_argument("pack_a2_lite: io channels out of range");
  std::shared_ptr<PackedA2Lite> p(new PackedA2Lite());
  p->in_channels = w.in_channels;
  p->out_channels = w.out_channels;
  for (int ic = 0; ic < w.in_channels; ++ic)
    std::copy(w.rechannel[ic].begin(), w.rechannel[ic].begin() + C, p->rechannel[ic]);
  for (int l = 0; l < kLayers; ++l)
  {
    const A2Layer& src = w.layers[l];
    PackedA2LiteLayer& L = p->layers[l];
    if (src.k > PackedA2LiteLayer::kMaxTaps || src.conv.size() != static_cast<std::size_t>(src.k) * C * C)
      throw std::invalid_argument("pack_a2_lite: unexpected layer shape");
    L.K = src.k;
    L.D = src.d;
    L.lookback = (src.k - 1) * src.d;
    std::copy(src.conv.begin(), src.conv.end(), L.W);
    for (int k = 0; k < src.k; ++k)
      for (int i = 0; i < C; ++i)
        for (int o = 0; o < C; ++o)
          L.W_pad4[k][i][o] = src.conv[static_cast<std::size_t>(k * C * C + i * C + o)];
    std::copy(src.conv_b.begin(), src.conv_b.begin() + C, L.conv_b);
    for (int ic = 0; ic < w.in_channels; ++ic)
      std::copy(src.mixin[ic].begin(), src.mixin[ic].begin() + C, L.mixin[ic]);
    std::copy(src.l1x1.begin(), src.l1x1.begin() + C * C, L.l1x1);
    for (int o = 0; o < C; ++o)
      for (int i = 0; i < C; ++i)
        L.l1x1_t[o][i] = src.l1x1[static_cast<std::size_t>(i * C + o)];
    std::copy(src.l1x1_b.begin(), src.l1x1_b.begin() + C, L.l1x1_b);
  }
  for (int oc = 0; oc < w.out_channels; ++oc)
  {
    for (int k = 0; k < kHeadK; ++k)
    {
      std::copy(w.head_w[oc][k].begin(), w.head_w[oc][k].begin() + C, p->head_w[oc][k]);
      for (int c = 0; c < C; ++c)
        p->head_w_pad4[oc][k][c] = w.head_w[oc][k][static_cast<std::size_t>(c)];
    }
    p->head_b[oc] = w.head_b[oc];
  }
  p->head_scale = w.head_scale;
  return p;
}
} // namespace namturbo
