#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <flashinfer/attention/scheduler.cuh>
#include "decode/schedulers.cuh"
#include "decode/trace_loader.hpp"
#include "decode/unified_tc_inner.cuh"

#define CUDA_CHECK(...)                                                      \
  do {                                                                       \
    cudaError_t err__ = (__VA_ARGS__);                                       \
    if (err__ != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(err__));                               \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

namespace {

constexpr uint32_t kLayers = 36;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kPhysKvHeads = 8;
constexpr uint32_t kGroupSize = 4;  // Qwen3-4B native GQA (32 QO / 8 KV)
constexpr uint32_t kPageSize = 16;
constexpr uint32_t kTcMaxGrid = 72;
constexpr size_t kL2FlushBytes = 64ULL * 1024 * 1024;

__global__ void FlushL2Kernel(uint4* __restrict__ buf, size_t n_vec4, uint32_t seed) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 val = make_uint4(seed, seed + 1U, seed + 2U, seed + 3U);
  for (size_t i = tid; i < n_vec4; i += stride) buf[i] = val;
}

struct LayerGeom {
  uint32_t R = 0;
  uint32_t H_kv = 0;
  uint32_t total_pages = 0;
  uint64_t total_tokens = 0;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
};

struct LayerGpu {
  half *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *o_d = nullptr;
  int32_t *indptr_d = nullptr, *indices_d = nullptr, *last_len_d = nullptr, *qo_indptr_d = nullptr;
  bool owns_kv = true;
};

LayerGeom BuildReqLayer(const std::vector<int32_t>& lens, uint32_t seed) {
  LayerGeom g;
  g.R = static_cast<uint32_t>(lens.size());
  g.H_kv = kPhysKvHeads;
  g.seq_lens = lens;
  g.kv_indptr.assign(g.R + 1, 0);
  g.kv_last_page_len.assign(g.R, kPageSize);
  for (uint32_t r = 0; r < g.R; ++r) {
    int32_t len = std::max(1, lens[r]);
    g.total_tokens += static_cast<uint64_t>(len);
    int32_t pages = (len + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
    g.kv_indptr[r + 1] = g.kv_indptr[r] + pages;
    int32_t rem = len % static_cast<int32_t>(kPageSize);
    g.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(kPageSize) : rem;
  }
  g.total_pages = static_cast<uint32_t>(g.kv_indptr.back());
  g.kv_indices.resize(g.total_pages);
  std::iota(g.kv_indices.begin(), g.kv_indices.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(g.kv_indices.begin(), g.kv_indices.end(), rng);
  return g;
}

LayerGeom BuildGroupVarlenLayer(const kv_trace::LoadedTrace& tr, uint32_t layer_idx,
                                uint32_t B, uint32_t seed) {
  const auto& lvec = tr.layers[layer_idx];
  const uint32_t num_prompts = static_cast<uint32_t>(lvec.size()) / kPhysKvHeads;
  const uint32_t offset = (num_prompts >= 32U) ? (num_prompts / 2U) : 0U;

  LayerGeom g;
  g.R = B * kPhysKvHeads;
  g.H_kv = 1;
  g.seq_lens.resize(g.R);
  g.kv_indptr.assign(g.R + 1, 0);
  g.kv_last_page_len.assign(g.R, kPageSize);

  for (uint32_t b = 0; b < B; ++b) {
    const uint32_t p = (offset + b) % num_prompts;
    for (uint32_t h = 0; h < kPhysKvHeads; ++h) {
      uint32_t r = b * kPhysKvHeads + h;
      int32_t len = std::max(1, lvec[p * kPhysKvHeads + h]);
      g.seq_lens[r] = len;
      g.total_tokens += static_cast<uint64_t>(len);
      int32_t pages = (len + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
      g.kv_indptr[r + 1] = g.kv_indptr[r] + pages;
      int32_t rem = len % static_cast<int32_t>(kPageSize);
      g.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(kPageSize) : rem;
    }
  }

  uint32_t max_hp = 0;
  for (uint32_t h = 0; h < kPhysKvHeads; ++h) {
    uint32_t hp = 0;
    for (uint32_t b = 0; b < B; ++b) {
      uint32_t r = b * kPhysKvHeads + h;
      hp += static_cast<uint32_t>(g.kv_indptr[r + 1] - g.kv_indptr[r]);
    }
    max_hp = std::max(max_hp, hp);
  }
  g.total_pages = max_hp * kPhysKvHeads;
  g.kv_indices.resize(static_cast<size_t>(g.kv_indptr.back()));
  std::mt19937 rng(seed);
  std::vector<int32_t> perm(max_hp);
  for (uint32_t h = 0; h < kPhysKvHeads; ++h) {
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    size_t cur = 0;
    for (uint32_t b = 0; b < B; ++b) {
      uint32_t r = b * kPhysKvHeads + h;
      for (int32_t idx = g.kv_indptr[r]; idx < g.kv_indptr[r + 1]; ++idx) {
        g.kv_indices[idx] = perm[cur++] * static_cast<int32_t>(kPhysKvHeads) + static_cast<int32_t>(h);
      }
    }
  }
  return g;
}

struct BenchRow {
  std::string workload;
  uint32_t B;
  uint32_t banks;
  uint64_t total_kv_tokens_36l;
  std::string alg;
  double total_ms;
  double per_layer_us;
};

void RunWorkload(const std::string& wl_name, uint32_t B, std::vector<BenchRow>& out_rows) {
  static const auto tr_ada = kv_trace::LoadTraceFile("traces/adakv_qwen3_4b.trace");
  static const auto tr_tw4 = kv_trace::LoadTraceFile("traces/twilight_g4_qwen3_4b.trace");
  static const auto tr_lb2 = kv_trace::LoadTraceFile("traces/longbench_v2_twilight_g4_qwen3_4b.trace");

  std::vector<LayerGeom> geoms(kLayers);
  uint64_t sum_tokens_36l = 0;
  for (uint32_t l = 0; l < kLayers; ++l) {
    const uint32_t seed = 7700U + l * 31U + B * 17U;
    if (wl_name == "Uniform_2048") {
      geoms[l] = BuildReqLayer(std::vector<int32_t>(B, 2048), seed);
    } else if (wl_name == "Extreme_Outlier") {
      std::vector<int32_t> lens(B, 128);
      lens[0] = 32768;
      geoms[l] = BuildReqLayer(lens, seed);
    } else if (wl_name == "AdaKV_Real") {
      geoms[l] = BuildGroupVarlenLayer(tr_ada, l, B, seed);
    } else if (wl_name == "Twilight_Real") {
      geoms[l] = BuildGroupVarlenLayer(tr_tw4, l, B, seed);
    } else {
      geoms[l] = BuildGroupVarlenLayer(tr_lb2, l, B, seed);
    }
    sum_tokens_36l += geoms[l].total_tokens;
  }

  constexpr size_t kFloatWsBytes = 128ULL * 1024 * 1024;
  constexpr size_t kIntWsBytes = 16ULL * 1024 * 1024;
  constexpr size_t kMaxTasks = 16384;
  constexpr size_t kMaxRows = 4096;
  const uint32_t R = geoms[0].R;
  const uint32_t H_kv = geoms[0].H_kv;
  const uint32_t H_qo = H_kv * kGroupSize;
  const uint32_t ctas_per_head = std::max(1U, kTcMaxGrid / H_kv);

  uint4* l2_flush_d = nullptr;
  void *float_ws_d = nullptr, *int_ws_d = nullptr, *int_ws_pinned_h = nullptr;
  half *tmp_v_d = nullptr;
  float *tmp_s_d = nullptr;
  kv_sched::SimtTask *tasks_d = nullptr, *tasks_pinned_h = nullptr;
  int32_t *slot_indptr_d = nullptr, *slot_indptr_pinned_h = nullptr;
  uint32_t* num_tasks_d = nullptr;
  int32_t *indptr_pinned_h = nullptr, *last_len_pinned_h = nullptr;

  CUDA_CHECK(cudaMalloc(&l2_flush_d, kL2FlushBytes));
  CUDA_CHECK(cudaMalloc(&float_ws_d, kFloatWsBytes));
  CUDA_CHECK(cudaMalloc(&int_ws_d, kIntWsBytes));
  CUDA_CHECK(cudaMallocHost(&int_ws_pinned_h, kIntWsBytes));
  CUDA_CHECK(cudaMalloc(&tmp_v_d, kMaxTasks * H_qo * kHeadDim * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&tmp_s_d, kMaxTasks * H_qo * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&tasks_d, kMaxTasks * sizeof(kv_sched::SimtTask)));
  CUDA_CHECK(cudaMallocHost(&tasks_pinned_h, kMaxTasks * sizeof(kv_sched::SimtTask)));
  CUDA_CHECK(cudaMalloc(&slot_indptr_d, (kMaxRows + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&slot_indptr_pinned_h, (kMaxRows + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&num_tasks_d, sizeof(uint32_t)));
  CUDA_CHECK(cudaMallocHost(&indptr_pinned_h, (kMaxRows + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&last_len_pinned_h, kMaxRows * sizeof(int32_t)));

  std::vector<int32_t> qo_indptr_h(R + 1);
  std::iota(qo_indptr_h.begin(), qo_indptr_h.end(), 0);
  int32_t* qo_indptr_d = nullptr;
  CUDA_CHECK(cudaMalloc(&qo_indptr_d, qo_indptr_h.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMemcpy(qo_indptr_d, qo_indptr_h.data(), qo_indptr_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  std::vector<LayerGpu> gpus(kLayers);
  std::mt19937 rng(9900U + B);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  // 1) Allocate per-layer Q, O, and metadata first
  for (uint32_t l = 0; l < kLayers; ++l) {
    const auto& g = geoms[l];
    const size_t q_elems = static_cast<size_t>(R) * H_qo * kHeadDim;
    CUDA_CHECK(cudaMalloc(&gpus[l].q_d, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&gpus[l].o_d, q_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&gpus[l].indptr_d, g.kv_indptr.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&gpus[l].indices_d, g.kv_indices.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&gpus[l].last_len_d, g.kv_last_page_len.size() * sizeof(int32_t)));
    gpus[l].qo_indptr_d = qo_indptr_d;

    std::vector<half> q_h(q_elems);
    for (auto& x : q_h) x = __float2half(nd(rng));
    CUDA_CHECK(cudaMemcpy(gpus[l].q_d, q_h.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gpus[l].indptr_d, g.kv_indptr.data(), g.kv_indptr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gpus[l].indices_d, g.kv_indices.data(), g.kv_indices.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gpus[l].last_len_d, g.kv_last_page_len.data(), g.kv_last_page_len.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  }

  // 2) Check remaining free VRAM and pick max banks <= 36 that safely fits
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const size_t headroom = 1280ULL * 1024 * 1024;
  const size_t usable_b = (free_b > headroom) ? (free_b - headroom) : (free_b / 2);

  uint32_t banks = 1;
  std::vector<uint32_t> bank_pages(kLayers, 0);
  for (uint32_t cand = kLayers; cand >= 1; --cand) {
    std::vector<uint32_t> bp(cand, 0);
    for (uint32_t l = 0; l < kLayers; ++l) {
      bp[l % cand] = std::max(bp[l % cand], geoms[l].total_pages);
    }
    size_t needed = 0;
    for (uint32_t b = 0; b < cand; ++b) {
      needed += static_cast<size_t>(bp[b]) * H_kv * kPageSize * kHeadDim * 4ULL;
    }
    if (needed <= usable_b || cand == 1) {
      banks = cand;
      bank_pages = std::move(bp);
      break;
    }
  }

  // 3) Allocate each KV bank sized to max_pages of layers mapped to it
  for (uint32_t l = 0; l < kLayers; ++l) {
    if (l < banks) {
      const size_t kv_elems = static_cast<size_t>(bank_pages[l]) * H_kv * kPageSize * kHeadDim;
      CUDA_CHECK(cudaMalloc(&gpus[l].k_d, kv_elems * sizeof(half)));
      CUDA_CHECK(cudaMalloc(&gpus[l].v_d, kv_elems * sizeof(half)));
      std::vector<half> buf(kv_elems);
      for (auto& x : buf) x = __float2half(nd(rng));
      CUDA_CHECK(cudaMemcpy(gpus[l].k_d, buf.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
      for (auto& x : buf) x = __float2half(nd(rng));
      CUDA_CHECK(cudaMemcpy(gpus[l].v_d, buf.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
      gpus[l].owns_kv = true;
    } else {
      gpus[l].k_d = gpus[l % banks].k_d;
      gpus[l].v_d = gpus[l % banks].v_d;
      gpus[l].owns_kv = false;
    }
  }

  using Params = flashinfer::BatchPrefillPagedParams<half, half, half, int32_t>;
  using Variant = flashinfer::DefaultAttention<false, false, false, false>;
  constexpr flashinfer::PosEncodingMode kPosMode = flashinfer::PosEncodingMode::kNone;
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  auto make_params = [&](uint32_t l) {
    flashinfer::paged_kv_t<half, int32_t> pkv(
        H_kv, kPageSize, kHeadDim, R, flashinfer::QKVLayout::kHND,
        gpus[l].k_d, gpus[l].v_d, gpus[l].indices_d, gpus[l].indptr_d, gpus[l].last_len_d);
    return Params(gpus[l].q_d, pkv, nullptr, gpus[l].qo_indptr_d, nullptr, nullptr,
                  gpus[l].o_d, nullptr, nullptr, H_qo,
                  static_cast<int32_t>(H_qo * kHeadDim), static_cast<int32_t>(kHeadDim),
                  -1, 0.0f, sm_scale, 1.0f, 1e4f);
  };

  auto time_36l = [&](const std::string& alg_name, auto&& step_fn) {
    constexpr int kWarm = 5, kIters = 20;
    for (int i = 0; i < kWarm; ++i) {
      FlushL2Kernel<<<256, 256>>>(l2_flush_d, kL2FlushBytes / 16, i + 1U);
      CUDA_CHECK(cudaDeviceSynchronize());
      step_fn(0);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    double sum_ms = 0.0;
    for (int i = 0; i < kIters; ++i) {
      FlushL2Kernel<<<256, 256>>>(l2_flush_d, kL2FlushBytes / 16, 100U + i);
      CUDA_CHECK(cudaDeviceSynchronize());
      auto t0 = std::chrono::steady_clock::now();
      step_fn(0);
      CUDA_CHECK(cudaDeviceSynchronize());
      auto t1 = std::chrono::steady_clock::now();
      sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    double avg_ms = sum_ms / kIters;
    double per_l_us = (avg_ms * 1000.0) / kLayers;
    std::printf("%-14s B=%2u banks=%2u/36 | %-22s | 36L=%6.3f ms (%6.1f us/layer)\n",
                wl_name.c_str(), B, banks, alg_name.c_str(), avg_ms, per_l_us);
    out_rows.push_back({wl_name, B, banks, sum_tokens_36l, alg_name, avg_ms, per_l_us});
  };

  // 1) FlashInfer_Prefill (Dynamic CPU plan per layer)
  time_36l("FlashInfer_Prefill_Dyn", [&](cudaStream_t stream) {
    flashinfer::PrefillPlanInfo p_plan;
    for (uint32_t l = 0; l < kLayers; ++l) {
      CUDA_CHECK(cudaMemcpyAsync(indptr_pinned_h, gpus[l].indptr_d, (R + 1) * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(last_len_pinned_h, gpus[l].last_len_d, R * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(flashinfer::PrefillPlan<int32_t>(
          float_ws_d, kFloatWsBytes, int_ws_d, int_ws_pinned_h, kIntWsBytes, p_plan,
          qo_indptr_h.data(), indptr_pinned_h, R, R, H_qo, H_kv, kHeadDim, kHeadDim, kPageSize,
          false, 2, -1, -1, false, 0, 1, false, stream, 2));
      Params p = make_params(l);
      p.padded_batch_size = static_cast<uint32_t>(p_plan.padded_batch_size);
      p.max_total_num_rows = static_cast<uint32_t>(p_plan.total_num_rows);
      p.request_indices = flashinfer::GetPtrFromBaseOffset<int32_t>(int_ws_d, p_plan.request_indices_offset);
      p.qo_tile_indices = flashinfer::GetPtrFromBaseOffset<int32_t>(int_ws_d, p_plan.qo_tile_indices_offset);
      p.kv_tile_indices = flashinfer::GetPtrFromBaseOffset<int32_t>(int_ws_d, p_plan.kv_tile_indices_offset);
      p.o_indptr = flashinfer::GetPtrFromBaseOffset<int32_t>(int_ws_d, p_plan.o_indptr_offset);
      p.kv_chunk_size_ptr = flashinfer::GetPtrFromBaseOffset<int32_t>(int_ws_d, p_plan.kv_chunk_size_ptr_offset);
      half* tv = nullptr; float* ts = nullptr;
      if (p_plan.split_kv) {
        p.merge_indptr = flashinfer::GetPtrFromBaseOffset<int32_t>(int_ws_d, p_plan.merge_indptr_offset);
        tv = flashinfer::GetPtrFromBaseOffset<half>(float_ws_d, p_plan.v_offset);
        ts = flashinfer::GetPtrFromBaseOffset<float>(float_ws_d, p_plan.s_offset);
      }
      CUDA_CHECK((flashinfer::BatchPrefillWithPagedKVCacheDispatched<
                  true, 16, kHeadDim, kHeadDim, kPosMode, false,
                  flashinfer::MaskMode::kNone, false, Variant, Params>(p, tv, ts, false, stream)));
    }
  });

  // 2) Sort_LPT_TC (Dynamic D2H + CPU sort per layer)
  std::vector<int32_t> dyn_lens(R), order(R);
  std::vector<kv_sched::SimtTask> tasks_h;
  time_36l("Sort_LPT_TC_Dyn", [&](cudaStream_t stream) {
    for (uint32_t l = 0; l < kLayers; ++l) {
      CUDA_CHECK(cudaMemcpyAsync(indptr_pinned_h, gpus[l].indptr_d, (R + 1) * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(last_len_pinned_h, gpus[l].last_len_d, R * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (uint32_t r = 0; r < R; ++r) {
        int32_t pages = indptr_pinned_h[r + 1] - indptr_pinned_h[r];
        dyn_lens[r] = (pages > 0) ? ((pages - 1) * static_cast<int32_t>(kPageSize) + last_len_pinned_h[r]) : 0;
      }
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return dyn_lens[a] > dyn_lens[b]; });
      tasks_h.clear();
      for (int32_t r : order) tasks_h.push_back({r, 0U, static_cast<uint32_t>(dyn_lens[r]), -1});
      std::copy(tasks_h.begin(), tasks_h.end(), tasks_pinned_h);
      CUDA_CHECK(cudaMemcpyAsync(tasks_d, tasks_h.size() ? tasks_pinned_h : nullptr,
                                 tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice, stream));
      Params p = make_params(l);
      CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<
                  true, 16, kHeadDim, kHeadDim, kPosMode, false,
                  flashinfer::MaskMode::kNone, false, Variant, Params>(
          p, tasks_d, R, nullptr, tmp_v_d, tmp_s_d, nullptr, false, stream)));
    }
  });

  // 3) Host_MP_TC (Dynamic D2H + CPU Merge-Path per layer)
  std::vector<int32_t> slot_indptr_h;
  time_36l("Host_MP_TC_Dyn", [&](cudaStream_t stream) {
    std::vector<int32_t> dyn_indptr(R + 1);
    for (uint32_t l = 0; l < kLayers; ++l) {
      CUDA_CHECK(cudaMemcpyAsync(indptr_pinned_h, gpus[l].indptr_d, (R + 1) * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(last_len_pinned_h, gpus[l].last_len_d, R * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::copy(indptr_pinned_h, indptr_pinned_h + R + 1, dyn_indptr.begin());
      for (uint32_t r = 0; r < R; ++r) {
        int32_t pages = dyn_indptr[r + 1] - dyn_indptr[r];
        dyn_lens[r] = (pages > 0) ? ((pages - 1) * static_cast<int32_t>(kPageSize) + last_len_pinned_h[r]) : 0;
      }
      int32_t slots = 0;
      kv_sched::BuildHostMergePathPlan(dyn_indptr, dyn_lens, kPageSize, ctas_per_head, tasks_h, slot_indptr_h, slots);
      std::copy(tasks_h.begin(), tasks_h.end(), tasks_pinned_h);
      CUDA_CHECK(cudaMemcpyAsync(tasks_d, tasks_pinned_h, tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice, stream));
      if (slots > 0) {
        std::copy(slot_indptr_h.begin(), slot_indptr_h.end(), slot_indptr_pinned_h);
        CUDA_CHECK(cudaMemcpyAsync(slot_indptr_d, slot_indptr_pinned_h, slot_indptr_h.size() * 4, cudaMemcpyHostToDevice, stream));
      }
      Params p = make_params(l);
      CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<
                  true, 16, kHeadDim, kHeadDim, kPosMode, false,
                  flashinfer::MaskMode::kNone, false, Variant, Params>(
          p, tasks_d, static_cast<uint32_t>(tasks_h.size()), nullptr, tmp_v_d, tmp_s_d, slot_indptr_d, slots > 0, stream)));
    }
  });

  // 4) Dev_MP_TC (Eager 36L + Single 36-Layer CUDAGraph!)
  auto launch_dev_mp_36l = [&](cudaStream_t stream) {
    for (uint32_t l = 0; l < kLayers; ++l) {
      kv_sched::OnDeviceMergePathPlanKernel<<<1, 512, 0, stream>>>(
          gpus[l].indptr_d, R, kPageSize, ctas_per_head, tasks_d, slot_indptr_d, num_tasks_d);
      Params p = make_params(l);
      CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<
                  true, 16, kHeadDim, kHeadDim, kPosMode, false,
                  flashinfer::MaskMode::kNone, false, Variant, Params>(
          p, tasks_d, R + ctas_per_head * 2U, num_tasks_d, tmp_v_d, tmp_s_d, slot_indptr_d, true, stream)));
    }
  };

  time_36l("Dev_MP_TC_Eager", [&](cudaStream_t stream) { launch_dev_mp_36l(stream); });

  // Capture all 36 layers of Dev_MP_TC into ONE CUDAGraph
  cudaStream_t cap_s = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking));
  launch_dev_mp_36l(cap_s);
  CUDA_CHECK(cudaStreamSynchronize(cap_s));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
  launch_dev_mp_36l(cap_s);
  CUDA_CHECK(cudaStreamEndCapture(cap_s, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));

  time_36l("Dev_MP_TC_CUDAGraph", [&](cudaStream_t) {
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_s));
    CUDA_CHECK(cudaStreamSynchronize(cap_s));
  });

  CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
  CUDA_CHECK(cudaStreamDestroy(cap_s));

  for (uint32_t l = 0; l < kLayers; ++l) {
    CUDA_CHECK(cudaFree(gpus[l].q_d));
    CUDA_CHECK(cudaFree(gpus[l].o_d));
    CUDA_CHECK(cudaFree(gpus[l].indptr_d));
    CUDA_CHECK(cudaFree(gpus[l].indices_d));
    CUDA_CHECK(cudaFree(gpus[l].last_len_d));
    if (gpus[l].owns_kv) {
      CUDA_CHECK(cudaFree(gpus[l].k_d));
      CUDA_CHECK(cudaFree(gpus[l].v_d));
    }
  }
  CUDA_CHECK(cudaFree(qo_indptr_d));
  CUDA_CHECK(cudaFree(l2_flush_d));
  CUDA_CHECK(cudaFree(float_ws_d));
  CUDA_CHECK(cudaFree(int_ws_d));
  CUDA_CHECK(cudaFreeHost(int_ws_pinned_h));
  CUDA_CHECK(cudaFree(tmp_v_d));
  CUDA_CHECK(cudaFree(tmp_s_d));
  CUDA_CHECK(cudaFree(tasks_d));
  CUDA_CHECK(cudaFreeHost(tasks_pinned_h));
  CUDA_CHECK(cudaFree(slot_indptr_d));
  CUDA_CHECK(cudaFreeHost(slot_indptr_pinned_h));
  CUDA_CHECK(cudaFree(num_tasks_d));
  CUDA_CHECK(cudaFreeHost(indptr_pinned_h));
  CUDA_CHECK(cudaFreeHost(last_len_pinned_h));
}

}  // namespace

int main() {
  std::printf("=== Plan A Step A2: 36-Layer (L0..L35) Qwen3-4B (g=4) Attention + Plan Replay ===\n");
  std::vector<BenchRow> rows;
  for (const char* wl : {"Uniform_2048", "Extreme_Outlier", "AdaKV_Real", "Twilight_Real", "LBv2_Twilight"}) {
    for (uint32_t b : {4U, 16U, 64U}) {
      RunWorkload(wl, b, rows);
    }
    std::printf("--------------------------------------------------------------------------\n");
  }

  std::ofstream ofs("results/qwen3_4b_36layer_attn.csv");
  ofs << "Workload,B,KV_Banks,Total_KV_Tokens_36L,Alg,Total_36L_ms,Per_Layer_us\n";
  for (const auto& r : rows) {
    ofs << r.workload << "," << r.B << "," << r.banks << "," << r.total_kv_tokens_36l
        << "," << r.alg << "," << r.total_ms << "," << r.per_layer_us << "\n";
  }
  std::printf("Saved -> results/qwen3_4b_36layer_attn.csv\n");
  return 0;
}