#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <nvbench/nvbench.cuh>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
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

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kPhysicalKvHeads = 8;
constexpr uint32_t kPageSize = 16;
constexpr uint32_t kTcMaxGrid = 72;  // 2 CTAs/SM x 36 SMs for TC16 prefill.cuh on sm_120
constexpr size_t kL2FlushBytes = 64ULL * 1024 * 1024;

bool& g_skip_verify() {
  static bool v = false;
  return v;
}

void parse_custom_args(std::vector<std::string>& args) {
  for (auto it = args.begin(); it != args.end();) {
    if (*it == "--skip-verify") {
      g_skip_verify() = true;
      it = args.erase(it);
    } else {
      ++it;
    }
  }
}

__global__ void FlushL2Kernel(uint4* __restrict__ buf, size_t n_vec4, uint32_t seed) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 val = make_uint4(seed, seed + 1U, seed + 2U, seed + 3U);
  for (size_t i = tid; i < n_vec4; i += stride) buf[i] = val;
}

inline void FlushL2(uint4* flush_d, uint32_t seed, cudaStream_t stream) {
  constexpr size_t n_vec4 = kL2FlushBytes / sizeof(uint4);
  FlushL2Kernel<<<256, 256, 0, stream>>>(flush_d, n_vec4, seed);
}

enum class TcAlg {
  FlashInferPrefill,
  TangramAotTc,
  SortLptTc,
  HostMpTc,
  HostMpSnapTc,
  DevMpTc,
};

TcAlg ParseAlg(const std::string& s) {
  if (s == "FlashInfer_Prefill") return TcAlg::FlashInferPrefill;
  if (s == "Tangram_AOT_TC")     return TcAlg::TangramAotTc;
  if (s == "Sort_LPT_TC")        return TcAlg::SortLptTc;
  if (s == "Host_MP_TC")         return TcAlg::HostMpTc;
  if (s == "Host_MP_Snap_TC")    return TcAlg::HostMpSnapTc;
  if (s == "Dev_MP_TC")          return TcAlg::DevMpTc;
  throw std::runtime_error("Unknown Alg: " + s);
}

struct PagedWorkload {
  std::string key;
  uint32_t batch_size = 0;
  uint32_t num_rows = 0;
  uint32_t num_kv_heads = 0;
  uint32_t group_size = 1;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
  std::vector<double> offline_head_ratios;
  uint32_t total_pages = 0;
  uint64_t total_tokens = 0;
  std::vector<half> q_h;
  std::vector<half> k_pages_h;
  std::vector<half> v_pages_h;
  std::vector<float> o_ref_h;
  bool has_ref = false;
};

std::vector<double> ComputeOfflineHeadRatios(const kv_trace::LoadedTrace& tr,
                                             uint32_t calib_layer, uint32_t h_kv) {
  const auto& lvec = tr.layers[calib_layer];
  const uint32_t num_prompts = static_cast<uint32_t>(lvec.size()) / h_kv;
  const uint32_t pilot_n = std::max(1U, num_prompts / 2U);
  std::vector<double> ratios(h_kv, 0.0);
  double global_mean = 0.0;
  for (uint32_t h = 0; h < h_kv; ++h) {
    double s = 0.0;
    for (uint32_t p = 0; p < pilot_n; ++p) s += static_cast<double>(lvec[p * h_kv + h]);
    ratios[h] = s / static_cast<double>(pilot_n);
    global_mean += ratios[h];
  }
  global_mean /= static_cast<double>(h_kv);
  if (global_mean > 0.0) {
    for (uint32_t h = 0; h < h_kv; ++h) ratios[h] /= global_mean;
  } else {
    ratios.assign(h_kv, 1.0);
  }
  return ratios;
}

std::vector<int32_t> SliceLayerRows(const kv_trace::LoadedTrace& tr,
                                    uint32_t eval_layer, uint32_t B, uint32_t h_kv) {
  const auto& lvec = tr.layers[eval_layer];
  const uint32_t num_prompts = static_cast<uint32_t>(lvec.size()) / h_kv;
  const uint32_t offset = (num_prompts >= 32U) ? (num_prompts / 2U) : 0U;
  std::vector<int32_t> out(B * h_kv);
  for (uint32_t b = 0; b < B; ++b) {
    const uint32_t p = (offset + b) % num_prompts;
    for (uint32_t h = 0; h < h_kv; ++h) out[b * h_kv + h] = lvec[p * h_kv + h];
  }
  return out;
}

void BuildRequestPool(PagedWorkload& wl, uint32_t B, uint32_t g,
                      const std::vector<int32_t>& lens, uint32_t seed) {
  wl.batch_size = B;
  wl.num_rows = B;
  wl.num_kv_heads = kPhysicalKvHeads;
  wl.group_size = g;
  wl.seq_lens = lens;
  wl.offline_head_ratios.assign(kPhysicalKvHeads, 1.0);

  wl.kv_indptr.assign(B + 1, 0);
  wl.kv_last_page_len.assign(B, 1);
  wl.total_tokens = 0;
  for (uint32_t r = 0; r < B; ++r) {
    int32_t len = lens[r];
    wl.total_tokens += static_cast<uint64_t>(len);
    wl.kv_indptr[r + 1] = wl.kv_indptr[r] + (len + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
    int32_t rem = len % static_cast<int32_t>(kPageSize);
    wl.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(kPageSize) : rem;
  }
  wl.total_pages = static_cast<uint32_t>(wl.kv_indptr.back());
  wl.kv_indices.resize(wl.total_pages);
  std::iota(wl.kv_indices.begin(), wl.kv_indices.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(wl.kv_indices.begin(), wl.kv_indices.end(), rng);
}

void BuildGroupVarlenPool(PagedWorkload& wl, uint32_t B, uint32_t g,
                          const std::vector<int32_t>& per_head_lens,
                          const std::vector<double>& offline_head_ratios,
                          uint32_t seed) {
  const uint32_t R = B * kPhysicalKvHeads;
  wl.batch_size = B;
  wl.num_rows = R;
  wl.num_kv_heads = 1;
  wl.group_size = g;
  wl.seq_lens = per_head_lens;
  wl.offline_head_ratios = offline_head_ratios;

  wl.kv_indptr.assign(R + 1, 0);
  wl.kv_last_page_len.assign(R, 1);
  wl.total_tokens = 0;
  for (uint32_t r = 0; r < R; ++r) {
    int32_t len = per_head_lens[r];
    wl.total_tokens += static_cast<uint64_t>(len);
    wl.kv_indptr[r + 1] = wl.kv_indptr[r] + (len + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
    int32_t rem = len % static_cast<int32_t>(kPageSize);
    wl.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(kPageSize) : rem;
  }

  uint32_t max_head_pages = 0;
  for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
    uint32_t hp = 0;
    for (uint32_t b = 0; b < B; ++b) {
      uint32_t r = b * kPhysicalKvHeads + h;
      hp += static_cast<uint32_t>(wl.kv_indptr[r + 1] - wl.kv_indptr[r]);
    }
    max_head_pages = std::max(max_head_pages, hp);
  }
  wl.total_pages = max_head_pages * kPhysicalKvHeads;
  wl.kv_indices.resize(static_cast<size_t>(wl.kv_indptr.back()));
  std::mt19937 rng(seed);
  std::vector<int32_t> phys_perm(max_head_pages);
  for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
    std::iota(phys_perm.begin(), phys_perm.end(), 0);
    std::shuffle(phys_perm.begin(), phys_perm.end(), rng);
    size_t cursor = 0;
    for (uint32_t b = 0; b < B; ++b) {
      uint32_t r = b * kPhysicalKvHeads + h;
      for (int32_t idx = wl.kv_indptr[r]; idx < wl.kv_indptr[r + 1]; ++idx) {
        wl.kv_indices[idx] = phys_perm[cursor++] * static_cast<int32_t>(kPhysicalKvHeads) + static_cast<int32_t>(h);
      }
    }
  }
}

void ComputeCpuReference(PagedWorkload& wl) {
  if (wl.has_ref || g_skip_verify()) return;
  static std::unordered_map<std::string, std::vector<float>> ref_cache;
  if (auto it = ref_cache.find(wl.key); it != ref_cache.end()) {
    wl.o_ref_h = it->second;
    wl.has_ref = true;
    return;
  }

  const uint32_t H_kv = wl.num_kv_heads;
  const uint32_t g = wl.group_size;
  const uint32_t H_qo = H_kv * g;
  const uint32_t R = wl.num_rows;
  const uint32_t Bc = kPageSize;
  const uint32_t D = kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  wl.o_ref_h.assign(static_cast<size_t>(R) * H_qo * D, 0.0f);
  const uint32_t nthr = std::min(std::max(1U, std::thread::hardware_concurrency()), std::max(1U, R));
  auto worker = [&](uint32_t r0, uint32_t r1) {
    std::vector<float> logits, qf(D);
    for (uint32_t r = r0; r < r1; ++r) {
      const int32_t kv_len = wl.seq_lens[r], pb = wl.kv_indptr[r];
      logits.resize(static_cast<size_t>(kv_len));
      for (uint32_t h_qo = 0; h_qo < H_qo; ++h_qo) {
        const uint32_t h_kv = h_qo / g;
        const half* qp = wl.q_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * D;
        for (uint32_t d = 0; d < D; ++d) qf[d] = __half2float(qp[d]);
        float mx = -INFINITY;
        for (int32_t t = 0; t < kv_len; ++t) {
          const int32_t pp = wl.kv_indices[pb + (t / static_cast<int32_t>(Bc))];
          const half* kp = wl.k_pages_h.data() + (((static_cast<size_t>(pp) * H_kv + h_kv) * Bc + (t % static_cast<int32_t>(Bc))) * D);
          float dot = 0.0f;
          for (uint32_t d = 0; d < D; ++d) dot += qf[d] * __half2float(kp[d]);
          logits[t] = dot * scale;
          mx = std::max(mx, logits[t]);
        }
        double sum = 0.0;
        for (int32_t t = 0; t < kv_len; ++t) { double e = std::exp(double(logits[t] - mx)); logits[t] = float(e); sum += e; }
        const float inv = static_cast<float>(1.0 / sum);
        float* op = wl.o_ref_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * D;
        for (int32_t t = 0; t < kv_len; ++t) {
          const float w = logits[t] * inv;
          const int32_t pp = wl.kv_indices[pb + (t / static_cast<int32_t>(Bc))];
          const half* vp = wl.v_pages_h.data() + (((static_cast<size_t>(pp) * H_kv + h_kv) * Bc + (t % static_cast<int32_t>(Bc))) * D);
          for (uint32_t d = 0; d < D; ++d) op[d] += w * __half2float(vp[d]);
        }
      }
    }
  };
  std::vector<std::thread> threads;
  const uint32_t chunk = (R + nthr - 1U) / nthr;
  for (uint32_t t = 0; t < nthr; ++t) {
    uint32_t a = t * chunk, b = std::min(R, a + chunk);
    if (a < b) threads.emplace_back(worker, a, b);
  }
  for (auto& th : threads) th.join();
  ref_cache.emplace(wl.key, wl.o_ref_h);
  wl.has_ref = true;
}

const PagedWorkload& GetWorkload(const std::string& name, uint32_t B, uint32_t g) {
  static PagedWorkload cache;
  const std::string key = name + "_B" + std::to_string(B) + "_g" + std::to_string(g);
  if (cache.key == key) return cache;

  PagedWorkload wl;
  wl.key = key;
  const uint32_t seed = 6160U + B * 17U + g * 13U;

  if (name == "Uniform_2048") {
    BuildRequestPool(wl, B, g, std::vector<int32_t>(B, 2048), seed);
  } else if (name == "Extreme_Outlier") {
    std::vector<int32_t> lens(B, 128);
    lens[0] = 32768;
    BuildRequestPool(wl, B, g, lens, seed);
  } else if (name == "AdaKV_Real") {
    static const auto tr = kv_trace::LoadTraceFile("traces/adakv_qwen3_4b.trace");
    auto ratios = ComputeOfflineHeadRatios(tr, 0U, kPhysicalKvHeads);
    auto lens = SliceLayerRows(tr, 12U, B, kPhysicalKvHeads);
    BuildGroupVarlenPool(wl, B, g, lens, ratios, seed);
  } else if (name == "Twilight_Real") {
    static const auto tr_g1 = kv_trace::LoadTraceFile("traces/twilight_g1_qwen3_4b.trace");
    static const auto tr_g4 = kv_trace::LoadTraceFile("traces/twilight_g4_qwen3_4b.trace");
    const auto& tr = (g == 1) ? tr_g1 : tr_g4;
    auto ratios = ComputeOfflineHeadRatios(tr, 0U, kPhysicalKvHeads);
    auto lens = SliceLayerRows(tr, 6U, B, kPhysicalKvHeads);
    BuildGroupVarlenPool(wl, B, g, lens, ratios, seed);
  } else if (name == "LBv2_Twilight") {
    static const auto tr_g1 = kv_trace::LoadTraceFile("traces/longbench_v2_twilight_g1_qwen3_4b.trace");
    static const auto tr_g4 = kv_trace::LoadTraceFile("traces/longbench_v2_twilight_g4_qwen3_4b.trace");
    const auto& tr = (g == 1) ? tr_g1 : tr_g4;
    auto ratios = ComputeOfflineHeadRatios(tr, 0U, kPhysicalKvHeads);
    auto lens = SliceLayerRows(tr, 6U, B, kPhysicalKvHeads);
    BuildGroupVarlenPool(wl, B, g, lens, ratios, seed);
  } else {
    throw std::runtime_error("Unknown Workload: " + name);
  }

  const uint32_t H_qo = wl.num_kv_heads * g;
  std::mt19937 rng_data(seed + 999U);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  wl.q_h.resize(static_cast<size_t>(wl.num_rows) * H_qo * kHeadDim);
  wl.k_pages_h.resize(static_cast<size_t>(wl.total_pages) * wl.num_kv_heads * kPageSize * kHeadDim);
  wl.v_pages_h.resize(static_cast<size_t>(wl.total_pages) * wl.num_kv_heads * kPageSize * kHeadDim);
  for (auto& x : wl.q_h) x = __float2half(dist(rng_data));
  for (auto& x : wl.k_pages_h) x = __float2half(dist(rng_data));
  for (auto& x : wl.v_pages_h) x = __float2half(dist(rng_data));

  ComputeCpuReference(wl);
  cache = std::move(wl);
  return cache;
}

float ComputeMaxErr(const half* gpu_d, size_t n, const std::vector<float>& ref_h) {
  if (g_skip_verify() || ref_h.empty()) return 0.0f;
  std::vector<half> gpu_h(n);
  CUDA_CHECK(cudaMemcpy(gpu_h.data(), gpu_d, n * sizeof(half), cudaMemcpyDeviceToHost));
  float mx = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float v = __half2float(gpu_h[i]);
    if (std::isnan(v)) return NAN;
    mx = std::max(mx, std::fabs(v - ref_h[i]));
  }
  return mx;
}

void bench_gqa_tc(nvbench::state& state) {
  const uint32_t g = static_cast<uint32_t>(state.get_int64("g"));
  const uint32_t B = static_cast<uint32_t>(state.get_int64("B"));
  const std::string wl_name = state.get_string("Workload");
  const std::string alg_name = state.get_string("Alg");
  const std::string mode_name = state.get_string("Mode");

  const TcAlg alg = ParseAlg(alg_name);
  const bool is_dynamic = (mode_name == "Dynamic");
  const PagedWorkload& wl = GetWorkload(wl_name, B, g);

  const uint32_t R = wl.num_rows;
  const uint32_t H_kv = wl.num_kv_heads;
  const uint32_t H_qo = H_kv * g;
  const uint32_t D = kHeadDim;
  const uint32_t ctas_per_head = std::max(1U, kTcMaxGrid / H_kv);

  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;
  using PrefillParams = flashinfer::BatchPrefillPagedParams<DTypeQ, DTypeKV, DTypeO, IdType>;
  using AttentionVariant = flashinfer::DefaultAttention<false, false, false, false>;
  constexpr flashinfer::PosEncodingMode kPosMode = flashinfer::PosEncodingMode::kNone;

  const size_t min_read_bytes =
      static_cast<size_t>(R) * H_qo * D * sizeof(half) +
      2ULL * wl.total_tokens * H_kv * D * sizeof(half) +
      (static_cast<size_t>(R) + 1ULL + wl.total_pages + R) * sizeof(IdType);
  const size_t min_write_bytes = static_cast<size_t>(R) * H_qo * D * sizeof(half);
  state.add_element_count(wl.total_tokens * H_kv, "KV_Tokens");
  state.add_global_memory_reads<char>(min_read_bytes);
  state.add_global_memory_writes<char>(min_write_bytes);

  std::vector<IdType> qo_indptr_h(R + 1);
  std::iota(qo_indptr_h.begin(), qo_indptr_h.end(), 0);

  half *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *o_d = nullptr;
  IdType *indices_d = nullptr, *indptr_d = nullptr, *last_len_d = nullptr, *qo_indptr_d = nullptr;
  uint4* l2_flush_d = nullptr;

  CUDA_CHECK(cudaMalloc(&q_d, wl.q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&k_d, wl.k_pages_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&v_d, wl.v_pages_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&o_d, wl.q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&indices_d, wl.kv_indices.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&indptr_d, wl.kv_indptr.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&last_len_d, wl.kv_last_page_len.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&qo_indptr_d, qo_indptr_h.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&l2_flush_d, kL2FlushBytes));

  CUDA_CHECK(cudaMemcpy(q_d, wl.q_h.data(), wl.q_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(k_d, wl.k_pages_h.data(), wl.k_pages_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v_d, wl.v_pages_h.data(), wl.v_pages_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indices_d, wl.kv_indices.data(), wl.kv_indices.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indptr_d, wl.kv_indptr.data(), wl.kv_indptr.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(last_len_d, wl.kv_last_page_len.data(), wl.kv_last_page_len.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(qo_indptr_d, qo_indptr_h.data(), qo_indptr_h.size() * sizeof(IdType), cudaMemcpyHostToDevice));

  constexpr size_t kFloatWsBytes = 256ULL * 1024 * 1024;
  constexpr size_t kIntWsBytes = 16ULL * 1024 * 1024;
  constexpr size_t kMaxTasks = 16384;
  constexpr size_t kMaxRows = 4096;

  void *float_ws_d = nullptr, *int_ws_d = nullptr, *int_ws_pinned_h = nullptr;
  half* tmp_v_d = nullptr;
  float* tmp_s_d = nullptr;
  kv_sched::SimtTask* tasks_d = nullptr;
  kv_sched::SimtTask* tasks_pinned_h = nullptr;
  int32_t* slot_indptr_d = nullptr;
  int32_t* slot_indptr_pinned_h = nullptr;
  uint32_t* num_tasks_d = nullptr;
  int32_t* indptr_pinned_h = nullptr;
  int32_t* last_len_pinned_h = nullptr;

  CUDA_CHECK(cudaMalloc(&float_ws_d, kFloatWsBytes));
  CUDA_CHECK(cudaMalloc(&int_ws_d, kIntWsBytes));
  CUDA_CHECK(cudaMallocHost(&int_ws_pinned_h, kIntWsBytes));
  CUDA_CHECK(cudaMalloc(&tmp_v_d, kMaxTasks * H_qo * D * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&tmp_s_d, kMaxTasks * H_qo * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&tasks_d, kMaxTasks * sizeof(kv_sched::SimtTask)));
  CUDA_CHECK(cudaMallocHost(&tasks_pinned_h, kMaxTasks * sizeof(kv_sched::SimtTask)));
  CUDA_CHECK(cudaMalloc(&slot_indptr_d, (kMaxRows + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&slot_indptr_pinned_h, (kMaxRows + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&num_tasks_d, sizeof(uint32_t)));
  CUDA_CHECK(cudaMallocHost(&indptr_pinned_h, (kMaxRows + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&last_len_pinned_h, kMaxRows * sizeof(int32_t)));

  std::copy(wl.kv_indptr.begin(), wl.kv_indptr.end(), indptr_pinned_h);
  std::copy(wl.kv_last_page_len.begin(), wl.kv_last_page_len.end(), last_len_pinned_h);

  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv(
      H_kv, kPageSize, D, R, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d,
      indptr_d, last_len_d);
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));

  PrefillParams base_params(q_d, paged_kv, nullptr, qo_indptr_d, nullptr, nullptr,
                            o_d, nullptr, nullptr, H_qo,
                            static_cast<IdType>(H_qo * D), static_cast<IdType>(D),
                            -1, 0.0f, sm_scale, 1.0f, 1e4f);

  flashinfer::PrefillPlanInfo p_plan;
  PrefillParams fi_params = base_params;
  DTypeO* fi_tmp_v = nullptr;
  float* fi_tmp_s = nullptr;

  std::vector<kv_sched::SimtTask> tasks_h;
  std::vector<int32_t> slot_indptr_h;
  int32_t total_tmp_slots = 0;
  uint32_t split_slots = 0;
  double plan_us = 0.0;
  double d2h_h2d_us = 0.0;
  double kernel_us = 0.0;

  auto run_host_plan_step = [&](cudaStream_t stream, bool measure,
                                double& out_d2h_h2d_us, double& out_plan_us) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    if (is_dynamic) {
      CUDA_CHECK(cudaMemcpyAsync(indptr_pinned_h, indptr_d, (R + 1) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(last_len_pinned_h, last_len_d, R * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    auto t1 = clk::now();

    if (alg == TcAlg::FlashInferPrefill) {
      CUDA_CHECK(flashinfer::PrefillPlan<IdType>(
          float_ws_d, kFloatWsBytes, int_ws_d, int_ws_pinned_h, kIntWsBytes,
          p_plan, qo_indptr_h.data(), indptr_pinned_h, R, R, H_qo, H_kv,
          D, D, kPageSize, false, 2, -1, -1, false, 0, 1, false, stream, 2));
      fi_params = base_params;
      fi_params.padded_batch_size = static_cast<uint32_t>(p_plan.padded_batch_size);
      fi_params.max_total_num_rows = static_cast<uint32_t>(p_plan.total_num_rows);
      fi_params.request_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.request_indices_offset);
      fi_params.qo_tile_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.qo_tile_indices_offset);
      fi_params.kv_tile_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.kv_tile_indices_offset);
      fi_params.o_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.o_indptr_offset);
      fi_params.kv_chunk_size_ptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.kv_chunk_size_ptr_offset);
      if (p_plan.split_kv) {
        fi_params.merge_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.merge_indptr_offset);
        fi_tmp_v = flashinfer::GetPtrFromBaseOffset<DTypeO>(float_ws_d, p_plan.v_offset);
        fi_tmp_s = flashinfer::GetPtrFromBaseOffset<float>(float_ws_d, p_plan.s_offset);
      } else {
        fi_tmp_v = nullptr;
        fi_tmp_s = nullptr;
      }
      auto t2 = clk::now();
      if (measure) {
        out_d2h_h2d_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_plan_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
      }
      return;
    }

    if (alg == TcAlg::HostMpTc) {
      kv_sched::BuildHostMergePathPlan(wl.kv_indptr, wl.seq_lens, kPageSize, ctas_per_head,
                                       tasks_h, slot_indptr_h, total_tmp_slots);
    } else if (alg == TcAlg::HostMpSnapTc) {
      kv_sched::BuildHostMergePathSnappedPlan(wl.kv_indptr, wl.seq_lens, kPageSize, ctas_per_head,
                                              128U, 64U, tasks_h, slot_indptr_h, total_tmp_slots);
    } else if (alg == TcAlg::SortLptTc) {
      std::vector<int32_t> order(R);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return wl.seq_lens[a] > wl.seq_lens[b];
      });
      tasks_h.clear();
      for (int32_t r : order) tasks_h.push_back({r, 0U, static_cast<uint32_t>(wl.seq_lens[r]), -1});
      slot_indptr_h.assign(R + 1, 0);
      total_tmp_slots = 0;
    }
    auto t2 = clk::now();

    if (alg == TcAlg::HostMpTc || alg == TcAlg::HostMpSnapTc || alg == TcAlg::SortLptTc) {
      std::copy(tasks_h.begin(), tasks_h.end(), tasks_pinned_h);
      CUDA_CHECK(cudaMemcpyAsync(tasks_d, tasks_pinned_h,
                                 tasks_h.size() * sizeof(kv_sched::SimtTask),
                                 cudaMemcpyHostToDevice, stream));
      if (total_tmp_slots > 0) {
        std::copy(slot_indptr_h.begin(), slot_indptr_h.end(), slot_indptr_pinned_h);
        CUDA_CHECK(cudaMemcpyAsync(slot_indptr_d, slot_indptr_pinned_h,
                                   slot_indptr_h.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
      }
    }
    auto t3 = clk::now();
    if (measure) {
      out_d2h_h2d_us += std::chrono::duration<double, std::micro>(t1 - t0).count() +
                        std::chrono::duration<double, std::micro>(t3 - t2).count();
      out_plan_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
    }
  };

  auto launch_gpu = [&](cudaStream_t stream) {
    if (alg == TcAlg::FlashInferPrefill) {
      CUDA_CHECK((flashinfer::BatchPrefillWithPagedKVCacheDispatched<
                  true, 16, kHeadDim, kHeadDim, kPosMode, false,
                  flashinfer::MaskMode::kNone, false, AttentionVariant, PrefillParams>(
          fi_params, fi_tmp_v, fi_tmp_s, false, stream)));
    } else if (alg == TcAlg::DevMpTc) {
      kv_sched::OnDeviceMergePathPlanKernel<<<1, 512, 0, stream>>>(
          indptr_d, R, kPageSize, ctas_per_head, tasks_d, slot_indptr_d, num_tasks_d);
      CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<
                  true, 16, kHeadDim, kHeadDim, kPosMode, false,
                  flashinfer::MaskMode::kNone, false, AttentionVariant, PrefillParams>(
          base_params, tasks_d, R + ctas_per_head * 2U, num_tasks_d,
          tmp_v_d, tmp_s_d, slot_indptr_d, true, stream)));
    } else {
      CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<
                  true, 16, kHeadDim, kHeadDim, kPosMode, false,
                  flashinfer::MaskMode::kNone, false, AttentionVariant, PrefillParams>(
          base_params, tasks_d, static_cast<uint32_t>(tasks_h.size()), nullptr,
          tmp_v_d, tmp_s_d, slot_indptr_d, total_tmp_slots > 0, stream)));
    }
  };

  if (alg == TcAlg::TangramAotTc) {
    std::vector<int32_t> splits(R, 1);
    if (H_kv == 1) {
      const double base_quota = static_cast<double>(kTcMaxGrid) / static_cast<double>(R);
      for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
          splits[b * kPhysicalKvHeads + h] =
              std::max(1, static_cast<int32_t>(std::llround(base_quota * wl.offline_head_ratios[h])));
        }
      }
    } else {
      splits.assign(R, std::max(1, static_cast<int32_t>((ctas_per_head + B - 1U) / B)));
    }
    kv_sched::BuildTangramStaticPlan(wl.seq_lens, splits, kPageSize, tasks_h, slot_indptr_h, total_tmp_slots);
    CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
    if (total_tmp_slots > 0) {
      CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
  } else if (alg != TcAlg::DevMpTc) {
    double d1 = 0.0, d2 = 0.0;
    run_host_plan_step(0, false, d1, d2);
  }

  // Verification pass
  CUDA_CHECK(cudaMemset(o_d, 0, wl.q_h.size() * sizeof(half)));
  launch_gpu(0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const float max_err = ComputeMaxErr(o_d, wl.q_h.size(), wl.o_ref_h);
  if (!g_skip_verify() && (std::isnan(max_err) || max_err >= 3e-3f)) {
    throw std::runtime_error("M3B Verify FAIL g=" + std::to_string(g) + " " + alg_name + " " + wl_name + " err=" + std::to_string(max_err));
  }

  if (alg == TcAlg::FlashInferPrefill) {
    if (p_plan.split_kv) {
      const int32_t* o_h = flashinfer::GetPtrFromBaseOffset<int32_t>(int_ws_pinned_h, p_plan.o_indptr_offset);
      split_slots = static_cast<uint32_t>(o_h[R]) * H_kv;
    }
  } else if (alg == TcAlg::DevMpTc) {
    std::vector<int32_t> dev_slots(R + 1, 0);
    CUDA_CHECK(cudaMemcpy(dev_slots.data(), slot_indptr_d, (R + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    split_slots = static_cast<uint32_t>(dev_slots[R]) * H_kv;
  } else {
    split_slots = static_cast<uint32_t>(total_tmp_slots) * H_kv;
  }
  const uint64_t merge_bytes =
      static_cast<uint64_t>(split_slots) * g * (kHeadDim * sizeof(half) + sizeof(float)) * 2ULL;

  // CUDAGraph capture check
  bool cuda_graph_ok = true;
  if (is_dynamic && (alg == TcAlg::FlashInferPrefill || alg == TcAlg::HostMpTc ||
                     alg == TcAlg::HostMpSnapTc || alg == TcAlg::SortLptTc)) {
    cuda_graph_ok = false;
  } else {
    cudaStream_t cap_s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking));
    launch_gpu(cap_s);
    CUDA_CHECK(cudaStreamSynchronize(cap_s));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
      launch_gpu(cap_s);
      if (cudaStreamEndCapture(cap_s, &graph) == cudaSuccess && graph != nullptr) {
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
          CUDA_CHECK(cudaGraphLaunch(exec, cap_s));
          CUDA_CHECK(cudaStreamSynchronize(cap_s));
          cudaGraphExecDestroy(exec);
        } else cuda_graph_ok = false;
        cudaGraphDestroy(graph);
      } else cuda_graph_ok = false;
    } else cuda_graph_ok = false;
    CUDA_CHECK(cudaStreamDestroy(cap_s));
  }

  // Diagnostic breakdown outside NVBench timer
  constexpr int kDiagIters = 10;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  double total_kern_ms = 0.0;
  for (int it = 0; it < kDiagIters; ++it) {
    FlushL2(l2_flush_d, static_cast<uint32_t>(it + 1), 0);
    CUDA_CHECK(cudaStreamSynchronize(0));
    if (is_dynamic && (alg == TcAlg::FlashInferPrefill || alg == TcAlg::HostMpTc ||
                       alg == TcAlg::HostMpSnapTc || alg == TcAlg::SortLptTc)) {
      run_host_plan_step(0, true, d2h_h2d_us, plan_us);
    }
    CUDA_CHECK(cudaEventRecord(ev0, 0));
    launch_gpu(0);
    CUDA_CHECK(cudaEventRecord(ev1, 0));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    total_kern_ms += static_cast<double>(ms);
  }
  d2h_h2d_us /= kDiagIters;
  plan_us /= kDiagIters;
  kernel_us = (total_kern_ms * 1000.0) / kDiagIters;
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));

  auto add_f64 = [&](const char* tag, const char* disp, double val) {
    auto& s = state.add_summary(tag); s.set_string("name", disp); s.set_float64("value", val);
  };
  auto add_i64 = [&](const char* tag, const char* disp, nvbench::int64_t val) {
    auto& s = state.add_summary(tag); s.set_string("name", disp); s.set_int64("value", val);
  };
  add_f64("Plan_us", "Plan (us)", plan_us);
  add_f64("D2H_H2D_us", "D2H+H2D (us)", d2h_h2d_us);
  add_f64("Kernel_us", "Kernel (us)", kernel_us);
  add_i64("Split_Slots", "Split Slots", static_cast<nvbench::int64_t>(split_slots));
  add_i64("Merge_Bytes", "Merge Bytes", static_cast<nvbench::int64_t>(merge_bytes));
  add_i64("CUDAGraph_OK", "CUDAGraph OK", static_cast<nvbench::int64_t>(cuda_graph_ok ? 1 : 0));
  add_f64("MaxErr", "MaxErr", static_cast<double>(max_err));

  const std::string nvtx_label = wl_name + ":" + alg_name + ":" + mode_name;
  uint32_t flush_seed = 900U;
  if (!is_dynamic) {
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
      cudaStream_t stream = launch.get_stream().get_stream();
      FlushL2(l2_flush_d, ++flush_seed, stream);
      timer.start();
      nvtxRangePushA("kv_exec");
      nvtxRangePushA(nvtx_label.c_str());
      launch_gpu(stream);
      nvtxRangePop();
      nvtxRangePop();
      timer.stop();
    });
  } else {
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
      cudaStream_t stream = launch.get_stream().get_stream();
      FlushL2(l2_flush_d, ++flush_seed, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      timer.start();
      nvtxRangePushA("kv_exec");
      nvtxRangePushA(nvtx_label.c_str());
      if (alg == TcAlg::FlashInferPrefill || alg == TcAlg::HostMpTc ||
          alg == TcAlg::HostMpSnapTc || alg == TcAlg::SortLptTc) {
        double d1 = 0.0, d2 = 0.0;
        run_host_plan_step(stream, false, d1, d2);
      }
      launch_gpu(stream);
      nvtxRangePop();
      nvtxRangePop();
      timer.stop();
    });
  }

  CUDA_CHECK(cudaFree(q_d)); CUDA_CHECK(cudaFree(k_d)); CUDA_CHECK(cudaFree(v_d)); CUDA_CHECK(cudaFree(o_d));
  CUDA_CHECK(cudaFree(indices_d)); CUDA_CHECK(cudaFree(indptr_d)); CUDA_CHECK(cudaFree(last_len_d)); CUDA_CHECK(cudaFree(qo_indptr_d));
  CUDA_CHECK(cudaFree(l2_flush_d)); CUDA_CHECK(cudaFree(float_ws_d)); CUDA_CHECK(cudaFree(int_ws_d)); CUDA_CHECK(cudaFreeHost(int_ws_pinned_h));
  CUDA_CHECK(cudaFree(tmp_v_d)); CUDA_CHECK(cudaFree(tmp_s_d)); CUDA_CHECK(cudaFree(tasks_d)); CUDA_CHECK(cudaFreeHost(tasks_pinned_h));
  CUDA_CHECK(cudaFree(slot_indptr_d)); CUDA_CHECK(cudaFreeHost(slot_indptr_pinned_h)); CUDA_CHECK(cudaFree(num_tasks_d));
  CUDA_CHECK(cudaFreeHost(indptr_pinned_h)); CUDA_CHECK(cudaFreeHost(last_len_pinned_h));
}

void bench_m3b_tc(nvbench::state& state) {
  bench_gqa_tc(state);
}

}  // namespace

NVBENCH_BENCH(bench_m3b_tc)
    .add_string_axis("Alg", {
        "FlashInfer_Prefill",
        "Tangram_AOT_TC",
        "Sort_LPT_TC",
        "Host_MP_TC",
        "Host_MP_Snap_TC",
        "Dev_MP_TC",
    })
    .add_string_axis("Mode", {"Steady", "Dynamic"})
    .add_string_axis("Workload", {
        "Uniform_2048",
        "Extreme_Outlier",
        "AdaKV_Real",
        "Twilight_Real",
        "LBv2_Twilight",
    })
    .add_int64_axis("g", {1, 4, 8})
    .add_int64_axis("B", {4, 16, 64});

#undef NVBENCH_MAIN_CUSTOM_ARGS_HANDLER
#define NVBENCH_MAIN_CUSTOM_ARGS_HANDLER(args) parse_custom_args(args)
#include <nvbench/main.cuh>
NVBENCH_MAIN
