#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <nvbench/nvbench.cuh>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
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

enum class GqaAlg {
  FlashInferCxx,
  TangramAot,
  SortLpt,
  HostMergePath,
  DevMergePath,
  InKernMergePath,
};

GqaAlg ParseAlg(const std::string& s) {
  if (s == "FlashInfer_Cxx")   return GqaAlg::FlashInferCxx;
  if (s == "Tangram_AOT")      return GqaAlg::TangramAot;
  if (s == "Sort_LPT")         return GqaAlg::SortLpt;
  if (s == "Host_MergePath")   return GqaAlg::HostMergePath;
  if (s == "Dev_MergePath")    return GqaAlg::DevMergePath;
  if (s == "InKern_MergePath") return GqaAlg::InKernMergePath;
  throw std::runtime_error("Unknown Alg: " + s);
}

struct PagedWorkload {
  std::string key;
  uint32_t batch_size = 0;
  uint32_t num_rows = 0;
  uint32_t num_kv_heads = 0;
  uint32_t group_size = 1;
  uint32_t page_size = kPageSize;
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
                                             uint32_t calib_layer,
                                             uint32_t h_kv) {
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
                                    uint32_t eval_layer, uint32_t B,
                                    uint32_t h_kv) {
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
  wl.page_size = kPageSize;
  wl.seq_lens = lens;
  wl.offline_head_ratios.assign(kPhysicalKvHeads, 1.0);

  wl.kv_indptr.assign(B + 1, 0);
  wl.kv_last_page_len.assign(B, 1);
  wl.total_tokens = 0;
  for (uint32_t r = 0; r < B; ++r) {
    int32_t len = lens[r];
    wl.total_tokens += static_cast<uint64_t>(len);
    int32_t pages = (len + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
    wl.kv_indptr[r + 1] = wl.kv_indptr[r] + pages;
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
  wl.page_size = kPageSize;
  wl.seq_lens = per_head_lens;
  wl.offline_head_ratios = offline_head_ratios;

  wl.kv_indptr.assign(R + 1, 0);
  wl.kv_last_page_len.assign(R, 1);
  wl.total_tokens = 0;
  for (uint32_t r = 0; r < R; ++r) {
    int32_t len = per_head_lens[r];
    wl.total_tokens += static_cast<uint64_t>(len);
    int32_t pages = (len + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
    wl.kv_indptr[r + 1] = wl.kv_indptr[r] + pages;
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
        wl.kv_indices[idx] =
            phys_perm[cursor++] * static_cast<int32_t>(kPhysicalKvHeads) +
            static_cast<int32_t>(h);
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
  const uint32_t Bc = wl.page_size;
  const uint32_t D = kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  wl.o_ref_h.assign(static_cast<size_t>(R) * H_qo * D, 0.0f);
  const uint32_t num_threads = std::min(std::max(1U, std::thread::hardware_concurrency()), std::max(1U, R));

  auto worker = [&](uint32_t r_beg, uint32_t r_end) {
    std::vector<float> logits;
    std::vector<float> q_f32(D);
    for (uint32_t r = r_beg; r < r_end; ++r) {
      const int32_t kv_len = wl.seq_lens[r];
      const int32_t p_begin = wl.kv_indptr[r];
      logits.resize(static_cast<size_t>(kv_len));
      for (uint32_t h_qo = 0; h_qo < H_qo; ++h_qo) {
        const uint32_t h_kv = h_qo / g;
        const half* q_ptr = wl.q_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * D;
        for (uint32_t d = 0; d < D; ++d) q_f32[d] = __half2float(q_ptr[d]);

        float max_logit = -INFINITY;
        for (int32_t t = 0; t < kv_len; ++t) {
          const int32_t phys_page = wl.kv_indices[p_begin + (t / static_cast<int32_t>(Bc))];
          const size_t kv_base =
              (((static_cast<size_t>(phys_page) * H_kv + h_kv) * Bc + (t % static_cast<int32_t>(Bc))) * D);
          const half* k_ptr = wl.k_pages_h.data() + kv_base;
          float dot = 0.0f;
          for (uint32_t d = 0; d < D; ++d) dot += q_f32[d] * __half2float(k_ptr[d]);
          float val = dot * scale;
          logits[t] = val;
          if (val > max_logit) max_logit = val;
        }
        double sum_exp = 0.0;
        for (int32_t t = 0; t < kv_len; ++t) {
          double e = std::exp(static_cast<double>(logits[t] - max_logit));
          logits[t] = static_cast<float>(e);
          sum_exp += e;
        }
        const float inv_sum = static_cast<float>(1.0 / sum_exp);
        float* out_ptr = wl.o_ref_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * D;
        for (int32_t t = 0; t < kv_len; ++t) {
          const float w = logits[t] * inv_sum;
          const int32_t phys_page = wl.kv_indices[p_begin + (t / static_cast<int32_t>(Bc))];
          const size_t kv_base =
              (((static_cast<size_t>(phys_page) * H_kv + h_kv) * Bc + (t % static_cast<int32_t>(Bc))) * D);
          const half* v_ptr = wl.v_pages_h.data() + kv_base;
          for (uint32_t d = 0; d < D; ++d) out_ptr[d] += w * __half2float(v_ptr[d]);
        }
      }
    }
  };

  std::vector<std::thread> threads;
  const uint32_t chunk = (R + num_threads - 1U) / num_threads;
  for (uint32_t t = 0; t < num_threads; ++t) {
    uint32_t r0 = t * chunk, r1 = std::min(R, r0 + chunk);
    if (r0 < r1) threads.emplace_back(worker, r0, r1);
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
  const uint32_t seed = 5150U + B * 17U + g * 13U;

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

template <uint32_t GROUP_SIZE>
void RunGqaSimtPoint(nvbench::state& state, const std::string& wl_name,
                     const std::string& alg_name, uint32_t B) {
  const GqaAlg alg = ParseAlg(alg_name);
  const PagedWorkload& wl = GetWorkload(wl_name, B, GROUP_SIZE);

  const uint32_t R = wl.num_rows;
  const uint32_t H_kv = wl.num_kv_heads;
  const uint32_t H_qo = H_kv * GROUP_SIZE;
  const uint32_t D = kHeadDim;

  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;
  using Params = flashinfer::BatchDecodeParams<DTypeQ, DTypeKV, DTypeO, IdType>;
  using AttentionVariant = flashinfer::DefaultAttention<false, false, false, false>;
  constexpr flashinfer::PosEncodingMode kPosMode = flashinfer::PosEncodingMode::kNone;

  // Exact FlashInfer decode.cuh:784-790 template selection
  constexpr uint32_t kVecSize = 8;
  constexpr uint32_t kBdx = kHeadDim / kVecSize;  // 16
  constexpr uint32_t kBdy = GROUP_SIZE;           // 1, 4, 8
  constexpr uint32_t kNumThreads = 128U;
  constexpr uint32_t kBdz = kNumThreads / (kBdx * kBdy);  // 8, 2, 1
  constexpr uint32_t kTileSizePerBdx = (GROUP_SIZE == 1) ? 4U : 1U;

  // Compute true runtime max_grid_size from GPU occupancy (fixes hardcoded 72 at g=4,8!)
  int num_sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
  auto cc = flashinfer::GetCudaComputeCapability();
  uint32_t max_grid_size = 72U;
  DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM(cc, NUM_STAGES_SMEM, {
    const uint32_t smem_bytes =
        flashinfer::ComputeSimtDecodeSmemBytes<kHeadDim, NUM_STAGES_SMEM,
                                               kTileSizePerBdx, kVecSize, kBdx,
                                               kBdy, kBdz>(sizeof(half));
    auto task_kern = kv_sched::UnifiedSimtTaskKernel<
        GROUP_SIZE, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
        kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
    CUDA_CHECK(cudaFuncSetAttribute(
        task_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    int bpsm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bpsm, task_kern, kNumThreads, smem_bytes));
    max_grid_size = static_cast<uint32_t>(std::max(1, bpsm) * num_sms);
  });
  const uint32_t ctas_per_head = std::max(1U, max_grid_size / H_kv);

  const size_t min_read_bytes =
      static_cast<size_t>(R) * H_qo * D * sizeof(half) +
      2ULL * wl.total_tokens * H_kv * D * sizeof(half) +
      (static_cast<size_t>(R) + 1ULL + wl.total_pages + R) * sizeof(IdType);
  const size_t min_write_bytes = static_cast<size_t>(R) * H_qo * D * sizeof(half);
  state.add_element_count(wl.total_tokens * H_kv, "KV_Tokens");
  state.add_global_memory_reads<char>(min_read_bytes);
  state.add_global_memory_writes<char>(min_write_bytes);

  half *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *o_d = nullptr;
  IdType *indices_d = nullptr, *indptr_d = nullptr, *last_len_d = nullptr;
  uint4* l2_flush_d = nullptr;

  CUDA_CHECK(cudaMalloc(&q_d, wl.q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&k_d, wl.k_pages_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&v_d, wl.v_pages_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&o_d, wl.q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&indices_d, wl.kv_indices.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&indptr_d, wl.kv_indptr.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&last_len_d, wl.kv_last_page_len.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&l2_flush_d, kL2FlushBytes));

  CUDA_CHECK(cudaMemcpy(q_d, wl.q_h.data(), wl.q_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(k_d, wl.k_pages_h.data(), wl.k_pages_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v_d, wl.v_pages_h.data(), wl.v_pages_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indices_d, wl.kv_indices.data(), wl.kv_indices.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indptr_d, wl.kv_indptr.data(), wl.kv_indptr.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(last_len_d, wl.kv_last_page_len.data(), wl.kv_last_page_len.size() * sizeof(IdType), cudaMemcpyHostToDevice));

  constexpr size_t kFloatWsBytes = 256ULL * 1024 * 1024;
  constexpr size_t kIntWsBytes = 16ULL * 1024 * 1024;
  constexpr size_t kMaxTasks = 16384;
  constexpr size_t kMaxRows = 4096;

  void *float_ws_d = nullptr, *int_ws_d = nullptr, *int_ws_pinned_h = nullptr;
  half* tmp_v_d = nullptr;
  float* tmp_s_d = nullptr;
  kv_sched::SimtTask* tasks_d = nullptr;
  int32_t* slot_indptr_d = nullptr;
  uint32_t* num_tasks_d = nullptr;
  int32_t* perm_d = nullptr;
  uint32_t* slice_counter_d = nullptr;

  CUDA_CHECK(cudaMalloc(&float_ws_d, kFloatWsBytes));
  CUDA_CHECK(cudaMalloc(&int_ws_d, kIntWsBytes));
  CUDA_CHECK(cudaMallocHost(&int_ws_pinned_h, kIntWsBytes));
  CUDA_CHECK(cudaMalloc(&tmp_v_d, kMaxTasks * H_qo * D * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&tmp_s_d, kMaxTasks * H_qo * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&tasks_d, kMaxTasks * sizeof(kv_sched::SimtTask)));
  CUDA_CHECK(cudaMalloc(&slot_indptr_d, (kMaxRows + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&num_tasks_d, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&perm_d, kMaxRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&slice_counter_d, sizeof(uint32_t)));

  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv(
      H_kv, kPageSize, D, R, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d,
      indptr_d, last_len_d);
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
  Params base_params(q_d, nullptr, paged_kv, o_d, nullptr, nullptr, H_qo,
                     static_cast<IdType>(H_qo * D), static_cast<IdType>(D),
                     -1, 0.0f, sm_scale, 1.0f, 1e4f);

  flashinfer::DecodePlanInfo d_plan;
  Params fi_params = base_params;
  DTypeO* fi_tmp_v = nullptr;
  float* fi_tmp_s = nullptr;
  std::vector<kv_sched::SimtTask> tasks_h;
  std::vector<int32_t> slot_indptr_h;
  int32_t total_tmp_slots = 0;
  uint32_t split_slots = 0;

  if (alg == GqaAlg::FlashInferCxx) {
    auto work_est = flashinfer::BatchDecodeWithPagedKVCacheWorkEstimationDispatched<
        GROUP_SIZE, kHeadDim, kPosMode, AttentionVariant, Params>;
    CUDA_CHECK(flashinfer::DecodePlan<kHeadDim, kPosMode, AttentionVariant, Params>(
        float_ws_d, kFloatWsBytes, int_ws_d, int_ws_pinned_h, kIntWsBytes,
        d_plan, const_cast<IdType*>(wl.kv_indptr.data()), R, H_qo, kPageSize,
        false, 0, work_est));
    fi_params.padded_batch_size = static_cast<uint32_t>(d_plan.padded_batch_size);
    fi_params.request_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, d_plan.request_indices_offset);
    fi_params.kv_tile_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, d_plan.kv_tile_indices_offset);
    fi_params.o_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, d_plan.o_indptr_offset);
    fi_params.kv_chunk_size_ptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, d_plan.kv_chunk_size_ptr_offset);
    if (d_plan.split_kv) {
      fi_params.block_valid_mask = flashinfer::GetPtrFromBaseOffset<bool>(int_ws_d, d_plan.block_valid_mask_offset);
      fi_tmp_v = flashinfer::GetPtrFromBaseOffset<DTypeO>(float_ws_d, d_plan.v_offset);
      fi_tmp_s = flashinfer::GetPtrFromBaseOffset<float>(float_ws_d, d_plan.s_offset);
      const int32_t* o_indptr_h = flashinfer::GetPtrFromBaseOffset<int32_t>(int_ws_pinned_h, d_plan.o_indptr_offset);
      split_slots = static_cast<uint32_t>(o_indptr_h[R]) * H_kv;
    }
  } else if (alg == GqaAlg::TangramAot) {
    // True occupancy-based Tangram AOT static split map
    std::vector<int32_t> splits(R, 1);
    if (H_kv == 1) {
      const double base_quota = static_cast<double>(max_grid_size) / static_cast<double>(R);
      for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
          splits[b * kPhysicalKvHeads + h] =
              std::max(1, static_cast<int32_t>(std::llround(base_quota * wl.offline_head_ratios[h])));
        }
      }
    } else {
      const int32_t static_s = std::max(1, static_cast<int32_t>((ctas_per_head + B - 1U) / B));
      splits.assign(R, static_s);
    }
    kv_sched::BuildTangramStaticPlan(wl.seq_lens, splits, kPageSize, tasks_h, slot_indptr_h, total_tmp_slots);
    CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    split_slots = static_cast<uint32_t>(total_tmp_slots) * H_kv;
  } else if (alg == GqaAlg::HostMergePath) {
    kv_sched::BuildHostMergePathPlan(wl.kv_indptr, wl.seq_lens, kPageSize, ctas_per_head, tasks_h, slot_indptr_h, total_tmp_slots);
    CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    split_slots = static_cast<uint32_t>(total_tmp_slots) * H_kv;
  } else if (alg == GqaAlg::SortLpt) {
    std::vector<int32_t> perm_h;
    kv_sched::BuildSortLptPermutation(wl.seq_lens, 4096U, perm_h);
    CUDA_CHECK(cudaMemcpy(perm_d, perm_h.data(), R * sizeof(int32_t), cudaMemcpyHostToDevice));
  }

  auto launch_gpu = [&](cudaStream_t stream) {
    DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM(cc, NUM_STAGES_SMEM, {
      const uint32_t smem_bytes =
          flashinfer::ComputeSimtDecodeSmemBytes<kHeadDim, NUM_STAGES_SMEM,
                                                 kTileSizePerBdx, kVecSize, kBdx,
                                                 kBdy, kBdz>(sizeof(half));
      dim3 nthrs(kBdx, kBdy, kBdz);

      if (alg == GqaAlg::FlashInferCxx) {
        CUDA_CHECK(flashinfer::BatchDecodeWithPagedKVCacheDispatched<
                   kHeadDim, kPosMode, AttentionVariant, Params>(
            fi_params, fi_tmp_v, fi_tmp_s, false, stream));
      } else if (alg == GqaAlg::TangramAot || alg == GqaAlg::HostMergePath) {
        auto task_kern = kv_sched::UnifiedSimtTaskKernel<
            GROUP_SIZE, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(task_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        task_kern<<<dim3(static_cast<uint32_t>(tasks_h.size()), H_kv), nthrs, smem_bytes, stream>>>(
            base_params, tasks_d, static_cast<uint32_t>(tasks_h.size()), tmp_v_d, tmp_s_d);
        if (total_tmp_slots > 0) {
          flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
              <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, slot_indptr_d, o_d, R, H_qo);
        }
      } else if (alg == GqaAlg::DevMergePath) {
        auto clamped_kern = kv_sched::UnifiedSimtTaskClampedKernel<
            GROUP_SIZE, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(clamped_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        kv_sched::OnDeviceMergePathPlanKernel<<<1, 512, 0, stream>>>(
            indptr_d, R, kPageSize, ctas_per_head, tasks_d, slot_indptr_d, num_tasks_d);
        clamped_kern<<<dim3(R + ctas_per_head * 2U, H_kv), nthrs, smem_bytes, stream>>>(
            base_params, tasks_d, num_tasks_d, tmp_v_d, tmp_s_d);
        flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, slot_indptr_d, o_d, R, H_qo);
      } else if (alg == GqaAlg::InKernMergePath) {
        auto ink_kern = kv_sched::InKernelMergePathDecodeKernel<
            GROUP_SIZE, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(ink_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        ink_kern<<<dim3(ctas_per_head, H_kv), nthrs, smem_bytes, stream>>>(base_params, tmp_v_d, tmp_s_d);
        flashinfer::MergePathBoundaryFixupKernel<kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, indptr_d, o_d, R, H_kv, GROUP_SIZE, ctas_per_head);
      } else if (alg == GqaAlg::SortLpt) {
        CUDA_CHECK(cudaMemsetAsync(slice_counter_d, 0, sizeof(uint32_t), stream));
        const uint32_t num_slices = (R + 3U) / 4U;
        const uint32_t p_ctas = std::min(num_slices * H_kv, max_grid_size);
        if (p_ctas > 0) {
          kv_sched::SortLptWarpDecodeKernel<GROUP_SIZE, kHeadDim>
              <<<dim3(p_ctas), dim3(32, 4), 0, stream>>>(base_params, perm_d, num_slices, slice_counter_d);
        }
      }
    });
  };

  CUDA_CHECK(cudaMemset(o_d, 0, wl.q_h.size() * sizeof(half)));
  launch_gpu(0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const float max_err = ComputeMaxErr(o_d, wl.q_h.size(), wl.o_ref_h);
  if (!g_skip_verify() && (std::isnan(max_err) || max_err >= 3e-3f)) {
    throw std::runtime_error("Verify FAIL g=" + std::to_string(GROUP_SIZE) + " " + alg_name + " " + wl_name + " err=" + std::to_string(max_err));
  }

  if (alg == GqaAlg::DevMergePath) {
    std::vector<int32_t> dev_slot_indptr(R + 1, 0);
    CUDA_CHECK(cudaMemcpy(dev_slot_indptr.data(), slot_indptr_d, (R + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    split_slots = static_cast<uint32_t>(dev_slot_indptr[R]) * H_kv;
  }
  const uint64_t merge_bytes =
      static_cast<uint64_t>(split_slots) * GROUP_SIZE *
      (kHeadDim * sizeof(half) + sizeof(float)) * 2ULL;

  auto& s_occ = state.add_summary("MaxGridSize");
  s_occ.set_string("name", "MaxGridSize");
  s_occ.set_int64("value", static_cast<nvbench::int64_t>(max_grid_size));
  auto& s_spl = state.add_summary("Split_Slots");
  s_spl.set_string("name", "Split Slots");
  s_spl.set_int64("value", static_cast<nvbench::int64_t>(split_slots));
  auto& s_mb = state.add_summary("Merge_Bytes");
  s_mb.set_string("name", "Merge Bytes");
  s_mb.set_int64("value", static_cast<nvbench::int64_t>(merge_bytes));
  auto& s_err = state.add_summary("MaxErr");
  s_err.set_string("name", "MaxErr");
  s_err.set_float64("value", static_cast<double>(max_err));

  uint32_t flush_seed = 700U;
  state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
    cudaStream_t stream = launch.get_stream().get_stream();
    FlushL2(l2_flush_d, ++flush_seed, stream);
    timer.start();
    launch_gpu(stream);
    timer.stop();
  });

  CUDA_CHECK(cudaFree(q_d));
  CUDA_CHECK(cudaFree(k_d));
  CUDA_CHECK(cudaFree(v_d));
  CUDA_CHECK(cudaFree(o_d));
  CUDA_CHECK(cudaFree(indices_d));
  CUDA_CHECK(cudaFree(indptr_d));
  CUDA_CHECK(cudaFree(last_len_d));
  CUDA_CHECK(cudaFree(l2_flush_d));
  CUDA_CHECK(cudaFree(float_ws_d));
  CUDA_CHECK(cudaFree(int_ws_d));
  CUDA_CHECK(cudaFreeHost(int_ws_pinned_h));
  CUDA_CHECK(cudaFree(tmp_v_d));
  CUDA_CHECK(cudaFree(tmp_s_d));
  CUDA_CHECK(cudaFree(tasks_d));
  CUDA_CHECK(cudaFree(slot_indptr_d));
  CUDA_CHECK(cudaFree(num_tasks_d));
  CUDA_CHECK(cudaFree(perm_d));
  CUDA_CHECK(cudaFree(slice_counter_d));
}

void bench_gqa_simt(nvbench::state& state) {
  const uint32_t g = static_cast<uint32_t>(state.get_int64("g"));
  const uint32_t B = static_cast<uint32_t>(state.get_int64("B"));
  const std::string wl = state.get_string("Workload");
  const std::string alg = state.get_string("Alg");
  if (g == 1)      RunGqaSimtPoint<1>(state, wl, alg, B);
  else if (g == 4) RunGqaSimtPoint<4>(state, wl, alg, B);
  else if (g == 8) RunGqaSimtPoint<8>(state, wl, alg, B);
  else throw std::runtime_error("Unsupported g");
}

}  // namespace

NVBENCH_BENCH(bench_gqa_simt)
    .add_string_axis("Alg", {
        "FlashInfer_Cxx",
        "Tangram_AOT",
        "Sort_LPT",
        "Host_MergePath",
        "Dev_MergePath",
        "InKern_MergePath",
    })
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
