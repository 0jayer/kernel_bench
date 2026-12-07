#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <nvbench/nvbench.cuh>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <flashinfer/attention/scheduler.cuh>
#include "decode/schedulers.cuh"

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
constexpr uint32_t kGroupSize = 1;
constexpr uint32_t kMaxKvSplits = 8;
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
  for (size_t i = tid; i < n_vec4; i += stride) {
    buf[i] = val;
  }
}

inline void FlushL2(uint4* flush_d, uint32_t seed, cudaStream_t stream) {
  constexpr size_t n_vec4 = kL2FlushBytes / sizeof(uint4);
  FlushL2Kernel<<<256, 256, 0, stream>>>(flush_d, n_vec4, seed);
}

enum class M23Alg {
  FlashInferCxx,
  CtaPerRow,
  WarpPerRow,
  SortLpt,
  PagedEll,
  FixedGridSplitK,
  HostMergePath,
  DevMergePath,
  InKernMergePath,
};

M23Alg ParseAlg(const std::string& s) {
  if (s == "FlashInfer_Cxx")   return M23Alg::FlashInferCxx;
  if (s == "CTA_per_Row")      return M23Alg::CtaPerRow;
  if (s == "Warp_per_Row")     return M23Alg::WarpPerRow;
  if (s == "Sort_LPT")         return M23Alg::SortLpt;
  if (s == "Paged_ELL")        return M23Alg::PagedEll;
  if (s == "FixedGrid_SplitK") return M23Alg::FixedGridSplitK;
  if (s == "Host_MergePath")   return M23Alg::HostMergePath;
  if (s == "Dev_MergePath")    return M23Alg::DevMergePath;
  if (s == "InKern_MergePath") return M23Alg::InKernMergePath;
  throw std::runtime_error("Unknown Alg: " + s);
}

struct PagedWorkload {
  std::string key;
  uint32_t batch_size = 0;
  uint32_t num_rows = 0;
  uint32_t num_kv_heads = 0;
  uint32_t page_size = 16;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
  uint32_t total_pages = 0;
  uint64_t total_tokens = 0;
  std::vector<half> q_h;
  std::vector<half> k_pages_h;
  std::vector<half> v_pages_h;
  std::vector<float> o_ref_h;
  bool has_ref = false;
};

std::vector<int32_t> SampleZipfLengths(uint32_t n, double alpha, int32_t min_len,
                                       int32_t max_len, int32_t target_mean,
                                       uint32_t seed) {
  std::mt19937 rng(seed);
  const int32_t span = max_len - min_len + 1;
  std::vector<double> cdf(span);
  double sum = 0.0;
  for (int32_t k = 0; k < span; ++k) {
    sum += 1.0 / std::pow(static_cast<double>(k + 1), alpha);
    cdf[k] = sum;
  }
  for (double& v : cdf) v /= sum;

  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<double> raw(n);
  double raw_mean = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    double u = u01(rng);
    auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
    int32_t val = min_len + static_cast<int32_t>(it - cdf.begin());
    raw[i] = static_cast<double>(val);
    raw_mean += raw[i];
  }
  raw_mean /= static_cast<double>(n);

  const double scale = static_cast<double>(target_mean) / std::max(1.0, raw_mean);
  std::vector<int32_t> out(n);
  for (uint32_t i = 0; i < n; ++i) {
    int32_t scaled = static_cast<int32_t>(std::llround(raw[i] * scale));
    out[i] = std::clamp(scaled, 64, 16384);
  }
  return out;
}

void BuildRequestPool(PagedWorkload& wl, uint32_t B, uint32_t Bc,
                      const std::vector<int32_t>& lens, uint32_t seed,
                      uint32_t backing_pool_pages_min = 0) {
  wl.batch_size = B;
  wl.num_rows = B;
  wl.num_kv_heads = kPhysicalKvHeads;
  wl.page_size = Bc;
  wl.seq_lens = lens;

  wl.kv_indptr.assign(B + 1, 0);
  wl.kv_last_page_len.assign(B, 1);
  wl.total_tokens = 0;
  for (uint32_t r = 0; r < B; ++r) {
    int32_t len = lens[r];
    wl.total_tokens += static_cast<uint64_t>(len);
    int32_t pages = (len + static_cast<int32_t>(Bc) - 1) / static_cast<int32_t>(Bc);
    wl.kv_indptr[r + 1] = wl.kv_indptr[r] + pages;
    int32_t rem = len % static_cast<int32_t>(Bc);
    wl.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(Bc) : rem;
  }
  const uint32_t used_pages = static_cast<uint32_t>(wl.kv_indptr.back());
  wl.total_pages = std::max(used_pages, backing_pool_pages_min);

  std::vector<int32_t> all_pages(wl.total_pages);
  std::iota(all_pages.begin(), all_pages.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(all_pages.begin(), all_pages.end(), rng);
  wl.kv_indices.assign(all_pages.begin(), all_pages.begin() + used_pages);
}

void BuildGroupVarlenPool(PagedWorkload& wl, uint32_t B, uint32_t Bc,
                          const std::vector<int32_t>& per_head_lens,
                          uint32_t seed) {
  const uint32_t R = B * kPhysicalKvHeads;
  wl.batch_size = B;
  wl.num_rows = R;
  wl.num_kv_heads = 1;
  wl.page_size = Bc;
  wl.seq_lens = per_head_lens;

  wl.kv_indptr.assign(R + 1, 0);
  wl.kv_last_page_len.assign(R, 1);
  wl.total_tokens = 0;

  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
      uint32_t r = b * kPhysicalKvHeads + h;
      int32_t len = per_head_lens[r];
      wl.total_tokens += static_cast<uint64_t>(len);
      int32_t pages = (len + static_cast<int32_t>(Bc) - 1) / static_cast<int32_t>(Bc);
      wl.kv_indptr[r + 1] = wl.kv_indptr[r] + pages;
      int32_t rem = len % static_cast<int32_t>(Bc);
      wl.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(Bc) : rem;
    }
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
  const uint32_t H_qo = H_kv * kGroupSize;
  const uint32_t R = wl.num_rows;
  const uint32_t Bc = wl.page_size;
  const uint32_t D = kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  wl.o_ref_h.assign(static_cast<size_t>(R) * H_qo * D, 0.0f);
  const uint32_t hw_threads = std::max(1U, std::thread::hardware_concurrency());
  const uint32_t num_threads = std::min(hw_threads, std::max(1U, R));

  auto worker = [&](uint32_t r_beg, uint32_t r_end) {
    std::vector<float> logits;
    std::vector<float> q_f32(D);
    for (uint32_t r = r_beg; r < r_end; ++r) {
      const int32_t kv_len = wl.seq_lens[r];
      const int32_t p_begin = wl.kv_indptr[r];
      logits.resize(static_cast<size_t>(kv_len));

      for (uint32_t h_qo = 0; h_qo < H_qo; ++h_qo) {
        const uint32_t h_kv = h_qo / kGroupSize;
        const half* q_ptr = wl.q_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * D;
        for (uint32_t d = 0; d < D; ++d) q_f32[d] = __half2float(q_ptr[d]);

        float max_logit = -INFINITY;
        for (int32_t t = 0; t < kv_len; ++t) {
          const int32_t page_rel = t / static_cast<int32_t>(Bc);
          const int32_t tok_in_page = t % static_cast<int32_t>(Bc);
          const int32_t phys_page = wl.kv_indices[p_begin + page_rel];
          const size_t kv_base =
              (((static_cast<size_t>(phys_page) * H_kv + h_kv) * Bc + tok_in_page) * D);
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
          const int32_t page_rel = t / static_cast<int32_t>(Bc);
          const int32_t tok_in_page = t % static_cast<int32_t>(Bc);
          const int32_t phys_page = wl.kv_indices[p_begin + page_rel];
          const size_t kv_base =
              (((static_cast<size_t>(phys_page) * H_kv + h_kv) * Bc + tok_in_page) * D);
          const half* v_ptr = wl.v_pages_h.data() + kv_base;
          for (uint32_t d = 0; d < D; ++d) out_ptr[d] += w * __half2float(v_ptr[d]);
        }
      }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  const uint32_t chunk = (R + num_threads - 1U) / num_threads;
  for (uint32_t t = 0; t < num_threads; ++t) {
    const uint32_t r_beg = t * chunk;
    const uint32_t r_end = std::min(R, r_beg + chunk);
    if (r_beg < r_end) threads.emplace_back(worker, r_beg, r_end);
  }
  for (auto& th : threads) th.join();

  ref_cache.emplace(wl.key, wl.o_ref_h);
  wl.has_ref = true;
}

const PagedWorkload& GetWorkload(const std::string& name, uint32_t B, uint32_t Bc,
                                 uint32_t sparsity_pct = 0) {
  static PagedWorkload cache;
  const std::string key = name + "_B" + std::to_string(B) + "_Bc" +
                          std::to_string(Bc) + "_S" + std::to_string(sparsity_pct);
  if (cache.key == key) return cache;

  PagedWorkload wl;
  wl.key = key;
  const uint32_t seed = 1337U + B * 17U + Bc * 31U + sparsity_pct * 7U;

  if (sparsity_pct > 0) {
    // Prune from a 2048-token-per-request backing pool (sparse non-contiguous pages)
    auto base_lens = SampleZipfLengths(B, 1.5, 1, 256, 2048, 1337U + B * 17U + Bc * 31U);
    const double keep = 1.0 - static_cast<double>(sparsity_pct) / 100.0;
    std::vector<int32_t> pruned_lens(B);
    uint32_t full_pages = 0;
    for (uint32_t b = 0; b < B; ++b) {
      full_pages += (base_lens[b] + static_cast<int32_t>(Bc) - 1) / static_cast<int32_t>(Bc);
      pruned_lens[b] = std::max(16, static_cast<int32_t>(std::llround(base_lens[b] * keep)));
    }
    BuildRequestPool(wl, B, Bc, pruned_lens, seed, full_pages);
  } else if (name == "Uniform_2048") {
    std::vector<int32_t> lens(B, 2048);
    BuildRequestPool(wl, B, Bc, lens, seed);
  } else if (name == "Zipf_1.5") {
    auto lens = SampleZipfLengths(B, 1.5, 1, 256, 2048, seed);
    BuildRequestPool(wl, B, Bc, lens, seed);
  } else if (name == "Extreme_Outlier") {
    std::vector<int32_t> lens(B, 128);
    lens[0] = 32768;
    BuildRequestPool(wl, B, Bc, lens, seed);
  } else if (name == "AdaKV_Churn") {
    auto req_lens = SampleZipfLengths(B, 1.5, 1, 256, 2048, seed);
    const std::vector<double> base_ratios = {0.25, 0.35, 0.50, 0.70, 1.00, 1.30, 1.80, 2.10};
    std::vector<int32_t> per_head_lens(B * kPhysicalKvHeads);
    std::mt19937 rng(seed + 7U);
    for (uint32_t b = 0; b < B; ++b) {
      std::vector<double> perm_r = base_ratios;
      std::shuffle(perm_r.begin(), perm_r.end(), rng);
      for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
        int32_t len = static_cast<int32_t>(std::llround(req_lens[b] * perm_r[h]));
        per_head_lens[b * kPhysicalKvHeads + h] = std::clamp(len, 64, 16384);
      }
    }
    BuildGroupVarlenPool(wl, B, Bc, per_head_lens, seed);
  } else if (name == "Twilight_Dynamic") {
    auto req_lens = SampleZipfLengths(B, 1.5, 1, 256, 2048, seed);
    std::vector<int32_t> per_head_lens(B * kPhysicalKvHeads);
    std::mt19937 rng(seed + 19U);
    std::uniform_real_distribution<double> top_p_dist(0.05, 1.0);
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
        int32_t len = static_cast<int32_t>(std::llround(req_lens[b] * top_p_dist(rng)));
        per_head_lens[b * kPhysicalKvHeads + h] = std::clamp(len, 32, 16384);
      }
    }
    BuildGroupVarlenPool(wl, B, Bc, per_head_lens, seed);
  } else {
    throw std::runtime_error("Unknown Workload: " + name);
  }

  const uint32_t H_qo = wl.num_kv_heads * kGroupSize;
  std::mt19937 rng_data(seed + 999U);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  wl.q_h.resize(static_cast<size_t>(wl.num_rows) * H_qo * kHeadDim);
  wl.k_pages_h.resize(static_cast<size_t>(wl.total_pages) * wl.num_kv_heads * Bc * kHeadDim);
  wl.v_pages_h.resize(static_cast<size_t>(wl.total_pages) * wl.num_kv_heads * Bc * kHeadDim);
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

void RunBenchPoint(nvbench::state& state, const std::string& wl_name,
                   const std::string& alg_name, uint32_t B, uint32_t Bc,
                   uint32_t max_persistent_ctas, uint32_t sparsity_pct = 0) {
  const M23Alg alg = ParseAlg(alg_name);
  const PagedWorkload& wl = GetWorkload(wl_name, B, Bc, sparsity_pct);

  const uint32_t R = wl.num_rows;
  const uint32_t H_kv = wl.num_kv_heads;
  const uint32_t H_qo = H_kv * kGroupSize;
  const uint32_t D = kHeadDim;
  const uint32_t ctas_per_head = std::max(1U, max_persistent_ctas / H_kv);

  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;
  using Params = flashinfer::BatchDecodeParams<DTypeQ, DTypeKV, DTypeO, IdType>;
  using AttentionVariant = flashinfer::DefaultAttention<false, false, false, false>;
  constexpr flashinfer::PosEncodingMode kPosMode = flashinfer::PosEncodingMode::kNone;

  constexpr uint32_t kVecSize = 8;
  constexpr uint32_t kBdx = kHeadDim / kVecSize;
  constexpr uint32_t kBdy = kGroupSize;
  constexpr uint32_t kNumThreads = 128U;
  constexpr uint32_t kBdz = kNumThreads / (kBdx * kBdy);
  constexpr uint32_t kTileSizePerBdx = 4U;

  const size_t min_read_bytes =
      static_cast<size_t>(R) * H_qo * D * sizeof(half) +
      2ULL * wl.total_tokens * H_kv * D * sizeof(half) +
      (static_cast<size_t>(R) + 1ULL + wl.kv_indices.size() + R) * sizeof(IdType);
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

  constexpr size_t kFloatWsBytes = 128ULL * 1024 * 1024;
  constexpr size_t kIntWsBytes = 16ULL * 1024 * 1024;
  constexpr size_t kMaxTasks = 16384;
  constexpr size_t kMaxRows = 4096;

  void* float_ws_d = nullptr;
  void* int_ws_d = nullptr;
  void* int_ws_pinned_h = nullptr;
  half* tmp_v_d = nullptr;
  float* tmp_s_d = nullptr;
  kv_sched::SimtTask* tasks_d = nullptr;
  int32_t* slot_indptr_d = nullptr;
  uint32_t* num_tasks_d = nullptr;
  int32_t* perm_d = nullptr;
  uint32_t* slice_counter_d = nullptr;

  // ELL-specific device buffers
  IdType *ell_indices_d = nullptr, *ell_indptr_d = nullptr, *ell_last_len_d = nullptr, *ell_ctx_lens_d = nullptr;
  double ell_pad_ratio = 1.0;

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
      H_kv, Bc, D, R, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d,
      indptr_d, last_len_d);
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
  Params base_params(q_d, nullptr, paged_kv, o_d, nullptr, nullptr, H_qo,
                     static_cast<IdType>(H_qo * D), static_cast<IdType>(D),
                     -1, 0.0f, sm_scale, 1.0f, 1e4f);

  // FlashInfer plan
  flashinfer::DecodePlanInfo d_plan;
  Params fi_params = base_params;
  DTypeO* fi_tmp_v = nullptr;
  float* fi_tmp_s = nullptr;
  if (alg == M23Alg::FlashInferCxx) {
    auto work_est =
        flashinfer::BatchDecodeWithPagedKVCacheWorkEstimationDispatched<
            kGroupSize, kHeadDim, kPosMode, AttentionVariant, Params>;
    CUDA_CHECK(flashinfer::DecodePlan<kHeadDim, kPosMode, AttentionVariant, Params>(
        float_ws_d, kFloatWsBytes, int_ws_d, int_ws_pinned_h, kIntWsBytes,
        d_plan, const_cast<IdType*>(wl.kv_indptr.data()), R, H_qo, Bc,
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
    }
  }

  // Host Merge-Path / Sort_LPT / Paged_ELL setup
  std::vector<kv_sched::SimtTask> tasks_h;
  std::vector<int32_t> slot_indptr_h;
  int32_t total_tmp_slots = 0;

  if (alg == M23Alg::HostMergePath) {
    kv_sched::BuildHostMergePathPlan(wl.kv_indptr, wl.seq_lens, Bc, ctas_per_head,
                                     tasks_h, slot_indptr_h, total_tmp_slots);
    CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  } else if (alg == M23Alg::SortLpt) {
    std::vector<int32_t> perm_h;
    kv_sched::BuildSortLptPermutation(wl.seq_lens, 4096U, perm_h);
    CUDA_CHECK(cudaMemcpy(perm_d, perm_h.data(), R * sizeof(int32_t), cudaMemcpyHostToDevice));
  }

  Params ell_params = base_params;
  if (alg == M23Alg::PagedEll) {
    int32_t max_pages = 0;
    for (uint32_t r = 0; r < R; ++r) {
      max_pages = std::max(max_pages, wl.kv_indptr[r + 1] - wl.kv_indptr[r]);
    }
    const size_t ell_slots = static_cast<size_t>(R) * static_cast<size_t>(max_pages);
    ell_pad_ratio = wl.kv_indices.empty()
                        ? 1.0
                        : static_cast<double>(ell_slots) / static_cast<double>(wl.kv_indices.size());
    std::vector<IdType> ell_indices_h(ell_slots, 0);
    std::vector<IdType> ell_indptr_h(R + 1, 0);
    std::vector<IdType> ell_last_len_h(R, static_cast<IdType>(Bc));
    for (uint32_t r = 0; r < R; ++r) {
      ell_indptr_h[r + 1] = static_cast<IdType>((r + 1U) * max_pages);
      const int32_t p0 = wl.kv_indptr[r];
      const int32_t p1 = wl.kv_indptr[r + 1];
      for (int32_t j = 0; j < p1 - p0; ++j) {
        ell_indices_h[static_cast<size_t>(r) * max_pages + j] = wl.kv_indices[p0 + j];
      }
    }
    CUDA_CHECK(cudaMalloc(&ell_indices_d, ell_indices_h.size() * sizeof(IdType)));
    CUDA_CHECK(cudaMalloc(&ell_indptr_d, ell_indptr_h.size() * sizeof(IdType)));
    CUDA_CHECK(cudaMalloc(&ell_last_len_d, ell_last_len_h.size() * sizeof(IdType)));
    CUDA_CHECK(cudaMalloc(&ell_ctx_lens_d, R * sizeof(IdType)));
    CUDA_CHECK(cudaMemcpy(ell_indices_d, ell_indices_h.data(), ell_indices_h.size() * sizeof(IdType), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ell_indptr_d, ell_indptr_h.data(), ell_indptr_h.size() * sizeof(IdType), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ell_last_len_d, ell_last_len_h.data(), ell_last_len_h.size() * sizeof(IdType), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ell_ctx_lens_d, wl.seq_lens.data(), R * sizeof(IdType), cudaMemcpyHostToDevice));

    flashinfer::paged_kv_t<DTypeKV, IdType> ell_paged_kv(
        H_kv, Bc, D, R, flashinfer::QKVLayout::kHND, k_d, v_d, ell_indices_d,
        ell_indptr_d, ell_last_len_d);
    ell_params = Params(q_d, nullptr, ell_paged_kv, o_d, nullptr, nullptr, H_qo,
                        static_cast<IdType>(H_qo * D), static_cast<IdType>(D),
                        -1, 0.0f, sm_scale, 1.0f, 1e4f);
  }

  auto cc = flashinfer::GetCudaComputeCapability();
  auto launch_gpu_kernels = [&](cudaStream_t stream) {
    DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM(cc, NUM_STAGES_SMEM, {
      const uint32_t smem_bytes =
          flashinfer::ComputeSimtDecodeSmemBytes<kHeadDim, NUM_STAGES_SMEM,
                                                 kTileSizePerBdx, kVecSize, kBdx,
                                                 kBdy, kBdz>(sizeof(half));
      dim3 nthrs(kBdx, kBdy, kBdz);

      if (alg == M23Alg::FlashInferCxx) {
        CUDA_CHECK(flashinfer::BatchDecodeWithPagedKVCacheDispatched<
                   kHeadDim, kPosMode, AttentionVariant, Params>(
            fi_params, fi_tmp_v, fi_tmp_s, false, stream));
      } else if (alg == M23Alg::CtaPerRow) {
        auto kern = kv_sched::CtaPerRowDecodeKernel<
            kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        kern<<<dim3(R, H_kv), nthrs, smem_bytes, stream>>>(base_params);
      } else if (alg == M23Alg::WarpPerRow) {
        const uint32_t num_slices = (R + 3U) / 4U;
        kv_sched::WarpPerRowDecodeKernel<kGroupSize, kHeadDim>
            <<<dim3(num_slices, H_kv), dim3(32, 4), 0, stream>>>(base_params);
      } else if (alg == M23Alg::SortLpt) {
        CUDA_CHECK(cudaMemsetAsync(slice_counter_d, 0, sizeof(uint32_t), stream));
        const uint32_t num_slices = (R + 3U) / 4U;
        const uint32_t total_work = num_slices * H_kv;
        const uint32_t persistent_ctas = std::min(total_work, max_persistent_ctas);
        if (persistent_ctas > 0) {
          kv_sched::SortLptWarpDecodeKernel<kGroupSize, kHeadDim>
              <<<dim3(persistent_ctas), dim3(32, 4), 0, stream>>>(
                  base_params, perm_d, num_slices, slice_counter_d);
        }
      } else if (alg == M23Alg::PagedEll) {
        auto kern = kv_sched::PagedEllDecodeKernel<
            kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        kern<<<dim3(R, H_kv), nthrs, smem_bytes, stream>>>(ell_params, ell_ctx_lens_d);
      } else if (alg == M23Alg::FixedGridSplitK) {
        auto kern = kv_sched::FixedGridSplitKDecodeKernel<
            kMaxKvSplits, kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM,
            kTileSizePerBdx, kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        kern<<<dim3(R, H_kv, kMaxKvSplits), nthrs, smem_bytes, stream>>>(
            base_params, tmp_v_d, tmp_s_d);
        kv_sched::FixedGridMergeKernel<kMaxKvSplits, kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, indptr_d,
                                            last_len_d, Bc, o_d, R, H_qo);
      } else if (alg == M23Alg::HostMergePath) {
        auto task_kern = kv_sched::UnifiedSimtTaskKernel<
            kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(task_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        task_kern<<<dim3(static_cast<uint32_t>(tasks_h.size()), H_kv), nthrs, smem_bytes, stream>>>(
            base_params, tasks_d, static_cast<uint32_t>(tasks_h.size()), tmp_v_d, tmp_s_d);
        if (total_tmp_slots > 0) {
          flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
              <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, slot_indptr_d, o_d, R, H_qo);
        }
      } else if (alg == M23Alg::DevMergePath) {
        auto clamped_kern = kv_sched::UnifiedSimtTaskClampedKernel<
            kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(clamped_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        kv_sched::OnDeviceMergePathPlanKernel<<<1, 512, 0, stream>>>(
            indptr_d, R, Bc, ctas_per_head, tasks_d, slot_indptr_d, num_tasks_d);
        const uint32_t max_tasks = R + ctas_per_head * 2U;
        clamped_kern<<<dim3(max_tasks, H_kv), nthrs, smem_bytes, stream>>>(
            base_params, tasks_d, num_tasks_d, tmp_v_d, tmp_s_d);
        flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, slot_indptr_d, o_d, R, H_qo);
      } else if (alg == M23Alg::InKernMergePath) {
        auto ink_kern = kv_sched::InKernelMergePathDecodeKernel<
            kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(ink_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        ink_kern<<<dim3(ctas_per_head, H_kv), nthrs, smem_bytes, stream>>>(
            base_params, tmp_v_d, tmp_s_d);
        flashinfer::MergePathBoundaryFixupKernel<kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, indptr_d, o_d, R,
                                            H_kv, kGroupSize, ctas_per_head);
      }
    });
  };

  CUDA_CHECK(cudaMemset(o_d, 0, wl.q_h.size() * sizeof(half)));
  launch_gpu_kernels(0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const float max_err = ComputeMaxErr(o_d, wl.q_h.size(), wl.o_ref_h);
  if (!g_skip_verify() && (std::isnan(max_err) || max_err >= 3e-3f)) {
    throw std::runtime_error("Verification failed for " + alg_name + " on " +
                             wl_name + " max_err=" + std::to_string(max_err));
  }

  auto& s_pad = state.add_summary("ELL_Pad_Ratio");
  s_pad.set_string("name", "ELL Pad Ratio");
  s_pad.set_float64("value", ell_pad_ratio);
  auto& s_err = state.add_summary("MaxErr");
  s_err.set_string("name", "MaxErr");
  s_err.set_float64("value", static_cast<double>(max_err));

  const std::string nvtx_label = wl_name + ":" + alg_name;
  uint32_t flush_seed = 200U;
  state.exec(nvbench::exec_tag::timer,
             [&](nvbench::launch& launch, auto& timer) {
               cudaStream_t stream = launch.get_stream().get_stream();
               FlushL2(l2_flush_d, ++flush_seed, stream);
               timer.start();
               nvtxRangePushA("kv_exec");
               nvtxRangePushA(nvtx_label.c_str());
               launch_gpu_kernels(stream);
               nvtxRangePop();
               nvtxRangePop();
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
  if (ell_indices_d) CUDA_CHECK(cudaFree(ell_indices_d));
  if (ell_indptr_d) CUDA_CHECK(cudaFree(ell_indptr_d));
  if (ell_last_len_d) CUDA_CHECK(cudaFree(ell_last_len_d));
  if (ell_ctx_lens_d) CUDA_CHECK(cudaFree(ell_ctx_lens_d));
}

void bench_tier2_schedulers(nvbench::state& state) {
  RunBenchPoint(state,
                state.get_string("Workload"),
                state.get_string("Alg"),
                static_cast<uint32_t>(state.get_int64("B")),
                16U, 72U, 0U);
}

void bench_bc_sweep(nvbench::state& state) {
  RunBenchPoint(state,
                state.get_string("Workload"),
                state.get_string("Alg"),
                static_cast<uint32_t>(state.get_int64("B")),
                static_cast<uint32_t>(state.get_int64("Bc")),
                72U, 0U);
}

void bench_pruning_sweep(nvbench::state& state) {
  RunBenchPoint(state,
                // "Zipf_1.5_Pruned"
                "Zipf_1.5",
                state.get_string("Alg"),
                static_cast<uint32_t>(state.get_int64("B")),
                16U, 72U,
                static_cast<uint32_t>(state.get_int64("SparsityPct")));
}

void bench_sm_cap_sweep(nvbench::state& state) {
  const uint32_t sm_cap = static_cast<uint32_t>(state.get_int64("SM_Cap"));
  const uint32_t max_ctas = sm_cap * 2U;  // 18 SMs -> 36 CTAs, 36 SMs -> 72 CTAs
  RunBenchPoint(state,
                state.get_string("Workload"),
                state.get_string("Alg"),
                static_cast<uint32_t>(state.get_int64("B")),
                16U, max_ctas, 0U);
}

}  // namespace

NVBENCH_BENCH(bench_tier2_schedulers)
    .add_string_axis("Alg", {
        "FlashInfer_Cxx",
        "CTA_per_Row",
        "Warp_per_Row",
        "Sort_LPT",
        "Paged_ELL",
        "FixedGrid_SplitK",
        "Dev_MergePath",
        "InKern_MergePath",
    })
    .add_string_axis("Workload", {
        "Uniform_2048",
        "Zipf_1.5",
        "Extreme_Outlier",
        "AdaKV_Churn",
        "Twilight_Dynamic",
    })
    .add_int64_axis("B", {16, 64});

NVBENCH_BENCH(bench_bc_sweep)
    .add_string_axis("Alg", {
        "FlashInfer_Cxx",
        "Sort_LPT",
        "FixedGrid_SplitK",
        "Dev_MergePath",
        "InKern_MergePath",
    })
    .add_string_axis("Workload", {
        "Zipf_1.5",
        "Extreme_Outlier",
        "Twilight_Dynamic",
    })
    .add_int64_axis("B", {16, 64})
    .add_int64_axis("Bc", {1, 4, 16, 32, 64});

NVBENCH_BENCH(bench_pruning_sweep)
    .add_string_axis("Alg", {
        "FlashInfer_Cxx",
        "Sort_LPT",
        "FixedGrid_SplitK",
        "Dev_MergePath",
        "InKern_MergePath",
    })
    .add_int64_axis("SparsityPct", {0, 50, 75, 90})
    .add_int64_axis("B", {16, 64});

NVBENCH_BENCH(bench_sm_cap_sweep)
    .add_string_axis("Alg", {
        "Sort_LPT",
        "Host_MergePath",
        "Dev_MergePath",
        "InKern_MergePath",
    })
    .add_int64_axis("SM_Cap", {18, 36})
    .add_string_axis("Workload", {
        "Zipf_1.5",
        "Extreme_Outlier",
        "Twilight_Dynamic",
    })
    .add_int64_axis("B", {16, 64});

#undef NVBENCH_MAIN_CUSTOM_ARGS_HANDLER
#define NVBENCH_MAIN_CUSTOM_ARGS_HANDLER(args) parse_custom_args(args)
#include <nvbench/main.cuh>
NVBENCH_MAIN