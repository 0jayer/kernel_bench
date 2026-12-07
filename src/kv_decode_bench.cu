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
#include <iostream>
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
constexpr uint32_t kGroupSize = 1;  // Milestone 2.2: g = 1 SIMT
constexpr uint32_t kMaxPersistentCtas = 72;  // 2 waves x 36 SMs (RTX 5060 Ti)
constexpr size_t kL2FlushBytes = 64ULL * 1024 * 1024;  // > 32 MiB L2

bool& g_all_bc() {
  static bool v = false;
  return v;
}
bool& g_skip_verify() {
  static bool v = false;
  return v;
}

void parse_custom_args(std::vector<std::string>& args) {
  for (auto it = args.begin(); it != args.end();) {
    if (*it == "--all-bc") {
      g_all_bc() = true;
      it = args.erase(it);
    } else if (*it == "--skip-verify") {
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

enum class SchedAlg {
  FlashInferCxx,
  TangramAot,
  SortLpt,
  HostMergePath,
  HostMergePathSnap,
  DevMergePath,
  InKernMergePath,
};

SchedAlg ParseAlg(const std::string& s) {
  if (s == "FlashInfer_Cxx")      return SchedAlg::FlashInferCxx;
  if (s == "Tangram_AOT")         return SchedAlg::TangramAot;
  if (s == "Sort_LPT")            return SchedAlg::SortLpt;
  if (s == "Host_MergePath")      return SchedAlg::HostMergePath;
  if (s == "Host_MergePath_Snap") return SchedAlg::HostMergePathSnap;
  if (s == "Dev_MergePath")       return SchedAlg::DevMergePath;
  if (s == "InKern_MergePath")    return SchedAlg::InKernMergePath;
  throw std::runtime_error("Unknown Alg: " + s);
}

struct PagedWorkload {
  std::string key;
  uint32_t batch_size = 0;
  uint32_t num_rows = 0;
  uint32_t num_kv_heads = 0;
  uint32_t page_size = 16;
  bool is_group_varlen = false;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
  std::vector<int32_t> tangram_splits;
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
                      const std::vector<int32_t>& lens, uint32_t seed) {
  wl.batch_size = B;
  wl.num_rows = B;
  wl.num_kv_heads = kPhysicalKvHeads;
  wl.page_size = Bc;
  wl.is_group_varlen = false;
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
  wl.total_pages = static_cast<uint32_t>(wl.kv_indptr.back());
  wl.kv_indices.resize(wl.total_pages);
  std::iota(wl.kv_indices.begin(), wl.kv_indices.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(wl.kv_indices.begin(), wl.kv_indices.end(), rng);

  // Tangram AOT static split factor: evenly divide head CTA quota across B
  const uint32_t ctas_per_head = (kMaxPersistentCtas + kPhysicalKvHeads - 1U) / kPhysicalKvHeads;
  const int32_t static_s = static_cast<int32_t>(std::max(1U, (ctas_per_head + B - 1U) / B));
  wl.tangram_splits.assign(B, static_s);
}

void BuildGroupVarlenPool(PagedWorkload& wl, uint32_t B, uint32_t Bc,
                          const std::vector<int32_t>& per_head_lens,
                          const std::vector<double>& offline_head_ratios,
                          uint32_t seed) {
  const uint32_t R = B * kPhysicalKvHeads;
  wl.batch_size = B;
  wl.num_rows = R;
  wl.num_kv_heads = 1;
  wl.page_size = Bc;
  wl.is_group_varlen = true;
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

  // Tangram AOT static head profile (blind to per-request / per-step shifts)
  wl.tangram_splits.resize(R);
  const double base_quota =
      static_cast<double>(kMaxPersistentCtas) / static_cast<double>(R);
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
      int32_t s = static_cast<int32_t>(std::llround(base_quota * offline_head_ratios[h]));
      wl.tangram_splits[b * kPhysicalKvHeads + h] = std::max(1, s);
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
        for (uint32_t d = 0; d < D; ++d) {
          q_f32[d] = __half2float(q_ptr[d]);
        }

        float max_logit = -INFINITY;
        for (int32_t t = 0; t < kv_len; ++t) {
          const int32_t page_rel = t / static_cast<int32_t>(Bc);
          const int32_t tok_in_page = t % static_cast<int32_t>(Bc);
          const int32_t phys_page = wl.kv_indices[p_begin + page_rel];
          const size_t kv_base =
              (((static_cast<size_t>(phys_page) * H_kv + h_kv) * Bc + tok_in_page) * D);
          const half* k_ptr = wl.k_pages_h.data() + kv_base;
          float dot = 0.0f;
          for (uint32_t d = 0; d < D; ++d) {
            dot += q_f32[d] * __half2float(k_ptr[d]);
          }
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
          for (uint32_t d = 0; d < D; ++d) {
            out_ptr[d] += w * __half2float(v_ptr[d]);
          }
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
    if (r_beg < r_end) {
      threads.emplace_back(worker, r_beg, r_end);
    }
  }
  for (auto& th : threads) th.join();

  ref_cache.emplace(wl.key, wl.o_ref_h);
  wl.has_ref = true;
}

const PagedWorkload& GetWorkload(const std::string& name, uint32_t B, uint32_t Bc) {
  static PagedWorkload cache;
  const std::string key = name + "_B" + std::to_string(B) + "_Bc" + std::to_string(Bc);
  if (cache.key == key) return cache;

  PagedWorkload wl;
  wl.key = key;
  const uint32_t seed = 1337U + B * 17U + Bc * 31U;

  if (name == "Uniform_2048") {
    std::vector<int32_t> lens(B, 2048);
    BuildRequestPool(wl, B, Bc, lens, seed);
  } else if (name == "Uniform_Range") {
    std::vector<int32_t> lens(B);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> udist(512, 3584);
    for (int32_t& l : lens) l = udist(rng);
    BuildRequestPool(wl, B, Bc, lens, seed);
  } else if (name == "Zipf_1.2") {
    auto lens = SampleZipfLengths(B, 1.2, 1, 256, 2048, seed);
    BuildRequestPool(wl, B, Bc, lens, seed);
  } else if (name == "Zipf_1.5") {
    auto lens = SampleZipfLengths(B, 1.5, 1, 256, 2048, seed);
    BuildRequestPool(wl, B, Bc, lens, seed);
  } else if (name == "Zipf_2.0") {
    auto lens = SampleZipfLengths(B, 2.0, 1, 256, 2048, seed);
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
    std::vector<double> offline_uniform(kPhysicalKvHeads, 1.0);
    BuildGroupVarlenPool(wl, B, Bc, per_head_lens, offline_uniform, seed);
  } else if (name == "Twilight_Dynamic") {
    auto req_lens = SampleZipfLengths(B, 1.5, 1, 256, 2048, seed);
    const std::vector<double> offline_ratios = {0.3, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0};
    std::vector<int32_t> per_head_lens(B * kPhysicalKvHeads);
    std::mt19937 rng(seed + 19U);
    std::uniform_real_distribution<double> top_p_dist(0.05, 1.0);
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
        int32_t len = static_cast<int32_t>(std::llround(req_lens[b] * top_p_dist(rng)));
        per_head_lens[b * kPhysicalKvHeads + h] = std::clamp(len, 32, 16384);
      }
    }
    BuildGroupVarlenPool(wl, B, Bc, per_head_lens, offline_ratios, seed);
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

uint32_t CountInKernelBoundarySlots(const std::vector<int32_t>& kv_indptr,
                                    uint32_t ctas_per_head, uint32_t H_kv) {
  const uint32_t R = static_cast<uint32_t>(kv_indptr.size() - 1);
  const uint64_t total_work =
      static_cast<uint64_t>(R) + static_cast<uint64_t>(kv_indptr[R]);
  uint32_t split_slots = 0;
  for (uint32_t c = 0; c < ctas_per_head; ++c) {
    const uint64_t d0 = (static_cast<uint64_t>(c) * total_work) / ctas_per_head;
    const uint64_t d1 = (static_cast<uint64_t>(c + 1) * total_work) / ctas_per_head;
    if (d0 >= d1) continue;
    for (uint32_t r = 0; r < R; ++r) {
      const uint64_t pages_r = static_cast<uint64_t>(kv_indptr[r + 1] - kv_indptr[r]);
      if (pages_r == 0) continue;
      const uint64_t w_beg = static_cast<uint64_t>(r) + static_cast<uint64_t>(kv_indptr[r]);
      const uint64_t w_end = w_beg + pages_r;
      const uint64_t c0 = std::max(d0, w_beg);
      const uint64_t c1 = std::min(d1, w_end);
      if (c0 < c1) {
        const uint32_t p0 = static_cast<uint32_t>(c0 - w_beg);
        const uint32_t p1 = static_cast<uint32_t>(c1 - w_beg);
        if (p0 > 0 || p1 < pages_r) {
          ++split_slots;
        }
      }
    }
  }
  return split_slots * H_kv;
}

void bench_kv_decode(nvbench::state& state) {
  const std::string wl_name = state.get_string("Workload");
  const std::string alg_name = state.get_string("Alg");
  const std::string mode_name = state.get_string("Mode");
  const uint32_t B = static_cast<uint32_t>(state.get_int64("B"));
  const uint32_t Bc = static_cast<uint32_t>(state.get_int64("Bc"));

  if (!g_all_bc() && Bc != 16) {
    state.skip("Bc != 16 skipped (pass --all-bc to sweep all page sizes).");
    return;
  }

  const SchedAlg alg = ParseAlg(alg_name);
  const bool is_dynamic = (mode_name == "Dynamic");
  const PagedWorkload& wl = GetWorkload(wl_name, B, Bc);

  const uint32_t R = wl.num_rows;
  const uint32_t H_kv = wl.num_kv_heads;
  const uint32_t H_qo = H_kv * kGroupSize;
  const uint32_t D = kHeadDim;
  const uint32_t ctas_per_head = (kMaxPersistentCtas + H_kv - 1U) / H_kv;

  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;
  using Params = flashinfer::BatchDecodeParams<DTypeQ, DTypeKV, DTypeO, IdType>;
  using AttentionVariant = flashinfer::DefaultAttention<false, false, false, false>;
  constexpr flashinfer::PosEncodingMode kPosMode = flashinfer::PosEncodingMode::kNone;

  constexpr uint32_t kVecSize = 8;
  constexpr uint32_t kBdx = kHeadDim / kVecSize;  // 16
  constexpr uint32_t kBdy = kGroupSize;           // 1
  constexpr uint32_t kNumThreads = 128U;
  constexpr uint32_t kBdz = kNumThreads / (kBdx * kBdy);
  constexpr uint32_t kTileSizePerBdx = 4U;

  // Theoretical streaming DRAM bytes (used by NVBench for effective BW)
  const size_t min_read_bytes =
      static_cast<size_t>(R) * H_qo * D * sizeof(half) +
      2ULL * wl.total_tokens * H_kv * D * sizeof(half) +
      (static_cast<size_t>(R) + 1ULL + wl.total_pages + R) * sizeof(IdType);
  const size_t min_write_bytes = static_cast<size_t>(R) * H_qo * D * sizeof(half);
  state.add_element_count(wl.total_tokens * H_kv, "KV_Tokens");
  state.add_global_memory_reads<char>(min_read_bytes);
  state.add_global_memory_writes<char>(min_write_bytes);

  // Device buffers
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

  // Scheduler workspaces + pinned host buffers for fair Dynamic D2H/H2D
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
  kv_sched::SimtTask* tasks_pinned_h = nullptr;
  int32_t* slot_indptr_d = nullptr;
  int32_t* slot_indptr_pinned_h = nullptr;
  uint32_t* num_tasks_d = nullptr;
  int32_t* perm_d = nullptr;
  int32_t* perm_pinned_h = nullptr;
  int32_t* indptr_pinned_h = nullptr;
  int32_t* seq_lens_pinned_h = nullptr;
  uint32_t* slice_counter_d = nullptr;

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
  CUDA_CHECK(cudaMalloc(&perm_d, kMaxRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&perm_pinned_h, kMaxRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&indptr_pinned_h, (kMaxRows + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&seq_lens_pinned_h, kMaxRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&slice_counter_d, sizeof(uint32_t)));

  std::copy(wl.kv_indptr.begin(), wl.kv_indptr.end(), indptr_pinned_h);
  std::copy(wl.seq_lens.begin(), wl.seq_lens.end(), seq_lens_pinned_h);

  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv(
      H_kv, Bc, D, R, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d,
      indptr_d, last_len_d);
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
  Params base_params(q_d, nullptr, paged_kv, o_d, nullptr, nullptr, H_qo,
                     static_cast<IdType>(H_qo * D), static_cast<IdType>(D),
                     -1, 0.0f, sm_scale, 1.0f, 1e4f);

  auto cc = flashinfer::GetCudaComputeCapability();

  // Pre-build static schedule & prepare FlashInfer plan
  flashinfer::DecodePlanInfo d_plan;
  Params fi_params = base_params;
  DTypeO* fi_tmp_v = nullptr;
  float* fi_tmp_s = nullptr;
  auto work_est =
      flashinfer::BatchDecodeWithPagedKVCacheWorkEstimationDispatched<
          kGroupSize, kHeadDim, kPosMode, AttentionVariant, Params>;

  std::vector<kv_sched::SimtTask> tasks_h;
  std::vector<int32_t> slot_indptr_h;
  std::vector<int32_t> perm_h;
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
      // Simulate reading GPU-computed per-step lengths/indptr to host
      CUDA_CHECK(cudaMemcpyAsync(indptr_pinned_h, indptr_d,
                                 (R + 1) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(seq_lens_pinned_h, last_len_d,
                                 R * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    auto t1 = clk::now();

    if (alg == SchedAlg::FlashInferCxx) {
      CUDA_CHECK(flashinfer::DecodePlan<kHeadDim, kPosMode, AttentionVariant, Params>(
          float_ws_d, kFloatWsBytes, int_ws_d, int_ws_pinned_h, kIntWsBytes,
          d_plan, indptr_pinned_h, R, H_qo, Bc,
          /*enable_cuda_graph=*/false, stream, work_est));
      fi_params = base_params;
      fi_params.padded_batch_size = static_cast<uint32_t>(d_plan.padded_batch_size);
      fi_params.request_indices = flashinfer::GetPtrFromBaseOffset<IdType>(
          int_ws_d, d_plan.request_indices_offset);
      fi_params.kv_tile_indices = flashinfer::GetPtrFromBaseOffset<IdType>(
          int_ws_d, d_plan.kv_tile_indices_offset);
      fi_params.o_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(
          int_ws_d, d_plan.o_indptr_offset);
      fi_params.kv_chunk_size_ptr = flashinfer::GetPtrFromBaseOffset<IdType>(
          int_ws_d, d_plan.kv_chunk_size_ptr_offset);
      if (d_plan.split_kv) {
        fi_params.block_valid_mask = flashinfer::GetPtrFromBaseOffset<bool>(
            int_ws_d, d_plan.block_valid_mask_offset);
        fi_tmp_v = flashinfer::GetPtrFromBaseOffset<DTypeO>(float_ws_d, d_plan.v_offset);
        fi_tmp_s = flashinfer::GetPtrFromBaseOffset<float>(float_ws_d, d_plan.s_offset);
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

    if (alg == SchedAlg::HostMergePath) {
      kv_sched::BuildHostMergePathPlan(wl.kv_indptr, wl.seq_lens, Bc, ctas_per_head,
                                       tasks_h, slot_indptr_h, total_tmp_slots);
    } else if (alg == SchedAlg::HostMergePathSnap) {
      kv_sched::BuildHostMergePathSnappedPlan(
          wl.kv_indptr, wl.seq_lens, Bc, ctas_per_head,
          /*min_split_pages=*/16U, /*min_piece_pages=*/8U, tasks_h,
          slot_indptr_h, total_tmp_slots);
    } else if (alg == SchedAlg::SortLpt) {
      kv_sched::BuildSortLptPermutation(wl.seq_lens, /*sigma=*/4096U, perm_h);
    }
    auto t2 = clk::now();

    if (alg == SchedAlg::SortLpt) {
      std::copy(perm_h.begin(), perm_h.end(), perm_pinned_h);
      CUDA_CHECK(cudaMemcpyAsync(perm_d, perm_pinned_h, R * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
    } else if (alg == SchedAlg::HostMergePath || alg == SchedAlg::HostMergePathSnap) {
      std::copy(tasks_h.begin(), tasks_h.end(), tasks_pinned_h);
      std::copy(slot_indptr_h.begin(), slot_indptr_h.end(), slot_indptr_pinned_h);
      CUDA_CHECK(cudaMemcpyAsync(tasks_d, tasks_pinned_h,
                                 tasks_h.size() * sizeof(kv_sched::SimtTask),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(slot_indptr_d, slot_indptr_pinned_h,
                                 slot_indptr_h.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
    }
    auto t3 = clk::now();
    if (measure) {
      out_d2h_h2d_us += std::chrono::duration<double, std::micro>(t1 - t0).count() +
                        std::chrono::duration<double, std::micro>(t3 - t2).count();
      out_plan_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
    }
  };

  auto launch_gpu_kernels = [&](cudaStream_t stream) {
    DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM(cc, NUM_STAGES_SMEM, {
      const uint32_t smem_bytes =
          flashinfer::ComputeSimtDecodeSmemBytes<kHeadDim, NUM_STAGES_SMEM,
                                                 kTileSizePerBdx, kVecSize, kBdx,
                                                 kBdy, kBdz>(sizeof(half));
      dim3 nthrs(kBdx, kBdy, kBdz);

      if (alg == SchedAlg::FlashInferCxx) {
        CUDA_CHECK(flashinfer::BatchDecodeWithPagedKVCacheDispatched<
                   kHeadDim, kPosMode, AttentionVariant, Params>(
            fi_params, fi_tmp_v, fi_tmp_s, /*enable_pdl=*/false, stream));
      } else if (alg == SchedAlg::TangramAot || alg == SchedAlg::HostMergePath ||
                 alg == SchedAlg::HostMergePathSnap) {
        auto task_kern = kv_sched::UnifiedSimtTaskKernel<
            kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(
            task_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        dim3 nblks(static_cast<uint32_t>(tasks_h.size()), H_kv);
        task_kern<<<nblks, nthrs, smem_bytes, stream>>>(
            base_params, tasks_d, static_cast<uint32_t>(tasks_h.size()),
            tmp_v_d, tmp_s_d);
        if (total_tmp_slots > 0) {
          flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
              <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, slot_indptr_d,
                                              o_d, R, H_qo);
        }
      } else if (alg == SchedAlg::DevMergePath) {
        auto clamped_kern = kv_sched::UnifiedSimtTaskClampedKernel<
            kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(
            clamped_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        kv_sched::OnDeviceMergePathPlanKernel<<<1, 512, 0, stream>>>(
            indptr_d, R, Bc, ctas_per_head, tasks_d, slot_indptr_d, num_tasks_d);
        const uint32_t max_tasks = R + ctas_per_head * 2U;
        dim3 nblks(max_tasks, H_kv);
        clamped_kern<<<nblks, nthrs, smem_bytes, stream>>>(
            base_params, tasks_d, num_tasks_d, tmp_v_d, tmp_s_d);
        flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, slot_indptr_d,
                                            o_d, R, H_qo);
      } else if (alg == SchedAlg::InKernMergePath) {
        auto ink_kern = kv_sched::InKernelMergePathDecodeKernel<
            kGroupSize, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
            kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
        CUDA_CHECK(cudaFuncSetAttribute(
            ink_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        dim3 nblks(ctas_per_head, H_kv);
        ink_kern<<<nblks, nthrs, smem_bytes, stream>>>(base_params, tmp_v_d, tmp_s_d);
        flashinfer::MergePathBoundaryFixupKernel<kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx, 0, stream>>>(tmp_v_d, tmp_s_d, indptr_d, o_d, R,
                                            H_kv, kGroupSize, ctas_per_head);
      } else if (alg == SchedAlg::SortLpt) {
        CUDA_CHECK(cudaMemsetAsync(slice_counter_d, 0, sizeof(uint32_t), stream));
        const uint32_t num_slices = (R + 3U) / 4U;
        const uint32_t total_work = num_slices * H_kv;
        const uint32_t persistent_ctas = std::min(total_work, kMaxPersistentCtas);
        if (persistent_ctas > 0) {
          dim3 nblks(persistent_ctas);
          dim3 lpt_thrs(32, 4);
          kv_sched::SortLptWarpDecodeKernel<kGroupSize, kHeadDim>
              <<<nblks, lpt_thrs, 0, stream>>>(base_params, perm_d, num_slices,
                                               slice_counter_d);
        }
      }
    });
  };

  // Initial static setup (for Tangram or Steady runs)
  if (alg == SchedAlg::TangramAot) {
    kv_sched::BuildTangramStaticPlan(wl.seq_lens, wl.tangram_splits, Bc, tasks_h,
                                     slot_indptr_h, total_tmp_slots);
    CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(),
                          tasks_h.size() * sizeof(kv_sched::SimtTask),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(),
                          slot_indptr_h.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
  } else if (alg == SchedAlg::FlashInferCxx || alg == SchedAlg::HostMergePath ||
             alg == SchedAlg::HostMergePathSnap || alg == SchedAlg::SortLpt) {
    double dummy1 = 0.0, dummy2 = 0.0;
    run_host_plan_step(0, false, dummy1, dummy2);
  }

  // Verification pass
  CUDA_CHECK(cudaMemset(o_d, 0, wl.q_h.size() * sizeof(half)));
  launch_gpu_kernels(0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const float max_err = ComputeMaxErr(o_d, wl.q_h.size(), wl.o_ref_h);
  if (!g_skip_verify() && (std::isnan(max_err) || max_err >= 3e-3f)) {
    throw std::runtime_error("Verification failed for " + alg_name + " on " +
                             wl_name + " max_err=" + std::to_string(max_err));
  }

  // Compute split_slots and MergeStates volume
  if (alg == SchedAlg::FlashInferCxx) {
    if (d_plan.split_kv) {
      const int32_t* o_indptr_h = flashinfer::GetPtrFromBaseOffset<int32_t>(
          int_ws_pinned_h, d_plan.o_indptr_offset);
      split_slots = static_cast<uint32_t>(o_indptr_h[R]) * H_kv;
    }
  } else if (alg == SchedAlg::TangramAot || alg == SchedAlg::HostMergePath ||
             alg == SchedAlg::HostMergePathSnap) {
    split_slots = static_cast<uint32_t>(total_tmp_slots) * H_kv;
  } else if (alg == SchedAlg::DevMergePath) {
    std::vector<int32_t> dev_slot_indptr(R + 1, 0);
    CUDA_CHECK(cudaMemcpy(dev_slot_indptr.data(), slot_indptr_d,
                          (R + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    split_slots = static_cast<uint32_t>(dev_slot_indptr[R]) * H_kv;
  } else if (alg == SchedAlg::InKernMergePath) {
    split_slots = CountInKernelBoundarySlots(wl.kv_indptr, ctas_per_head, H_kv);
  } else {
    split_slots = 0;
  }
  const uint64_t merge_bytes =
      static_cast<uint64_t>(split_slots) * kGroupSize *
      (kHeadDim * sizeof(half) + sizeof(float)) * 2ULL;

  // Diagnostic breakdown + CUDAGraph capture check (outside NVBench timing)
  bool cuda_graph_ok = true;
  if (is_dynamic &&
      (alg == SchedAlg::FlashInferCxx || alg == SchedAlg::HostMergePath ||
       alg == SchedAlg::HostMergePathSnap || alg == SchedAlg::SortLpt)) {
    cuda_graph_ok = false;  // Dynamic per-step host re-plan cannot capture statically
  } else {
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
    launch_gpu_kernels(cap_stream);
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
      launch_gpu_kernels(cap_stream);
      if (cudaStreamEndCapture(cap_stream, &graph) == cudaSuccess && graph != nullptr) {
        if (cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
          CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
          CUDA_CHECK(cudaStreamSynchronize(cap_stream));
          cudaGraphExecDestroy(graph_exec);
        } else {
          cuda_graph_ok = false;
        }
        cudaGraphDestroy(graph);
      } else {
        cuda_graph_ok = false;
      }
    } else {
      cuda_graph_ok = false;
    }
    CUDA_CHECK(cudaStreamDestroy(cap_stream));
  }

  constexpr int kDiagIters = 10;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  double total_kern_ms = 0.0;
  for (int it = 0; it < kDiagIters; ++it) {
    FlushL2(l2_flush_d, static_cast<uint32_t>(it + 1), 0);
    CUDA_CHECK(cudaStreamSynchronize(0));
    if (is_dynamic &&
        (alg == SchedAlg::FlashInferCxx || alg == SchedAlg::HostMergePath ||
         alg == SchedAlg::HostMergePathSnap || alg == SchedAlg::SortLpt)) {
      run_host_plan_step(0, true, d2h_h2d_us, plan_us);
    }
    CUDA_CHECK(cudaEventRecord(ev0, 0));
    launch_gpu_kernels(0);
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

  auto add_f64_summary = [&](const char* tag, const char* display, double val) {
    auto& s = state.add_summary(tag);
    s.set_string("name", display);
    s.set_float64("value", val);
  };
  auto add_i64_summary = [&](const char* tag, const char* display, nvbench::int64_t val) {
    auto& s = state.add_summary(tag);
    s.set_string("name", display);
    s.set_int64("value", val);
  };

  add_f64_summary("Plan_us", "Plan (us)", plan_us);
  add_f64_summary("D2H_H2D_us", "D2H+H2D (us)", d2h_h2d_us);
  add_f64_summary("Kernel_us", "Kernel (us)", kernel_us);
  add_i64_summary("Split_Slots", "Split Slots", static_cast<nvbench::int64_t>(split_slots));
  add_i64_summary("Merge_Bytes", "Merge Bytes", static_cast<nvbench::int64_t>(merge_bytes));
  add_i64_summary("CUDAGraph_OK", "CUDAGraph OK", static_cast<nvbench::int64_t>(cuda_graph_ok ? 1 : 0));
  add_f64_summary("MaxErr", "MaxErr", static_cast<double>(max_err));

  const std::string nvtx_label = wl_name + ":" + alg_name + ":" + mode_name;
  uint32_t flush_seed = 100U;

  if (!is_dynamic) {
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
  } else {
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer,
               [&](nvbench::launch& launch, auto& timer) {
                 cudaStream_t stream = launch.get_stream().get_stream();
                 FlushL2(l2_flush_d, ++flush_seed, stream);
                 CUDA_CHECK(cudaStreamSynchronize(stream));
                 timer.start();
                 nvtxRangePushA("kv_exec");
                 nvtxRangePushA(nvtx_label.c_str());
                 if (alg == SchedAlg::FlashInferCxx ||
                     alg == SchedAlg::HostMergePath ||
                     alg == SchedAlg::HostMergePathSnap ||
                     alg == SchedAlg::SortLpt) {
                   double d1 = 0.0, d2 = 0.0;
                   run_host_plan_step(stream, false, d1, d2);
                 }
                 launch_gpu_kernels(stream);
                 nvtxRangePop();
                 nvtxRangePop();
                 timer.stop();
               });
  }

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
  CUDA_CHECK(cudaFreeHost(tasks_pinned_h));
  CUDA_CHECK(cudaFree(slot_indptr_d));
  CUDA_CHECK(cudaFreeHost(slot_indptr_pinned_h));
  CUDA_CHECK(cudaFree(num_tasks_d));
  CUDA_CHECK(cudaFree(perm_d));
  CUDA_CHECK(cudaFreeHost(perm_pinned_h));
  CUDA_CHECK(cudaFreeHost(indptr_pinned_h));
  CUDA_CHECK(cudaFreeHost(seq_lens_pinned_h));
  CUDA_CHECK(cudaFree(slice_counter_d));
}

}  // namespace

NVBENCH_BENCH(bench_kv_decode)
    .add_string_axis("Alg", {
        "FlashInfer_Cxx",
        "Tangram_AOT",
        "Sort_LPT",
        "Host_MergePath",
        "Host_MergePath_Snap",
        "Dev_MergePath",
        "InKern_MergePath",
    })
    .add_string_axis("Mode", {"Steady", "Dynamic"})
    .add_string_axis("Workload", {
        "Uniform_2048",
        "Uniform_Range",
        "Zipf_1.2",
        "Zipf_1.5",
        "Zipf_2.0",
        "Extreme_Outlier",
        "AdaKV_Churn",
        "Twilight_Dynamic",
    })
    .add_int64_axis("B", {16, 64, 256})
    .add_int64_axis("Bc", {1, 4, 16, 32, 64});

#undef NVBENCH_MAIN_CUSTOM_ARGS_HANDLER
#define NVBENCH_MAIN_CUSTOM_ARGS_HANDLER(args) parse_custom_args(args)
#include <nvbench/main.cuh>
NVBENCH_MAIN