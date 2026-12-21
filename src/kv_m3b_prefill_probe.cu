#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
#include <vector>

#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/pos_enc.cuh>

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
constexpr size_t kFlushBytes = 64ULL * 1024 * 1024;

__global__ void FlushL2(uint4* buf, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    buf[i] = make_uint4(seed, seed + 1U, seed + 2U, seed + 3U);
  }
}

struct ProbeCase {
  uint32_t R = 0;
  uint32_t H_kv = 0;
  uint32_t total_pages = 0;
  uint64_t total_tokens = 0;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
};

ProbeCase BuildRequestCase(const std::vector<int32_t>& lens, uint32_t seed) {
  ProbeCase c;
  c.R = static_cast<uint32_t>(lens.size());
  c.H_kv = kPhysicalKvHeads;
  c.seq_lens = lens;
  c.kv_indptr.assign(c.R + 1, 0);
  c.kv_last_page_len.assign(c.R, kPageSize);
  for (uint32_t r = 0; r < c.R; ++r) {
    c.total_tokens += static_cast<uint64_t>(lens[r]);
    int32_t pages = (lens[r] + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
    c.kv_indptr[r + 1] = c.kv_indptr[r] + pages;
    int32_t rem = lens[r] % static_cast<int32_t>(kPageSize);
    c.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(kPageSize) : rem;
  }
  c.total_pages = static_cast<uint32_t>(c.kv_indptr.back());
  c.kv_indices.resize(c.total_pages);
  std::iota(c.kv_indices.begin(), c.kv_indices.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(c.kv_indices.begin(), c.kv_indices.end(), rng);
  return c;
}

ProbeCase BuildGroupVarlenTwilightCase(uint32_t B, uint32_t g, uint32_t seed) {
  static const auto tr_g1 = kv_trace::LoadTraceFile("traces/longbench_v2_twilight_g1_qwen3_4b.trace");
  static const auto tr_g4 = kv_trace::LoadTraceFile("traces/longbench_v2_twilight_g4_qwen3_4b.trace");
  const auto& tr = (g == 1) ? tr_g1 : tr_g4;
  const auto& lvec = tr.layers[6U];
  const uint32_t num_prompts = static_cast<uint32_t>(lvec.size()) / kPhysicalKvHeads;
  const uint32_t offset = (num_prompts >= 32U) ? (num_prompts / 2U) : 0U;

  ProbeCase c;
  c.R = B * kPhysicalKvHeads;
  c.H_kv = 1;
  c.seq_lens.resize(c.R);
  c.kv_indptr.assign(c.R + 1, 0);
  c.kv_last_page_len.assign(c.R, kPageSize);
  for (uint32_t b = 0; b < B; ++b) {
    const uint32_t p = (offset + b) % num_prompts;
    for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
      uint32_t r = b * kPhysicalKvHeads + h;
      int32_t len = lvec[p * kPhysicalKvHeads + h];
      c.seq_lens[r] = len;
      c.total_tokens += static_cast<uint64_t>(len);
      int32_t pages = (len + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
      c.kv_indptr[r + 1] = c.kv_indptr[r] + pages;
      int32_t rem = len % static_cast<int32_t>(kPageSize);
      c.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(kPageSize) : rem;
    }
  }
  uint32_t max_head_pages = 0;
  for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
    uint32_t hp = 0;
    for (uint32_t b = 0; b < B; ++b) {
      uint32_t r = b * kPhysicalKvHeads + h;
      hp += static_cast<uint32_t>(c.kv_indptr[r + 1] - c.kv_indptr[r]);
    }
    max_head_pages = std::max(max_head_pages, hp);
  }
  c.total_pages = max_head_pages * kPhysicalKvHeads;
  c.kv_indices.resize(static_cast<size_t>(c.kv_indptr.back()));
  std::mt19937 rng(seed);
  std::vector<int32_t> perm(max_head_pages);
  for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    size_t cur = 0;
    for (uint32_t b = 0; b < B; ++b) {
      uint32_t r = b * kPhysicalKvHeads + h;
      for (int32_t idx = c.kv_indptr[r]; idx < c.kv_indptr[r + 1]; ++idx) {
        c.kv_indices[idx] = perm[cur++] * static_cast<int32_t>(kPhysicalKvHeads) + static_cast<int32_t>(h);
      }
    }
  }
  return c;
}

std::vector<float> ComputeCpuRef(const ProbeCase& c, uint32_t g,
                                 const std::vector<half>& q_h,
                                 const std::vector<half>& k_h,
                                 const std::vector<half>& v_h) {
  const uint32_t H_kv = c.H_kv;
  const uint32_t H_qo = H_kv * g;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  std::vector<float> out(static_cast<size_t>(c.R) * H_qo * kHeadDim, 0.0f);
  const uint32_t nthr = std::min(std::max(1U, std::thread::hardware_concurrency()), std::max(1U, c.R));

  auto worker = [&](uint32_t r0, uint32_t r1) {
    std::vector<float> logits;
    std::vector<float> qf(kHeadDim);
    for (uint32_t r = r0; r < r1; ++r) {
      const int32_t kv_len = c.seq_lens[r];
      const int32_t pb = c.kv_indptr[r];
      logits.resize(static_cast<size_t>(kv_len));
      for (uint32_t h_qo = 0; h_qo < H_qo; ++h_qo) {
        const uint32_t h_kv = h_qo / g;
        const half* qp = q_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim; ++d) qf[d] = __half2float(qp[d]);
        float mx = -INFINITY;
        for (int32_t t = 0; t < kv_len; ++t) {
          int32_t pp = c.kv_indices[pb + t / static_cast<int32_t>(kPageSize)];
          const half* kp = k_h.data() + (((static_cast<size_t>(pp) * H_kv + h_kv) * kPageSize + (t % static_cast<int32_t>(kPageSize))) * kHeadDim);
          float dot = 0.0f;
          for (uint32_t d = 0; d < kHeadDim; ++d) dot += qf[d] * __half2float(kp[d]);
          logits[t] = dot * scale;
          mx = std::max(mx, logits[t]);
        }
        double sum = 0.0;
        for (int32_t t = 0; t < kv_len; ++t) {
          double e = std::exp(static_cast<double>(logits[t] - mx));
          logits[t] = static_cast<float>(e);
          sum += e;
        }
        float inv = static_cast<float>(1.0 / sum);
        float* op = out.data() + (static_cast<size_t>(r) * H_qo + h_qo) * kHeadDim;
        for (int32_t t = 0; t < kv_len; ++t) {
          float w = logits[t] * inv;
          int32_t pp = c.kv_indices[pb + t / static_cast<int32_t>(kPageSize)];
          const half* vp = v_h.data() + (((static_cast<size_t>(pp) * H_kv + h_kv) * kPageSize + (t % static_cast<int32_t>(kPageSize))) * kHeadDim);
          for (uint32_t d = 0; d < kHeadDim; ++d) op[d] += w * __half2float(vp[d]);
        }
      }
    }
  };

  std::vector<std::thread> threads;
  uint32_t chunk = (c.R + nthr - 1U) / nthr;
  for (uint32_t t = 0; t < nthr; ++t) {
    uint32_t a = t * chunk, b = std::min(c.R, a + chunk);
    if (a < b) threads.emplace_back(worker, a, b);
  }
  for (auto& th : threads) th.join();
  return out;
}

void ProbePoint(const std::string& wl_name, uint32_t G, uint32_t B) {
  const uint32_t seed = 6160U + B * 17U + G * 13U;
  ProbeCase c;
  if (wl_name == "Uniform_2048") {
    c = BuildRequestCase(std::vector<int32_t>(B, 2048), seed);
  } else if (wl_name == "Extreme_Outlier") {
    std::vector<int32_t> lens(B, 128);
    lens[0] = 32768;
    c = BuildRequestCase(lens, seed);
  } else {
    c = BuildGroupVarlenTwilightCase(B, G, seed);
  }

  const uint32_t R = c.R;
  const uint32_t H_kv = c.H_kv;
  const uint32_t H_qo = H_kv * G;

  std::vector<int32_t> qo_indptr(R + 1);
  std::iota(qo_indptr.begin(), qo_indptr.end(), 0);

  std::mt19937 rng(seed + 999U);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<half> q_h(static_cast<size_t>(R) * H_qo * kHeadDim);
  std::vector<half> k_h(static_cast<size_t>(c.total_pages) * H_kv * kPageSize * kHeadDim);
  std::vector<half> v_h(k_h.size());
  for (auto& x : q_h) x = __float2half(nd(rng));
  for (auto& x : k_h) x = __float2half(nd(rng));
  for (auto& x : v_h) x = __float2half(nd(rng));

  auto ref_h = ComputeCpuRef(c, G, q_h, k_h, v_h);

  half *q_d, *k_d, *v_d, *o_d;
  int32_t *qo_d, *indptr_d, *indices_d, *last_d;
  uint4* flush_d;
  void *fws_d, *iws_d, *iws_h;
  constexpr size_t kFws = 256ULL * 1024 * 1024, kIws = 16ULL * 1024 * 1024;
  CUDA_CHECK(cudaMalloc(&q_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&k_d, k_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&v_d, v_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&o_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&qo_d, qo_indptr.size() * 4));
  CUDA_CHECK(cudaMalloc(&indptr_d, c.kv_indptr.size() * 4));
  CUDA_CHECK(cudaMalloc(&indices_d, c.kv_indices.size() * 4));
  CUDA_CHECK(cudaMalloc(&last_d, c.kv_last_page_len.size() * 4));
  CUDA_CHECK(cudaMalloc(&flush_d, kFlushBytes));
  CUDA_CHECK(cudaMalloc(&fws_d, kFws));
  CUDA_CHECK(cudaMalloc(&iws_d, kIws));
  CUDA_CHECK(cudaMallocHost(&iws_h, kIws));

  CUDA_CHECK(cudaMemcpy(q_d, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(k_d, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v_d, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(qo_d, qo_indptr.data(), qo_indptr.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indptr_d, c.kv_indptr.data(), c.kv_indptr.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indices_d, c.kv_indices.data(), c.kv_indices.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(last_d, c.kv_last_page_len.data(), c.kv_last_page_len.size() * 4, cudaMemcpyHostToDevice));

  using Params = flashinfer::BatchPrefillPagedParams<half, half, half, int32_t>;
  using Variant = flashinfer::DefaultAttention<false, false, false, false>;

  flashinfer::PrefillPlanInfo p_plan;
  auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(flashinfer::PrefillPlan<int32_t>(
      fws_d, kFws, iws_d, iws_h, kIws, p_plan,
      qo_indptr.data(), c.kv_indptr.data(), R, R, H_qo, H_kv, kHeadDim, kHeadDim, kPageSize,
      false, 2, -1, -1, false, 0, 1, false, 0, 2));
  CUDA_CHECK(cudaDeviceSynchronize());
  auto t1 = std::chrono::steady_clock::now();
  double plan_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

  flashinfer::paged_kv_t<half, int32_t> pkv(H_kv, kPageSize, kHeadDim, R, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d, indptr_d, last_d);
  Params p(q_d, pkv, nullptr, qo_d, nullptr, nullptr, o_d, nullptr, nullptr, H_qo, H_qo * kHeadDim, kHeadDim, -1, 0.f, 1.f / std::sqrt(float(kHeadDim)), 1.f, 1e4f);
  p.padded_batch_size = static_cast<uint32_t>(p_plan.padded_batch_size);
  p.max_total_num_rows = static_cast<uint32_t>(p_plan.total_num_rows);
  p.request_indices = flashinfer::GetPtrFromBaseOffset<int32_t>(iws_d, p_plan.request_indices_offset);
  p.qo_tile_indices = flashinfer::GetPtrFromBaseOffset<int32_t>(iws_d, p_plan.qo_tile_indices_offset);
  p.kv_tile_indices = flashinfer::GetPtrFromBaseOffset<int32_t>(iws_d, p_plan.kv_tile_indices_offset);
  p.o_indptr = flashinfer::GetPtrFromBaseOffset<int32_t>(iws_d, p_plan.o_indptr_offset);
  p.kv_chunk_size_ptr = flashinfer::GetPtrFromBaseOffset<int32_t>(iws_d, p_plan.kv_chunk_size_ptr_offset);

  int32_t chunk_sz = *flashinfer::GetPtrFromBaseOffset<int32_t>(iws_h, p_plan.kv_chunk_size_ptr_offset);
  int32_t split_slots = 0;
  half* tmp_v = nullptr;
  float* tmp_s = nullptr;
  if (p_plan.split_kv) {
    p.merge_indptr = flashinfer::GetPtrFromBaseOffset<int32_t>(iws_d, p_plan.merge_indptr_offset);
    tmp_v = flashinfer::GetPtrFromBaseOffset<half>(fws_d, p_plan.v_offset);
    tmp_s = flashinfer::GetPtrFromBaseOffset<float>(fws_d, p_plan.s_offset);
    split_slots = flashinfer::GetPtrFromBaseOffset<int32_t>(iws_h, p_plan.o_indptr_offset)[R] * static_cast<int32_t>(H_kv);
  }

  // Verify parity first
  CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * 2));
  CUDA_CHECK((flashinfer::BatchPrefillWithPagedKVCacheDispatched<
              true, 16, kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kNone, false,
              flashinfer::MaskMode::kNone, false, Variant, Params>(p, tmp_v, tmp_s, false, 0)));
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<half> oh(q_h.size());
  CUDA_CHECK(cudaMemcpy(oh.data(), o_d, oh.size() * 2, cudaMemcpyDeviceToHost));
  float max_err = 0.f;
  for (size_t i = 0; i < oh.size(); ++i) max_err = std::max(max_err, std::fabs(__half2float(oh[i]) - ref_h[i]));
  if (std::isnan(max_err) || max_err >= 3e-3f) {
    std::fprintf(stderr, "VERIFY FAIL: %s g=%u B=%u err=%f\n", wl_name.c_str(), G, B, max_err);
    std::exit(EXIT_FAILURE);
  }

  // Timed GPU runs with 64 MiB L2 flush
  cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
  double sum_ms = 0.0;
  for (int it = 0; it < 20; ++it) {
    FlushL2<<<256, 256>>>(flush_d, kFlushBytes / 16, it + 1);
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK((flashinfer::BatchPrefillWithPagedKVCacheDispatched<
                true, 16, kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kNone, false,
                flashinfer::MaskMode::kNone, false, Variant, Params>(p, tmp_v, tmp_s, false, 0)));
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (it >= 5) sum_ms += ms;
  }
  CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));

  double us = (sum_ms / 15.0) * 1000.0;
  double bytes = double(R) * H_qo * kHeadDim * 4.0 +
                 2.0 * double(c.total_tokens) * H_kv * kHeadDim * 2.0 +
                 double(R + 1U + c.total_pages + R) * 4.0;
  double bw = (bytes / (us * 1e-6)) / 1e9;
  std::printf("%-15s g=%u B=%2u Hkv=%u | tile_q=%ld split=%d padB=%3ld chunk=%5d slots=%4d | plan=%5.1f us | dur=%7.1f us (%5.1f GB/s, %4.1f%%) err=%.5f\n",
              wl_name.c_str(), G, B, H_kv, p_plan.cta_tile_q, p_plan.split_kv ? 1 : 0,
              p_plan.padded_batch_size, chunk_sz, split_slots, plan_us, us, bw,
              100.0 * bw / 448.0, max_err);

  CUDA_CHECK(cudaFree(q_d)); CUDA_CHECK(cudaFree(k_d)); CUDA_CHECK(cudaFree(v_d)); CUDA_CHECK(cudaFree(o_d));
  CUDA_CHECK(cudaFree(qo_d)); CUDA_CHECK(cudaFree(indptr_d)); CUDA_CHECK(cudaFree(indices_d)); CUDA_CHECK(cudaFree(last_d));
  CUDA_CHECK(cudaFree(flush_d)); CUDA_CHECK(cudaFree(fws_d)); CUDA_CHECK(cudaFree(iws_d)); CUDA_CHECK(cudaFreeHost(iws_h));
}

}  // namespace

int main() {
  std::printf("=== M3B Step 1: Unmodified FlashInfer PrefillPlan + TC16 Probe (sm_120) ===\n");
  for (const char* wl : {"Uniform_2048", "Extreme_Outlier", "LBv2_Twilight"}) {
    for (uint32_t g : {1U, 4U, 8U}) {
      for (uint32_t b : {4U, 16U, 64U}) {
        ProbePoint(wl, g, b);
      }
    }
  }
  return 0;
}
