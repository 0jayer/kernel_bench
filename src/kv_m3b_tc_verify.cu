#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <thread>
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
constexpr uint32_t kKvHeads = 8;
constexpr uint32_t kPageSize = 16;

struct VerifyCase {
  std::string label;
  uint32_t R = 0;
  uint32_t H_kv = 0;
  uint32_t g = 1;
  uint32_t total_pages = 0;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
};

VerifyCase MakeRequestCase(const std::string& label, uint32_t g,
                           const std::vector<int32_t>& lens, uint32_t seed) {
  VerifyCase c;
  c.label = label;
  c.R = static_cast<uint32_t>(lens.size());
  c.H_kv = kKvHeads;
  c.g = g;
  c.seq_lens = lens;
  c.kv_indptr.assign(c.R + 1, 0);
  c.kv_last_page_len.assign(c.R, kPageSize);
  for (uint32_t r = 0; r < c.R; ++r) {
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

VerifyCase MakeGroupVarlenCase(const std::string& label, uint32_t B, uint32_t g, uint32_t seed) {
  static const auto tr_g1 = kv_trace::LoadTraceFile("traces/twilight_g1_qwen3_4b.trace");
  static const auto tr_g4 = kv_trace::LoadTraceFile("traces/twilight_g4_qwen3_4b.trace");
  const auto& lvec = ((g == 1) ? tr_g1 : tr_g4).layers[6U];

  VerifyCase c;
  c.label = label;
  c.R = B * kKvHeads;
  c.H_kv = 1;
  c.g = g;
  c.seq_lens.resize(c.R);
  c.kv_indptr.assign(c.R + 1, 0);
  c.kv_last_page_len.assign(c.R, kPageSize);
  for (uint32_t r = 0; r < c.R; ++r) {
    int32_t len = lvec[r % lvec.size()];
    c.seq_lens[r] = len;
    int32_t pages = (len + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
    c.kv_indptr[r + 1] = c.kv_indptr[r] + pages;
    int32_t rem = len % static_cast<int32_t>(kPageSize);
    c.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(kPageSize) : rem;
  }
  uint32_t max_hp = 0;
  for (uint32_t h = 0; h < kKvHeads; ++h) {
    uint32_t hp = 0;
    for (uint32_t b = 0; b < B; ++b) hp += static_cast<uint32_t>(c.kv_indptr[b * kKvHeads + h + 1] - c.kv_indptr[b * kKvHeads + h]);
    max_hp = std::max(max_hp, hp);
  }
  c.total_pages = max_hp * kKvHeads;
  c.kv_indices.resize(static_cast<size_t>(c.kv_indptr.back()));
  std::mt19937 rng(seed);
  std::vector<int32_t> perm(max_hp);
  for (uint32_t h = 0; h < kKvHeads; ++h) {
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    size_t cur = 0;
    for (uint32_t b = 0; b < B; ++b) {
      uint32_t r = b * kKvHeads + h;
      for (int32_t idx = c.kv_indptr[r]; idx < c.kv_indptr[r + 1]; ++idx) {
        c.kv_indices[idx] = perm[cur++] * static_cast<int32_t>(kKvHeads) + static_cast<int32_t>(h);
      }
    }
  }
  return c;
}

std::vector<float> CpuRef(const VerifyCase& c, const std::vector<half>& q_h,
                          const std::vector<half>& k_h, const std::vector<half>& v_h) {
  const uint32_t H_qo = c.H_kv * c.g;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  std::vector<float> out(static_cast<size_t>(c.R) * H_qo * kHeadDim, 0.0f);
  const uint32_t nthr = std::min(std::max(1U, std::thread::hardware_concurrency()), std::max(1U, c.R));
  auto worker = [&](uint32_t r0, uint32_t r1) {
    std::vector<float> logits, qf(kHeadDim);
    for (uint32_t r = r0; r < r1; ++r) {
      int32_t kv_len = c.seq_lens[r], pb = c.kv_indptr[r];
      logits.resize(kv_len);
      for (uint32_t h_qo = 0; h_qo < H_qo; ++h_qo) {
        uint32_t h_kv = h_qo / c.g;
        const half* qp = q_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim; ++d) qf[d] = __half2float(qp[d]);
        float mx = -INFINITY;
        for (int32_t t = 0; t < kv_len; ++t) {
          int32_t pp = c.kv_indices[pb + t / static_cast<int32_t>(kPageSize)];
          const half* kp = k_h.data() + (((static_cast<size_t>(pp) * c.H_kv + h_kv) * kPageSize + (t % static_cast<int32_t>(kPageSize))) * kHeadDim);
          float dot = 0.0f;
          for (uint32_t d = 0; d < kHeadDim; ++d) dot += qf[d] * __half2float(kp[d]);
          logits[t] = dot * scale;
          mx = std::max(mx, logits[t]);
        }
        double sum = 0.0;
        for (int32_t t = 0; t < kv_len; ++t) { double e = std::exp(double(logits[t] - mx)); logits[t] = float(e); sum += e; }
        float inv = float(1.0 / sum);
        float* op = out.data() + (static_cast<size_t>(r) * H_qo + h_qo) * kHeadDim;
        for (int32_t t = 0; t < kv_len; ++t) {
          float w = logits[t] * inv;
          int32_t pp = c.kv_indices[pb + t / static_cast<int32_t>(kPageSize)];
          const half* vp = v_h.data() + (((static_cast<size_t>(pp) * c.H_kv + h_kv) * kPageSize + (t % static_cast<int32_t>(kPageSize))) * kHeadDim);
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

bool VerifyCaseAllScheds(const VerifyCase& c) {
  const uint32_t R = c.R, H_kv = c.H_kv, H_qo = H_kv * c.g;
  const uint32_t ctas_per_head = std::max(1U, 72U / H_kv);

  std::mt19937 rng(42 + R + c.g);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<half> q_h(static_cast<size_t>(R) * H_qo * kHeadDim);
  std::vector<half> k_h(static_cast<size_t>(c.total_pages) * H_kv * kPageSize * kHeadDim);
  std::vector<half> v_h(k_h.size());
  for (auto& x : q_h) x = __float2half(nd(rng));
  for (auto& x : k_h) x = __float2half(nd(rng));
  for (auto& x : v_h) x = __float2half(nd(rng));
  auto ref_h = CpuRef(c, q_h, k_h, v_h);

  std::vector<int32_t> qo_indptr(R + 1);
  std::iota(qo_indptr.begin(), qo_indptr.end(), 0);

  half *q_d, *k_d, *v_d, *o_d, *tmp_v_d;
  float* tmp_s_d;
  int32_t *qo_d, *indptr_d, *indices_d, *last_d, *slot_indptr_d;
  kv_sched::SimtTask* tasks_d;
  uint32_t* num_tasks_d;
  constexpr size_t kMaxTasks = 8192;

  CUDA_CHECK(cudaMalloc(&q_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&k_d, k_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&v_d, v_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&o_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&qo_d, qo_indptr.size() * 4));
  CUDA_CHECK(cudaMalloc(&indptr_d, c.kv_indptr.size() * 4));
  CUDA_CHECK(cudaMalloc(&indices_d, c.kv_indices.size() * 4));
  CUDA_CHECK(cudaMalloc(&last_d, c.kv_last_page_len.size() * 4));
  CUDA_CHECK(cudaMalloc(&tmp_v_d, kMaxTasks * H_qo * kHeadDim * 2));
  CUDA_CHECK(cudaMalloc(&tmp_s_d, kMaxTasks * H_qo * 4));
  CUDA_CHECK(cudaMalloc(&tasks_d, kMaxTasks * sizeof(kv_sched::SimtTask)));
  CUDA_CHECK(cudaMalloc(&slot_indptr_d, (R + 1) * 4));
  CUDA_CHECK(cudaMalloc(&num_tasks_d, 4));

  CUDA_CHECK(cudaMemcpy(q_d, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(k_d, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v_d, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(qo_d, qo_indptr.data(), qo_indptr.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indptr_d, c.kv_indptr.data(), c.kv_indptr.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indices_d, c.kv_indices.data(), c.kv_indices.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(last_d, c.kv_last_page_len.data(), c.kv_last_page_len.size() * 4, cudaMemcpyHostToDevice));

  using Params = flashinfer::BatchPrefillPagedParams<half, half, half, int32_t>;
  using Variant = flashinfer::DefaultAttention<false, false, false, false>;
  flashinfer::paged_kv_t<half, int32_t> pkv(H_kv, kPageSize, kHeadDim, R, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d, indptr_d, last_d);
  Params p(q_d, pkv, nullptr, qo_d, nullptr, nullptr, o_d, nullptr, nullptr, H_qo, H_qo * kHeadDim, kHeadDim, -1, 0.f, 1.f / std::sqrt(float(kHeadDim)), 1.f, 1e4f);

  auto check_err = [&](const char* alg) {
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<half> oh(q_h.size());
    CUDA_CHECK(cudaMemcpy(oh.data(), o_d, oh.size() * 2, cudaMemcpyDeviceToHost));
    float mx = 0.f;
    for (size_t i = 0; i < oh.size(); ++i) mx = std::max(mx, std::fabs(__half2float(oh[i]) - ref_h[i]));
    bool pass = !std::isnan(mx) && mx < 3e-3f;
    std::printf("  %-18s %-14s g=%u R=%3u Hkv=%u | max_err=%.5f [%s]\n",
                c.label.c_str(), alg, c.g, R, H_kv, mx, pass ? "PASS" : "FAIL");
    return pass;
  };

  bool ok = true;
  std::vector<kv_sched::SimtTask> tasks_h;
  std::vector<int32_t> slot_indptr_h;
  int32_t slots = 0;

  // 1) Host_MergePath_TC
  kv_sched::BuildHostMergePathPlan(c.kv_indptr, c.seq_lens, kPageSize, ctas_per_head, tasks_h, slot_indptr_h, slots);
  CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * 2));
  CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<true, 16, kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kNone, false, flashinfer::MaskMode::kNone, false, Variant, Params>(
      p, tasks_d, static_cast<uint32_t>(tasks_h.size()), nullptr, tmp_v_d, tmp_s_d, slot_indptr_d, slots > 0, 0)));
  ok &= check_err("Host_MP_TC");

  // 2) Host_MergePath_Snap_TC
  kv_sched::BuildHostMergePathSnappedPlan(c.kv_indptr, c.seq_lens, kPageSize, ctas_per_head, 16U, 8U, tasks_h, slot_indptr_h, slots);
  CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * 2));
  CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<true, 16, kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kNone, false, flashinfer::MaskMode::kNone, false, Variant, Params>(
      p, tasks_d, static_cast<uint32_t>(tasks_h.size()), nullptr, tmp_v_d, tmp_s_d, slot_indptr_d, slots > 0, 0)));
  ok &= check_err("Host_MP_Snap_TC");

  // 3) Dev_MergePath_TC (GPU planner + UnifiedTcTaskDispatched)
  CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * 2));
  kv_sched::OnDeviceMergePathPlanKernel<<<1, 512, 0, 0>>>(
      indptr_d, R, kPageSize, ctas_per_head, tasks_d, slot_indptr_d, num_tasks_d);
  CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<true, 16, kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kNone, false, flashinfer::MaskMode::kNone, false, Variant, Params>(
      p, tasks_d, R + ctas_per_head * 2U, num_tasks_d, tmp_v_d, tmp_s_d, slot_indptr_d, true, 0)));
  ok &= check_err("Dev_MP_TC");

  // 4) Sort_LPT_TC (unsplit descending)
  std::vector<int32_t> order(R);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return c.seq_lens[a] > c.seq_lens[b]; });
  tasks_h.clear();
  for (int32_t r : order) tasks_h.push_back({r, 0U, static_cast<uint32_t>(c.seq_lens[r]), -1});
  CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * 2));
  CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<true, 16, kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kNone, false, flashinfer::MaskMode::kNone, false, Variant, Params>(
      p, tasks_d, R, nullptr, tmp_v_d, tmp_s_d, nullptr, false, 0)));
  ok &= check_err("Sort_LPT_TC");

  // 5) Tangram_AOT_TC
  std::vector<int32_t> splits(R, std::max(1, static_cast<int32_t>((72U + R * H_kv - 1U) / (R * H_kv))));
  kv_sched::BuildTangramStaticPlan(c.seq_lens, splits, kPageSize, tasks_h, slot_indptr_h, slots);
  CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * 2));
  CUDA_CHECK((flashinfer::UnifiedTcTaskDispatched<true, 16, kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kNone, false, flashinfer::MaskMode::kNone, false, Variant, Params>(
      p, tasks_d, static_cast<uint32_t>(tasks_h.size()), nullptr, tmp_v_d, tmp_s_d, slot_indptr_d, slots > 0, 0)));
  ok &= check_err("Tangram_AOT_TC");

  CUDA_CHECK(cudaFree(q_d)); CUDA_CHECK(cudaFree(k_d)); CUDA_CHECK(cudaFree(v_d)); CUDA_CHECK(cudaFree(o_d));
  CUDA_CHECK(cudaFree(qo_d)); CUDA_CHECK(cudaFree(indptr_d)); CUDA_CHECK(cudaFree(indices_d)); CUDA_CHECK(cudaFree(last_d));
  CUDA_CHECK(cudaFree(tmp_v_d)); CUDA_CHECK(cudaFree(tmp_s_d)); CUDA_CHECK(cudaFree(tasks_d));
  CUDA_CHECK(cudaFree(slot_indptr_d)); CUDA_CHECK(cudaFree(num_tasks_d));
  return ok;
}

}  // namespace

int main() {
  std::printf("=== M3B Step 2: True 2D Merge-Path on Tensor-Core prefill.cuh (CTA_TILE_Q=16) Verify ===\n");
  bool all_ok = true;
  for (uint32_t g : {1U, 4U, 8U}) {
    all_ok &= VerifyCaseAllScheds(MakeRequestCase("Outlier_B4", g, {32768, 17, 128, 513}, 100 + g));
    std::vector<int32_t> l16(16, 127); l16[0] = 32768; l16[1] = 1; l16[2] = 16; l16[3] = 17;
    all_ok &= VerifyCaseAllScheds(MakeRequestCase("Outlier_B16", g, l16, 200 + g));
    all_ok &= VerifyCaseAllScheds(MakeGroupVarlenCase("LBv2_Twil_B8", 8, g, 300 + g));
  }
  std::printf("\nOverall M3B Step 2 Parity Gate: %s\n", all_ok ? "ALL 45/45 PASSED" : "FAILED");
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
