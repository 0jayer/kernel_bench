#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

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

struct PagedTestCase {
  uint32_t num_rows;
  uint32_t num_kv_heads;
  uint32_t group_size;
  uint32_t page_size;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
  uint32_t total_pages = 0;
};

PagedTestCase MakeRandomPagedCase(uint32_t num_rows, uint32_t num_kv_heads,
                                  uint32_t group_size, uint32_t page_size,
                                  const std::vector<int32_t>& seq_lens,
                                  uint32_t seed) {
  PagedTestCase tc;
  tc.num_rows = num_rows;
  tc.num_kv_heads = num_kv_heads;
  tc.group_size = group_size;
  tc.page_size = page_size;
  tc.seq_lens = seq_lens;

  tc.kv_indptr.resize(num_rows + 1, 0);
  tc.kv_last_page_len.resize(num_rows, 1);
  for (uint32_t r = 0; r < num_rows; ++r) {
    int32_t len = seq_lens[r];
    int32_t pages = (len + static_cast<int32_t>(page_size) - 1) /
                    static_cast<int32_t>(page_size);
    tc.kv_indptr[r + 1] = tc.kv_indptr[r] + pages;
    int32_t rem = len % static_cast<int32_t>(page_size);
    tc.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(page_size) : rem;
  }
  tc.total_pages = static_cast<uint32_t>(tc.kv_indptr.back());
  tc.kv_indices.resize(tc.total_pages);
  std::iota(tc.kv_indices.begin(), tc.kv_indices.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(tc.kv_indices.begin(), tc.kv_indices.end(), rng);
  return tc;
}

PagedTestCase MakeGroupVarlenCase(uint32_t batch_size, uint32_t group_size,
                                  uint32_t page_size,
                                  const std::vector<int32_t>& per_row_lens,
                                  uint32_t seed) {
  const uint32_t num_rows = batch_size * kPhysicalKvHeads;
  PagedTestCase tc;
  tc.num_rows = num_rows;
  tc.num_kv_heads = 1;
  tc.group_size = group_size;
  tc.page_size = page_size;
  tc.seq_lens = per_row_lens;

  tc.kv_indptr.resize(num_rows + 1, 0);
  tc.kv_last_page_len.resize(num_rows, 1);

  for (uint32_t b = 0; b < batch_size; ++b) {
    for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
      uint32_t r = b * kPhysicalKvHeads + h;
      int32_t len = per_row_lens[r];
      int32_t pages = (len + static_cast<int32_t>(page_size) - 1) /
                      static_cast<int32_t>(page_size);
      tc.kv_indptr[r + 1] = tc.kv_indptr[r] + pages;
      int32_t rem = len % static_cast<int32_t>(page_size);
      tc.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(page_size) : rem;
    }
  }

  uint32_t max_head_pages = 0;
  for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
    uint32_t h_pages = 0;
    for (uint32_t b = 0; b < batch_size; ++b) {
      uint32_t r = b * kPhysicalKvHeads + h;
      h_pages += static_cast<uint32_t>(tc.kv_indptr[r + 1] - tc.kv_indptr[r]);
    }
    max_head_pages = std::max(max_head_pages, h_pages);
  }

  const uint32_t num_phys_pages = max_head_pages;
  tc.total_pages = num_phys_pages * kPhysicalKvHeads;
  tc.kv_indices.resize(static_cast<size_t>(tc.kv_indptr.back()));

  std::mt19937 rng(seed);
  std::vector<int32_t> phys_perm(num_phys_pages);
  for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
    std::iota(phys_perm.begin(), phys_perm.end(), 0);
    std::shuffle(phys_perm.begin(), phys_perm.end(), rng);
    size_t cursor = 0;
    for (uint32_t b = 0; b < batch_size; ++b) {
      uint32_t r = b * kPhysicalKvHeads + h;
      for (int32_t idx = tc.kv_indptr[r]; idx < tc.kv_indptr[r + 1]; ++idx) {
        int32_t phys_p = phys_perm[cursor++];
        tc.kv_indices[idx] =
            phys_p * static_cast<int32_t>(kPhysicalKvHeads) +
            static_cast<int32_t>(h);
      }
    }
  }
  return tc;
}

void ComputeCpuReference(const PagedTestCase& tc,
                           const std::vector<half>& q_h,
                           const std::vector<half>& k_pages_h,
                           const std::vector<half>& v_pages_h,
                           std::vector<float>& o_ref_h) {
  const uint32_t H_kv = tc.num_kv_heads;
  const uint32_t H_qo = H_kv * tc.group_size;
  const uint32_t R = tc.num_rows;
  const uint32_t Bc = tc.page_size;
  const uint32_t D = kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  o_ref_h.assign(static_cast<size_t>(R) * H_qo * D, 0.0f);

  for (uint32_t r = 0; r < R; ++r) {
    const int32_t kv_len = tc.seq_lens[r];
    const int32_t p_begin = tc.kv_indptr[r];
    std::vector<float> logits(static_cast<size_t>(kv_len));

    for (uint32_t h_qo = 0; h_qo < H_qo; ++h_qo) {
      const uint32_t h_kv = h_qo / tc.group_size;
      const half* q_ptr = q_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * D;

      float max_logit = -INFINITY;
      for (int32_t t = 0; t < kv_len; ++t) {
        const int32_t page_rel = t / static_cast<int32_t>(Bc);
        const int32_t tok_in_page = t % static_cast<int32_t>(Bc);
        const int32_t phys_page = tc.kv_indices[p_begin + page_rel];
        const size_t kv_base =
            (((static_cast<size_t>(phys_page) * H_kv + h_kv) * Bc + tok_in_page) *
             D);
        const half* k_ptr = k_pages_h.data() + kv_base;

        float dot = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
          dot += __half2float(q_ptr[d]) * __half2float(k_ptr[d]);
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

      float* out_ptr =
          o_ref_h.data() + (static_cast<size_t>(r) * H_qo + h_qo) * D;
      for (int32_t t = 0; t < kv_len; ++t) {
        const float w = logits[t] * inv_sum;
        const int32_t page_rel = t / static_cast<int32_t>(Bc);
        const int32_t tok_in_page = t % static_cast<int32_t>(Bc);
        const int32_t phys_page = tc.kv_indices[p_begin + page_rel];
        const size_t kv_base =
            (((static_cast<size_t>(phys_page) * H_kv + h_kv) * Bc + tok_in_page) *
             D);
        const half* v_ptr = v_pages_h.data() + kv_base;
        for (uint32_t d = 0; d < D; ++d) {
          out_ptr[d] += w * __half2float(v_ptr[d]);
        }
      }
    }
  }
}

float MaxAbsErr(const half* gpu_d, size_t n, const std::vector<float>& ref_h) {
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
bool VerifyCustomSchedulers(const PagedTestCase& tc, const char* label,
                            half* tmp_v_d, float* tmp_s_d,
                            kv_sched::SimtTask* tasks_d, int32_t* slot_indptr_d,
                            uint32_t* num_tasks_d, int32_t* perm_d,
                            uint32_t* slice_counter_d) {
  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;
  using Params = flashinfer::BatchDecodeParams<DTypeQ, DTypeKV, DTypeO, IdType>;
  using AttentionVariant = flashinfer::DefaultAttention<false, false, false, false>;
  constexpr flashinfer::PosEncodingMode kPosMode = flashinfer::PosEncodingMode::kNone;

  constexpr uint32_t kVecSize = 8;  // 16 / sizeof(half)
  constexpr uint32_t kBdx = kHeadDim / kVecSize;  // 16
  constexpr uint32_t kBdy = GROUP_SIZE;
  constexpr uint32_t kNumThreads = kBdx * kBdy >= 128 ? kBdx * kBdy : 128U;
  constexpr uint32_t kBdz = kNumThreads / (kBdx * kBdy);
  constexpr uint32_t kTileSizePerBdx = (GROUP_SIZE == 1) ? 4U : 1U;

  const uint32_t R = tc.num_rows;
  const uint32_t H_kv = tc.num_kv_heads;
  const uint32_t H_qo = H_kv * GROUP_SIZE;
  const uint32_t Bc = tc.page_size;
  const uint32_t D = kHeadDim;
  const uint32_t ctas_per_head = (72U + H_kv - 1U) / H_kv;  // >= 2 waves on 36 SMs

  std::mt19937 rng(99 + R + GROUP_SIZE * 13 + Bc + H_kv);
  std::normal_distribution<float> dist(0.0f, 0.5f);

  std::vector<half> q_h(static_cast<size_t>(R) * H_qo * D);
  std::vector<half> k_pages_h(static_cast<size_t>(tc.total_pages) * H_kv * Bc * D);
  std::vector<half> v_pages_h(static_cast<size_t>(tc.total_pages) * H_kv * Bc * D);
  for (auto& x : q_h) x = __float2half(dist(rng));
  for (auto& x : k_pages_h) x = __float2half(dist(rng));
  for (auto& x : v_pages_h) x = __float2half(dist(rng));

  std::vector<float> o_ref_h;
  ComputeCpuReference(tc, q_h, k_pages_h, v_pages_h, o_ref_h);

  half *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *o_d = nullptr;
  IdType *indices_d = nullptr, *indptr_d = nullptr, *last_len_d = nullptr;
  CUDA_CHECK(cudaMalloc(&q_d, q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&k_d, k_pages_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&v_d, v_pages_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&o_d, q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&indices_d, tc.kv_indices.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&indptr_d, tc.kv_indptr.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&last_len_d, tc.kv_last_page_len.size() * sizeof(IdType)));

  CUDA_CHECK(cudaMemcpy(q_d, q_h.data(), q_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(k_d, k_pages_h.data(), k_pages_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v_d, v_pages_h.data(), v_pages_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indices_d, tc.kv_indices.data(), tc.kv_indices.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indptr_d, tc.kv_indptr.data(), tc.kv_indptr.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(last_len_d, tc.kv_last_page_len.data(), tc.kv_last_page_len.size() * sizeof(IdType), cudaMemcpyHostToDevice));

  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv(
      H_kv, Bc, D, R, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d,
      indptr_d, last_len_d);
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
  Params params(q_d, nullptr, paged_kv, o_d, nullptr, nullptr, H_qo,
                static_cast<IdType>(H_qo * D), static_cast<IdType>(D),
                -1, 0.0f, sm_scale, 1.0f, 1e4f);

  auto cc = flashinfer::GetCudaComputeCapability();
  float e_tangram = 0.f, e_host_mp = 0.f, e_dev_mp = 0.f, e_ink_mp = 0.f, e_sort = 0.f;

  DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM(cc, NUM_STAGES_SMEM, {
    constexpr uint32_t smem_bytes =
        flashinfer::ComputeSimtDecodeSmemBytes<kHeadDim, NUM_STAGES_SMEM,
                                               kTileSizePerBdx, kVecSize, kBdx,
                                               kBdy, kBdz>(sizeof(half));
    dim3 nthrs(kBdx, kBdy, kBdz);

    // 1) Tangram Static AOT Split Map (static factor = 3 splits/row)
    {
      auto task_kern = kv_sched::UnifiedSimtTaskKernel<
          GROUP_SIZE, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
          kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
      CUDA_CHECK(cudaFuncSetAttribute(task_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

      std::vector<int32_t> splits(R, 3);
      std::vector<kv_sched::SimtTask> tasks_h;
      std::vector<int32_t> slot_indptr_h;
      int32_t total_slots = 0;
      kv_sched::BuildTangramStaticPlan(tc.seq_lens, splits, Bc, tasks_h, slot_indptr_h, total_slots);

      CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * sizeof(half)));
      CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

      dim3 nblks(static_cast<uint32_t>(tasks_h.size()), H_kv);
      task_kern<<<nblks, nthrs, smem_bytes>>>(params, tasks_d, static_cast<uint32_t>(tasks_h.size()), tmp_v_d, tmp_s_d);
      if (total_slots > 0) {
        flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx>>>(tmp_v_d, tmp_s_d, slot_indptr_d, o_d, R, H_qo);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      e_tangram = MaxAbsErr(o_d, q_h.size(), o_ref_h);
    }

    // 2) Host 2D Merge-Path
    {
      auto task_kern = kv_sched::UnifiedSimtTaskKernel<
          GROUP_SIZE, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
          kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
      CUDA_CHECK(cudaFuncSetAttribute(task_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

      std::vector<kv_sched::SimtTask> tasks_h;
      std::vector<int32_t> slot_indptr_h;
      int32_t total_slots = 0;
      kv_sched::BuildHostMergePathPlan(tc.kv_indptr, tc.seq_lens, Bc, ctas_per_head,
                                       tasks_h, slot_indptr_h, total_slots);

      CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * sizeof(half)));
      CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

      dim3 nblks(static_cast<uint32_t>(tasks_h.size()), H_kv);
      task_kern<<<nblks, nthrs, smem_bytes>>>(params, tasks_d, static_cast<uint32_t>(tasks_h.size()), tmp_v_d, tmp_s_d);
      if (total_slots > 0) {
        flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
            <<<R * H_qo, kBdx>>>(tmp_v_d, tmp_s_d, slot_indptr_d, o_d, R, H_qo);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      e_host_mp = MaxAbsErr(o_d, q_h.size(), o_ref_h);
    }

    // 3) On-Device GPU Merge-Path Planner (2-kernel)
    {
      auto clamped_kern = kv_sched::UnifiedSimtTaskClampedKernel<
          GROUP_SIZE, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
          kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
      CUDA_CHECK(cudaFuncSetAttribute(clamped_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

      CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * sizeof(half)));
      kv_sched::OnDeviceMergePathPlanKernel<<<1, 512>>>(
        indptr_d, R, Bc, ctas_per_head, tasks_d, slot_indptr_d, num_tasks_d);
      const uint32_t max_tasks = R + ctas_per_head * 2U;
      dim3 nblks(max_tasks, H_kv);
      clamped_kern<<<nblks, nthrs, smem_bytes>>>(params, tasks_d, num_tasks_d, tmp_v_d, tmp_s_d);
      flashinfer::MergeSplitSlotsKernel<kVecSize, kBdx, half, half>
          <<<R * H_qo, kBdx>>>(tmp_v_d, tmp_s_d, slot_indptr_d, o_d, R, H_qo);
      CUDA_CHECK(cudaDeviceSynchronize());
      e_dev_mp = MaxAbsErr(o_d, q_h.size(), o_ref_h);
    }

    // 4) Fused In-Kernel GPU Merge-Path (static 2 boundary slots/CTA)
    {
      auto ink_kern = kv_sched::InKernelMergePathDecodeKernel<
          GROUP_SIZE, kHeadDim, kPosMode, NUM_STAGES_SMEM, kTileSizePerBdx,
          kVecSize, kBdx, kBdy, kBdz, AttentionVariant, Params>;
      CUDA_CHECK(cudaFuncSetAttribute(ink_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

      CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * sizeof(half)));
      dim3 nblks(ctas_per_head, H_kv);
      ink_kern<<<nblks, nthrs, smem_bytes>>>(params, tmp_v_d, tmp_s_d);
      flashinfer::MergePathBoundaryFixupKernel<kVecSize, kBdx, half, half>
          <<<R * H_qo, kBdx>>>(tmp_v_d, tmp_s_d, indptr_d, o_d, R, H_kv,
                               GROUP_SIZE, ctas_per_head);
      CUDA_CHECK(cudaDeviceSynchronize());
      e_ink_mp = MaxAbsErr(o_d, q_h.size(), o_ref_h);
    }

    // 5) Sort + LPT (SELL-C-sigma -> Decode, C=4 warps/CTA, global 1D atomicAdd LPT)
    {
      std::vector<int32_t> perm_h;
      kv_sched::BuildSortLptPermutation(tc.seq_lens, /*sigma=*/4096U, perm_h);
      CUDA_CHECK(cudaMemcpy(perm_d, perm_h.data(), perm_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(slice_counter_d, 0, sizeof(uint32_t)));
      CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * sizeof(half)));

      const uint32_t num_slices = (R + 3U) / 4U;
      const uint32_t total_work = num_slices * H_kv;
      const uint32_t persistent_ctas = std::min(total_work, 72U);
      if (persistent_ctas > 0) {
        dim3 nblks(persistent_ctas);
        dim3 lpt_thrs(32, 4);
        kv_sched::SortLptWarpDecodeKernel<GROUP_SIZE, kHeadDim>
            <<<nblks, lpt_thrs>>>(params, perm_d, num_slices, slice_counter_d);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      e_sort = MaxAbsErr(o_d, q_h.size(), o_ref_h);
    }
  });

  const float tol = 3e-3f;
  const bool ok = (e_tangram < tol) && (e_host_mp < tol) && (e_dev_mp < tol) &&
                  (e_ink_mp < tol) && (e_sort < tol) &&
                  !std::isnan(e_tangram) && !std::isnan(e_host_mp) &&
                  !std::isnan(e_dev_mp) && !std::isnan(e_ink_mp) &&
                  !std::isnan(e_sort);

  std::printf(
      "%-12s g=%u Bc=%2u R=%2u Hkv=%u | Tangram=%.5f HostMP=%.5f DevMP=%.5f InKernMP=%.5f SortLPT=%.5f [%s]\n",
      label, GROUP_SIZE, Bc, R, H_kv, e_tangram, e_host_mp, e_dev_mp, e_ink_mp,
      e_sort, ok ? "PASS" : "FAIL");

  CUDA_CHECK(cudaFree(q_d));
  CUDA_CHECK(cudaFree(k_d));
  CUDA_CHECK(cudaFree(v_d));
  CUDA_CHECK(cudaFree(o_d));
  CUDA_CHECK(cudaFree(indices_d));
  CUDA_CHECK(cudaFree(indptr_d));
  CUDA_CHECK(cudaFree(last_len_d));
  return ok;
}

template <uint32_t GROUP_SIZE>
bool RunSuite(half* tmp_v_d, float* tmp_s_d, kv_sched::SimtTask* tasks_d,
              int32_t* slot_indptr_d, uint32_t* num_tasks_d, int32_t* perm_d,
              uint32_t* slice_counter_d) {
  bool ok = true;
  const uint32_t page_sizes[] = {1, 4, 16, 32, 64};

  for (uint32_t Bc : page_sizes) {
    std::vector<int32_t> skewed_lens = {
        1,
        static_cast<int32_t>(Bc),
        static_cast<int32_t>(Bc + 1),
        static_cast<int32_t>(2 * Bc > 1 ? 2 * Bc - 1 : 1),
        127,
        513,
        1024,
        2047};
    auto tc_split = MakeRandomPagedCase(8, kPhysicalKvHeads, GROUP_SIZE, Bc,
                                        skewed_lens, 100 + Bc);
    ok &= VerifyCustomSchedulers<GROUP_SIZE>(
        tc_split, "req_skew8", tmp_v_d, tmp_s_d, tasks_d, slot_indptr_d,
        num_tasks_d, perm_d, slice_counter_d);

    std::vector<int32_t> batch_lens(64);
    std::mt19937 rng(200 + Bc);
    std::uniform_int_distribution<int32_t> udist(1, 256);
    for (int32_t& l : batch_lens) l = udist(rng);
    batch_lens[0] = 1;
    batch_lens[1] = static_cast<int32_t>(Bc);
    batch_lens[2] = static_cast<int32_t>(Bc + 1);
    auto tc_b64 = MakeRandomPagedCase(64, kPhysicalKvHeads, GROUP_SIZE, Bc,
                                      batch_lens, 300 + Bc);
    ok &= VerifyCustomSchedulers<GROUP_SIZE>(
        tc_b64, "req_b64", tmp_v_d, tmp_s_d, tasks_d, slot_indptr_d,
        num_tasks_d, perm_d, slice_counter_d);

    const uint32_t gv_B = 8;
    std::vector<int32_t> per_head_lens(gv_B * kPhysicalKvHeads);
    std::mt19937 rng_gv(400 + Bc);
    std::uniform_int_distribution<int32_t> gv_dist(1, 512);
    for (int32_t& l : per_head_lens) l = gv_dist(rng_gv);
    per_head_lens[0] = 1;
    per_head_lens[1] = static_cast<int32_t>(Bc);
    per_head_lens[2] = static_cast<int32_t>(Bc + 1);
    per_head_lens[7] = 1535;
    per_head_lens[gv_B * kPhysicalKvHeads - 1] = 2047;
    auto tc_gv = MakeGroupVarlenCase(gv_B, GROUP_SIZE, Bc, per_head_lens, 500 + Bc);
    ok &= VerifyCustomSchedulers<GROUP_SIZE>(
        tc_gv, "grp_varlen8", tmp_v_d, tmp_s_d, tasks_d, slot_indptr_d,
        num_tasks_d, perm_d, slice_counter_d);
  }
  return ok;
}

}  // namespace

int main() {
  constexpr size_t kMaxSlots = 65536;
  constexpr size_t kMaxQoHeads = 64;

  half* tmp_v_d = nullptr;
  float* tmp_s_d = nullptr;
  kv_sched::SimtTask* tasks_d = nullptr;
  int32_t* slot_indptr_d = nullptr;
  uint32_t* num_tasks_d = nullptr;
  int32_t* perm_d = nullptr;
  uint32_t* slice_counter_d = nullptr;

  CUDA_CHECK(cudaMalloc(&tmp_v_d, kMaxSlots * kMaxQoHeads * kHeadDim * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&tmp_s_d, kMaxSlots * kMaxQoHeads * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&tasks_d, kMaxSlots * sizeof(kv_sched::SimtTask)));
  CUDA_CHECK(cudaMalloc(&slot_indptr_d, 4096 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&num_tasks_d, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&perm_d, 4096 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&slice_counter_d, sizeof(uint32_t)));

  bool ok = true;
  ok &= RunSuite<1>(tmp_v_d, tmp_s_d, tasks_d, slot_indptr_d, num_tasks_d, perm_d, slice_counter_d);
  ok &= RunSuite<4>(tmp_v_d, tmp_s_d, tasks_d, slot_indptr_d, num_tasks_d, perm_d, slice_counter_d);
  ok &= RunSuite<8>(tmp_v_d, tmp_s_d, tasks_d, slot_indptr_d, num_tasks_d, perm_d, slice_counter_d);

  CUDA_CHECK(cudaFree(tmp_v_d));
  CUDA_CHECK(cudaFree(tmp_s_d));
  CUDA_CHECK(cudaFree(tasks_d));
  CUDA_CHECK(cudaFree(slot_indptr_d));
  CUDA_CHECK(cudaFree(num_tasks_d));
  CUDA_CHECK(cudaFree(perm_d));
  CUDA_CHECK(cudaFree(slice_counter_d));

  std::printf("\nOverall Milestone 2.1c Custom Schedulers Verification: %s\n",
              ok ? "ALL PASSED" : "FAILED");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}