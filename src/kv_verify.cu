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

#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/pos_enc.cuh>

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

// Supports both request-level (num_kv_heads = 8, num_rows = B) and
// Group-Varlen flattened (num_kv_heads = 1, num_rows = B * 8) cases.
struct PagedTestCase {
  uint32_t num_rows;      // batch_size passed to paged_kv / planners
  uint32_t num_kv_heads;  // 8 for request-level, 1 for Group Varlen
  uint32_t group_size;    // QO heads per KV head: g in {1, 4, 8}
  uint32_t page_size;     // Bc in {1, 4, 16, 32, 64}
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
  uint32_t total_pages = 0;  // physical [total_pages, num_kv_heads, Bc, D]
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

// Builds a zero-copy Group Varlen case over a physical HND pool:
// Physical pool [num_phys_pages, 8, Bc, D] has identical memory strides to
// [num_phys_pages * 8, 1, Bc, D] with virtual page = phys_page * 8 + h_kv.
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

  uint32_t max_pages_for_any_head = 0;
  for (uint32_t b = 0; b < batch_size; ++b) {
    uint32_t req_max_p = 0;
    for (uint32_t h = 0; h < kPhysicalKvHeads; ++h) {
      uint32_t r = b * kPhysicalKvHeads + h;
      int32_t len = per_row_lens[r];
      int32_t pages = (len + static_cast<int32_t>(page_size) - 1) /
                      static_cast<int32_t>(page_size);
      tc.kv_indptr[r + 1] = tc.kv_indptr[r] + pages;
      int32_t rem = len % static_cast<int32_t>(page_size);
      tc.kv_last_page_len[r] = (rem == 0) ? static_cast<int32_t>(page_size) : rem;
      req_max_p += static_cast<uint32_t>(pages);
    }
    max_pages_for_any_head = std::max(max_pages_for_any_head, req_max_p);
  }

  // Allocate physical pages in [num_phys_pages, 8, Bc, D] and assign each
  // head's logical pages to shuffled physical slots (phys_page * 8 + h).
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

// Exact FP32 reference over HND paged KV:
// K, V shape: [total_pages, num_kv_heads, B_c, D]
// Q shape:    [num_rows, num_kv_heads * group_size, D]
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

template <uint32_t GROUP_SIZE>
bool VerifyBothBackends(const PagedTestCase& tc, const char* label,
                        void* float_ws_d, size_t float_ws_bytes,
                        void* int_ws_d, void* int_ws_pinned_h,
                        size_t int_ws_bytes) {
  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;
  using DecodeParams = flashinfer::BatchDecodeParams<DTypeQ, DTypeKV, DTypeO, IdType>;
  using PrefillParams = flashinfer::BatchPrefillPagedParams<DTypeQ, DTypeKV, DTypeO, IdType>;
  using AttentionVariant =
      flashinfer::DefaultAttention<false, false, false, false>;
  constexpr flashinfer::PosEncodingMode kPosMode =
      flashinfer::PosEncodingMode::kNone;

  const uint32_t R = tc.num_rows;
  const uint32_t H_kv = tc.num_kv_heads;
  const uint32_t H_qo = H_kv * GROUP_SIZE;
  const uint32_t Bc = tc.page_size;
  const uint32_t D = kHeadDim;

  std::mt19937 rng(42 + R + GROUP_SIZE * 10 + Bc + H_kv);
  std::normal_distribution<float> dist(0.0f, 0.5f);

  std::vector<half> q_h(static_cast<size_t>(R) * H_qo * D);
  std::vector<half> k_pages_h(static_cast<size_t>(tc.total_pages) * H_kv * Bc * D);
  std::vector<half> v_pages_h(static_cast<size_t>(tc.total_pages) * H_kv * Bc * D);
  for (auto& x : q_h) x = __float2half(dist(rng));
  for (auto& x : k_pages_h) x = __float2half(dist(rng));
  for (auto& x : v_pages_h) x = __float2half(dist(rng));

  std::vector<float> o_ref_h;
  ComputeCpuReference(tc, q_h, k_pages_h, v_pages_h, o_ref_h);

  // qo_indptr for decode (l_qo = 1): [0, 1, 2, ..., R]
  std::vector<IdType> qo_indptr_h(R + 1);
  std::iota(qo_indptr_h.begin(), qo_indptr_h.end(), 0);

  DTypeQ* q_d = nullptr;
  DTypeKV *k_d = nullptr, *v_d = nullptr;
  DTypeO *o_simt_d = nullptr, *o_tc_d = nullptr;
  IdType *indices_d = nullptr, *indptr_d = nullptr, *last_len_d = nullptr;
  IdType* qo_indptr_d = nullptr;

  CUDA_CHECK(cudaMalloc(&q_d, q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&k_d, k_pages_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&v_d, v_pages_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&o_simt_d, q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&o_tc_d, q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&indices_d, tc.kv_indices.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&indptr_d, tc.kv_indptr.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&last_len_d, tc.kv_last_page_len.size() * sizeof(IdType)));
  CUDA_CHECK(cudaMalloc(&qo_indptr_d, qo_indptr_h.size() * sizeof(IdType)));

  CUDA_CHECK(cudaMemcpy(q_d, q_h.data(), q_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(k_d, k_pages_h.data(), k_pages_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v_d, v_pages_h.data(), v_pages_h.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indices_d, tc.kv_indices.data(), tc.kv_indices.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indptr_d, tc.kv_indptr.data(), tc.kv_indptr.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(last_len_d, tc.kv_last_page_len.data(), tc.kv_last_page_len.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(qo_indptr_d, qo_indptr_h.data(), qo_indptr_h.size() * sizeof(IdType), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(o_simt_d, 0, q_h.size() * sizeof(half)));
  CUDA_CHECK(cudaMemset(o_tc_d, 0, q_h.size() * sizeof(half)));

  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv(
      H_kv, Bc, D, R, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d,
      indptr_d, last_len_d);
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));

  // ---------------- 1) SIMT decode.cuh ----------------
  flashinfer::DecodePlanInfo d_plan;
  auto work_est =
      flashinfer::BatchDecodeWithPagedKVCacheWorkEstimationDispatched<
          GROUP_SIZE, kHeadDim, kPosMode, AttentionVariant, DecodeParams>;
  CUDA_CHECK(flashinfer::DecodePlan<kHeadDim, kPosMode, AttentionVariant, DecodeParams>(
      float_ws_d, float_ws_bytes, int_ws_d, int_ws_pinned_h, int_ws_bytes,
      d_plan, const_cast<IdType*>(tc.kv_indptr.data()), R, H_qo, Bc,
      /*enable_cuda_graph=*/false, /*stream=*/0, work_est));

  DecodeParams d_params(q_d, nullptr, paged_kv, o_simt_d, nullptr, nullptr, H_qo,
                        static_cast<IdType>(H_qo * D), static_cast<IdType>(D),
                        -1, 0.0f, sm_scale, 1.0f, 1e4f);
  d_params.padded_batch_size = static_cast<uint32_t>(d_plan.padded_batch_size);
  d_params.request_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, d_plan.request_indices_offset);
  d_params.kv_tile_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, d_plan.kv_tile_indices_offset);
  d_params.o_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, d_plan.o_indptr_offset);
  d_params.kv_chunk_size_ptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, d_plan.kv_chunk_size_ptr_offset);
  DTypeO* d_tmp_v = nullptr;
  float* d_tmp_s = nullptr;
  if (d_plan.split_kv) {
    d_params.block_valid_mask = flashinfer::GetPtrFromBaseOffset<bool>(int_ws_d, d_plan.block_valid_mask_offset);
    d_tmp_v = flashinfer::GetPtrFromBaseOffset<DTypeO>(float_ws_d, d_plan.v_offset);
    d_tmp_s = flashinfer::GetPtrFromBaseOffset<float>(float_ws_d, d_plan.s_offset);
  }
  CUDA_CHECK(flashinfer::BatchDecodeWithPagedKVCacheDispatched<
             kHeadDim, kPosMode, AttentionVariant, DecodeParams>(
      d_params, d_tmp_v, d_tmp_s, /*enable_pdl=*/false, /*stream=*/0));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<half> o_simt_h(q_h.size());
  CUDA_CHECK(cudaMemcpy(o_simt_h.data(), o_simt_d, o_simt_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
  float simt_err = 0.0f;
  for (size_t i = 0; i < o_simt_h.size(); ++i) {
    simt_err = std::max(simt_err, std::fabs(__half2float(o_simt_h[i]) - o_ref_h[i]));
  }

  // ---------------- 2) Tensor-Core prefill.cuh (CTA_TILE_Q = 16) ----------------
  flashinfer::PrefillPlanInfo p_plan;
  CUDA_CHECK(flashinfer::PrefillPlan<IdType>(
      float_ws_d, float_ws_bytes, int_ws_d, int_ws_pinned_h, int_ws_bytes,
      p_plan, qo_indptr_h.data(), const_cast<IdType*>(tc.kv_indptr.data()),
      /*total_num_rows=*/R, /*batch_size=*/R, H_qo, H_kv, D, D, Bc,
      /*enable_cuda_graph=*/false, /*sizeof_dtype_o=*/2, /*window_left=*/-1,
      /*fixed_split_size=*/-1, /*disable_split_kv=*/false,
      /*num_colocated_ctas=*/0, /*uniform_q_len=*/1,
      /*fixed_uniform_q_len=*/false, /*stream=*/0, /*kv_dtype_bytes=*/2));

  if (p_plan.cta_tile_q != 16) {
    std::fprintf(stderr, "Expected cta_tile_q=16 for decode, got %ld\n",
                 p_plan.cta_tile_q);
    std::exit(EXIT_FAILURE);
  }

  PrefillParams p_params(q_d, paged_kv, nullptr, qo_indptr_d, nullptr, nullptr,
                         o_tc_d, nullptr, nullptr, H_qo,
                         static_cast<IdType>(H_qo * D), static_cast<IdType>(D),
                         -1, 0.0f, sm_scale, 1.0f, 1e4f);
  p_params.padded_batch_size = static_cast<uint32_t>(p_plan.padded_batch_size);
  p_params.max_total_num_rows = static_cast<uint32_t>(p_plan.total_num_rows);
  p_params.request_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.request_indices_offset);
  p_params.qo_tile_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.qo_tile_indices_offset);
  p_params.kv_tile_indices = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.kv_tile_indices_offset);
  p_params.o_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.o_indptr_offset);
  p_params.kv_chunk_size_ptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.kv_chunk_size_ptr_offset);
  DTypeO* p_tmp_v = nullptr;
  float* p_tmp_s = nullptr;
  if (p_plan.split_kv) {
    p_params.merge_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(int_ws_d, p_plan.merge_indptr_offset);
    p_tmp_v = flashinfer::GetPtrFromBaseOffset<DTypeO>(float_ws_d, p_plan.v_offset);
    p_tmp_s = flashinfer::GetPtrFromBaseOffset<float>(float_ws_d, p_plan.s_offset);
  }

  CUDA_CHECK(flashinfer::BatchPrefillWithPagedKVCacheDispatched<
             /*SAME_KV_STRIDES=*/true, /*CTA_TILE_Q=*/16, kHeadDim, kHeadDim,
             kPosMode, /*USE_FP16_QK_REDUCTION=*/false,
             flashinfer::MaskMode::kNone, /*USE_TOKEN_HEAD_SF=*/false,
             AttentionVariant, PrefillParams>(
      p_params, p_tmp_v, p_tmp_s, /*enable_pdl=*/false, /*stream=*/0));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<half> o_tc_h(q_h.size());
  CUDA_CHECK(cudaMemcpy(o_tc_h.data(), o_tc_d, o_tc_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
  float tc_err = 0.0f;
  for (size_t i = 0; i < o_tc_h.size(); ++i) {
    tc_err = std::max(tc_err, std::fabs(__half2float(o_tc_h[i]) - o_ref_h[i]));
  }

  const bool ok = (simt_err < 3e-3f) && (tc_err < 3e-3f) &&
                  !std::isnan(simt_err) && !std::isnan(tc_err);
  std::printf("%-13s g=%u Bc=%2u R=%3u Hkv=%u | SIMT(split=%d B=%3ld err=%.5f) | TC16(split=%d B=%3ld err=%.5f) [%s]\n",
              label, GROUP_SIZE, Bc, R, H_kv,
              d_plan.split_kv ? 1 : 0, d_plan.padded_batch_size, simt_err,
              p_plan.split_kv ? 1 : 0, p_plan.padded_batch_size, tc_err,
              ok ? "PASS" : "FAIL");

  CUDA_CHECK(cudaFree(q_d));
  CUDA_CHECK(cudaFree(k_d));
  CUDA_CHECK(cudaFree(v_d));
  CUDA_CHECK(cudaFree(o_simt_d));
  CUDA_CHECK(cudaFree(o_tc_d));
  CUDA_CHECK(cudaFree(indices_d));
  CUDA_CHECK(cudaFree(indptr_d));
  CUDA_CHECK(cudaFree(last_len_d));
  CUDA_CHECK(cudaFree(qo_indptr_d));
  return ok;
}

template <uint32_t GROUP_SIZE>
bool RunSuiteForGroup(void* float_ws_d, size_t float_ws_bytes,
                      void* int_ws_d, void* int_ws_pinned_h, size_t int_ws_bytes) {
  bool all_ok = true;
  const uint32_t page_sizes[] = {1, 4, 16, 32, 64};

  for (uint32_t Bc : page_sizes) {
    // 1) Request-level skewed B=8 (forces split_kv=1)
    std::vector<int32_t> skewed_lens = {
        1,
        static_cast<int32_t>(Bc),
        static_cast<int32_t>(Bc + 1),
        static_cast<int32_t>(2 * Bc > 1 ? 2 * Bc - 1 : 1),
        127,
        513,
        1024,
        2047};
    auto tc_split = MakeRandomPagedCase(/*num_rows=*/8, kPhysicalKvHeads,
                                        GROUP_SIZE, Bc, skewed_lens, 100 + Bc);
    all_ok &= VerifyBothBackends<GROUP_SIZE>(
        tc_split, "req_skew8", float_ws_d, float_ws_bytes, int_ws_d,
        int_ws_pinned_h, int_ws_bytes);

    // 2) Request-level B=64 (exercising split_kv=0 writethrough)
    std::vector<int32_t> batch_lens(64);
    std::mt19937 rng(200 + Bc);
    std::uniform_int_distribution<int32_t> udist(1, 256);
    for (int32_t& l : batch_lens) l = udist(rng);
    batch_lens[0] = 1;
    batch_lens[1] = static_cast<int32_t>(Bc);
    batch_lens[2] = static_cast<int32_t>(Bc + 1);
    auto tc_b64 = MakeRandomPagedCase(/*num_rows=*/64, kPhysicalKvHeads,
                                      GROUP_SIZE, Bc, batch_lens, 300 + Bc);
    all_ok &= VerifyBothBackends<GROUP_SIZE>(
        tc_b64, "req_b64", float_ws_d, float_ws_bytes, int_ws_d,
        int_ws_pinned_h, int_ws_bytes);

    // 3) Group Varlen (R = B * 8 = 64 rows, H_kv_virt = 1):
    //    Every (request, kv_head) has an independent skewed length!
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
    all_ok &= VerifyBothBackends<GROUP_SIZE>(
        tc_gv, "grp_varlen8", float_ws_d, float_ws_bytes, int_ws_d,
        int_ws_pinned_h, int_ws_bytes);
  }
  return all_ok;
}

}  // namespace

int main() {
  constexpr size_t kFloatWsBytes = 128ULL * 1024 * 1024;
  constexpr size_t kIntWsBytes = 16ULL * 1024 * 1024;

  void* float_ws_d = nullptr;
  void* int_ws_d = nullptr;
  void* int_ws_pinned_h = nullptr;
  CUDA_CHECK(cudaMalloc(&float_ws_d, kFloatWsBytes));
  CUDA_CHECK(cudaMalloc(&int_ws_d, kIntWsBytes));
  CUDA_CHECK(cudaMallocHost(&int_ws_pinned_h, kIntWsBytes));

  bool ok = true;
  ok &= RunSuiteForGroup<1>(float_ws_d, kFloatWsBytes, int_ws_d, int_ws_pinned_h, kIntWsBytes);
  ok &= RunSuiteForGroup<4>(float_ws_d, kFloatWsBytes, int_ws_d, int_ws_pinned_h, kIntWsBytes);
  ok &= RunSuiteForGroup<8>(float_ws_d, kFloatWsBytes, int_ws_d, int_ws_pinned_h, kIntWsBytes);

  CUDA_CHECK(cudaFree(float_ws_d));
  CUDA_CHECK(cudaFree(int_ws_d));
  CUDA_CHECK(cudaFreeHost(int_ws_pinned_h));

  std::printf("\nOverall Milestone 2.1b Verification (SIMT + Tensor Core + Group Varlen): %s\n",
              ok ? "ALL PASSED" : "FAILED");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}