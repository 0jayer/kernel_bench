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
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/pos_enc.cuh>

#define CUDA_CHECK(...)                                                     \
  do {                                                                       \
    cudaError_t err__ = (__VA_ARGS__);                                              \
    if (err__ != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(err__));                               \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

namespace {

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kNumKvHeads = 8;

struct PagedTestCase {
  uint32_t batch_size;
  uint32_t group_size;
  uint32_t page_size;
  std::vector<int32_t> seq_lens;
  std::vector<int32_t> kv_indptr;
  std::vector<int32_t> kv_indices;
  std::vector<int32_t> kv_last_page_len;
  uint32_t total_pages = 0;
};

PagedTestCase MakeRandomPagedCase(uint32_t batch_size, uint32_t group_size,
                                  uint32_t page_size,
                                  const std::vector<int32_t>& seq_lens,
                                  uint32_t seed) {
  PagedTestCase tc;
  tc.batch_size = batch_size;
  tc.group_size = group_size;
  tc.page_size = page_size;
  tc.seq_lens = seq_lens;

  tc.kv_indptr.resize(batch_size + 1, 0);
  tc.kv_last_page_len.resize(batch_size, 1);
  for (uint32_t b = 0; b < batch_size; ++b) {
    int32_t len = seq_lens[b];
    int32_t pages = (len + static_cast<int32_t>(page_size) - 1) /
                    static_cast<int32_t>(page_size);
    tc.kv_indptr[b + 1] = tc.kv_indptr[b] + pages;
    int32_t rem = len % static_cast<int32_t>(page_size);
    tc.kv_last_page_len[b] = (rem == 0) ? static_cast<int32_t>(page_size) : rem;
  }
  tc.total_pages = static_cast<uint32_t>(tc.kv_indptr.back());
  tc.kv_indices.resize(tc.total_pages);
  std::iota(tc.kv_indices.begin(), tc.kv_indices.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(tc.kv_indices.begin(), tc.kv_indices.end(), rng);
  return tc;
}

// Exact FP32 reference over HND paged KV:
// K, V shape: [total_pages, H_kv, B_c, D]
// Q shape:    [B, H_qo, D]
void ComputeCpuReference(const PagedTestCase& tc,
                           const std::vector<half>& q_h,
                           const std::vector<half>& k_pages_h,
                           const std::vector<half>& v_pages_h,
                           std::vector<float>& o_ref_h) {
  const uint32_t H_kv = kNumKvHeads;
  const uint32_t H_qo = H_kv * tc.group_size;
  const uint32_t B = tc.batch_size;
  const uint32_t Bc = tc.page_size;
  const uint32_t D = kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  o_ref_h.assign(static_cast<size_t>(B) * H_qo * D, 0.0f);

  for (uint32_t b = 0; b < B; ++b) {
    const int32_t kv_len = tc.seq_lens[b];
    const int32_t p_begin = tc.kv_indptr[b];
    std::vector<float> logits(static_cast<size_t>(kv_len));

    for (uint32_t h_qo = 0; h_qo < H_qo; ++h_qo) {
      const uint32_t h_kv = h_qo / tc.group_size;
      const half* q_ptr = q_h.data() + (static_cast<size_t>(b) * H_qo + h_qo) * D;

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
          o_ref_h.data() + (static_cast<size_t>(b) * H_qo + h_qo) * D;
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
bool VerifyCase(const PagedTestCase& tc, const char* label,
                void* float_ws_d, size_t float_ws_bytes,
                void* int_ws_d, void* int_ws_pinned_h, size_t int_ws_bytes) {
  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;
  using Params = flashinfer::BatchDecodeParams<DTypeQ, DTypeKV, DTypeO, IdType>;
  using AttentionVariant =
      flashinfer::DefaultAttention<false, false, false, false>;
  constexpr flashinfer::PosEncodingMode kPosMode =
      flashinfer::PosEncodingMode::kNone;

  const uint32_t B = tc.batch_size;
  const uint32_t H_kv = kNumKvHeads;
  const uint32_t H_qo = H_kv * GROUP_SIZE;
  const uint32_t Bc = tc.page_size;
  const uint32_t D = kHeadDim;

  // Host inputs
  std::mt19937 rng(42 + B + GROUP_SIZE * 10 + Bc);
  std::normal_distribution<float> dist(0.0f, 0.5f);

  std::vector<half> q_h(static_cast<size_t>(B) * H_qo * D);
  std::vector<half> k_pages_h(static_cast<size_t>(tc.total_pages) * H_kv * Bc * D);
  std::vector<half> v_pages_h(static_cast<size_t>(tc.total_pages) * H_kv * Bc * D);
  for (auto& x : q_h) x = __float2half(dist(rng));
  for (auto& x : k_pages_h) x = __float2half(dist(rng));
  for (auto& x : v_pages_h) x = __float2half(dist(rng));

  // CPU Reference
  std::vector<float> o_ref_h;
  ComputeCpuReference(tc, q_h, k_pages_h, v_pages_h, o_ref_h);

  // Device allocations
  DTypeQ *q_d = nullptr;
  DTypeKV *k_d = nullptr, *v_d = nullptr;
  DTypeO *o_d = nullptr;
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
  CUDA_CHECK(cudaMemset(o_d, 0, q_h.size() * sizeof(half)));

  // FlashInfer DecodePlan
  flashinfer::DecodePlanInfo plan_info;
  auto work_est =
      flashinfer::BatchDecodeWithPagedKVCacheWorkEstimationDispatched<
          GROUP_SIZE, kHeadDim, kPosMode, AttentionVariant, Params>;

  CUDA_CHECK(flashinfer::DecodePlan<kHeadDim, kPosMode, AttentionVariant, Params>(
      float_ws_d, float_ws_bytes, int_ws_d, int_ws_pinned_h, int_ws_bytes,
      plan_info, const_cast<IdType*>(tc.kv_indptr.data()), B, H_qo, Bc,
      /*enable_cuda_graph=*/false, /*stream=*/0, work_est));

  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv(
      H_kv, Bc, D, B, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d,
      indptr_d, last_len_d);

  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(D));
  Params params(q_d, nullptr, paged_kv, o_d, /*lse=*/nullptr,
                /*maybe_alibi_slopes=*/nullptr, H_qo,
                /*q_stride_n=*/static_cast<IdType>(H_qo * D),
                /*q_stride_h=*/static_cast<IdType>(D),
                /*window_left=*/-1, /*logits_soft_cap=*/0.0f, sm_scale,
                /*rope_scale=*/1.0f, /*rope_theta=*/1e4f);

  params.padded_batch_size = static_cast<uint32_t>(plan_info.padded_batch_size);
  params.request_indices = flashinfer::GetPtrFromBaseOffset<IdType>(
      int_ws_d, plan_info.request_indices_offset);
  params.kv_tile_indices = flashinfer::GetPtrFromBaseOffset<IdType>(
      int_ws_d, plan_info.kv_tile_indices_offset);
  params.o_indptr = flashinfer::GetPtrFromBaseOffset<IdType>(
      int_ws_d, plan_info.o_indptr_offset);
  params.kv_chunk_size_ptr = flashinfer::GetPtrFromBaseOffset<IdType>(
      int_ws_d, plan_info.kv_chunk_size_ptr_offset);

  DTypeO* tmp_v = nullptr;
  float* tmp_s = nullptr;
  if (plan_info.split_kv) {
    params.block_valid_mask = flashinfer::GetPtrFromBaseOffset<bool>(
        int_ws_d, plan_info.block_valid_mask_offset);
    tmp_v = flashinfer::GetPtrFromBaseOffset<DTypeO>(float_ws_d, plan_info.v_offset);
    tmp_s = flashinfer::GetPtrFromBaseOffset<float>(float_ws_d, plan_info.s_offset);
  }

  CUDA_CHECK(flashinfer::BatchDecodeWithPagedKVCacheDispatched<
             kHeadDim, kPosMode, AttentionVariant, Params>(
      params, tmp_v, tmp_s, /*enable_pdl=*/false, /*stream=*/0));
  CUDA_CHECK(cudaDeviceSynchronize());

  // Copy back and verify
  std::vector<half> o_gpu_h(q_h.size());
  CUDA_CHECK(cudaMemcpy(o_gpu_h.data(), o_d, o_gpu_h.size() * sizeof(half),
                        cudaMemcpyDeviceToHost));

  IdType kv_chunk_size_val = 0;
  CUDA_CHECK(cudaMemcpy(&kv_chunk_size_val, params.kv_chunk_size_ptr,
                        sizeof(IdType), cudaMemcpyDeviceToHost));

  float max_err = 0.0f;
  for (size_t i = 0; i < o_gpu_h.size(); ++i) {
    float err = std::fabs(__half2float(o_gpu_h[i]) - o_ref_h[i]);
    if (err > max_err) max_err = err;
  }

  const bool ok = (max_err < 3e-3f) && !std::isnan(max_err);
  std::printf("%-14s g=%u Bc=%2u B=%2u split_kv=%d padded_B=%3ld chunk=%4d max_err=%.6f [%s]\n",
              label, GROUP_SIZE, Bc, B, plan_info.split_kv ? 1 : 0,
              plan_info.padded_batch_size, kv_chunk_size_val, max_err,
              ok ? "PASS" : "FAIL");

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
bool RunSuiteForGroup(void* float_ws_d, size_t float_ws_bytes,
                      void* int_ws_d, void* int_ws_pinned_h, size_t int_ws_bytes) {
  bool all_ok = true;
  const uint32_t page_sizes[] = {1, 4, 16, 32, 64};

  for (uint32_t Bc : page_sizes) {
    // 1) Small batch + skewed/long lengths -> forces split_kv=true (MergeStates)
    //    Includes tail-page edge cases: 1, Bc, Bc+1, 2*Bc-1, and longer sequences.
    std::vector<int32_t> skewed_lens = {
        1,
        static_cast<int32_t>(Bc),
        static_cast<int32_t>(Bc + 1),
        static_cast<int32_t>(2 * Bc > 1 ? 2 * Bc - 1 : 1),
        127,
        513,
        1024,
        2047};
    auto tc_split = MakeRandomPagedCase(/*B=*/8, GROUP_SIZE, Bc, skewed_lens, 100 + Bc);
    all_ok &= VerifyCase<GROUP_SIZE>(tc_split, "skew_split", float_ws_d,
                                     float_ws_bytes, int_ws_d, int_ws_pinned_h,
                                     int_ws_bytes);

    // 2) Larger batch (B=64 -> B*H_kv = 512) -> exercises split_kv=false writethrough
    std::vector<int32_t> batch_lens(64);
    std::mt19937 rng(200 + Bc);
    std::uniform_int_distribution<int32_t> udist(1, 256);
    for (int32_t& l : batch_lens) l = udist(rng);
    batch_lens[0] = 1;
    batch_lens[1] = static_cast<int32_t>(Bc);
    batch_lens[2] = static_cast<int32_t>(Bc + 1);
    auto tc_nosplit = MakeRandomPagedCase(/*B=*/64, GROUP_SIZE, Bc, batch_lens, 300 + Bc);
    all_ok &= VerifyCase<GROUP_SIZE>(tc_nosplit, "batch64", float_ws_d,
                                     float_ws_bytes, int_ws_d, int_ws_pinned_h,
                                     int_ws_bytes);
  }
  return all_ok;
}

}  // namespace

int main() {
  constexpr size_t kFloatWsBytes = 64ULL * 1024 * 1024;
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

  std::printf("\nOverall C++ FlashInfer Decode Verification: %s\n",
              ok ? "ALL PASSED" : "FAILED");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}