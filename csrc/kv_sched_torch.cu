#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "decode/schedulers.cuh"
#include "decode/unified_tc_inner.cuh"

namespace {

inline int GetMaxTcGridSize(int device_id) {
  int num_sms = 0;
  cudaError_t err = cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_id);
  TORCH_CHECK(err == cudaSuccess, "cudaDeviceGetAttribute failed: ", cudaGetErrorString(err));
  return std::max(1, num_sms) * 2;  // CTA_TILE_Q=16 runs 2 CTAs/SM on SM80..SM120
}

template <typename ScalarT, uint32_t HEAD_DIM>
void LaunchDevMpTcDecodeImpl(
    const torch::Tensor& q,                 // [R, H_qo, D]
    const torch::Tensor& k_cache,           // [num_pages, ...]
    const torch::Tensor& v_cache,           // [num_pages, ...]
    const torch::Tensor& kv_indptr,         // [R + 1]
    const torch::Tensor& kv_indices,        // [nnz_pages]
    const torch::Tensor& kv_last_page_len,  // [R]
    const torch::Tensor& qo_indptr,         // [R + 1] = [0, 1, ..., R]
    torch::Tensor& out,                     // [R, H_qo, D]
    torch::Tensor& tasks_buf,               // uint8 [max_tasks * sizeof(SimtTask)]
    torch::Tensor& slot_indptr_buf,         // int32 [R + 1]
    torch::Tensor& num_tasks_buf,           // int32 [1]
    torch::Tensor& tmp_v_buf,               // ScalarT [max_slots, H_qo, D]
    torch::Tensor& tmp_s_buf,               // float32 [max_slots, H_qo]
    int64_t page_size,
    bool is_nhd,
    double sm_scale) {
  using DType = ScalarT;
  using IdType = int32_t;
  using Params = flashinfer::BatchPrefillPagedParams<DType, DType, DType, IdType>;
  using Variant = flashinfer::DefaultAttention<false, false, false, false>;

  const uint32_t R = static_cast<uint32_t>(q.size(0));
  const uint32_t H_qo = static_cast<uint32_t>(q.size(1));
  const uint32_t H_kv = is_nhd ? static_cast<uint32_t>(k_cache.size(2))
                               : static_cast<uint32_t>(k_cache.size(1));
  TORCH_CHECK(H_qo % H_kv == 0, "num_qo_heads must be divisible by num_kv_heads");

  const int dev_id = q.device().index();
  const uint32_t tc_max_grid = static_cast<uint32_t>(GetMaxTcGridSize(dev_id));
  const uint32_t ctas_per_head = std::max(1U, tc_max_grid / H_kv);
  const uint32_t max_tasks = R + ctas_per_head + 16U;

  TORCH_CHECK(tasks_buf.numel() >= static_cast<int64_t>(max_tasks * sizeof(kv_sched::SimtTask)),
              "tasks_buf too small");
  TORCH_CHECK(slot_indptr_buf.numel() >= static_cast<int64_t>(R + 1U),
              "slot_indptr_buf too small");
  TORCH_CHECK(num_tasks_buf.numel() >= 1, "num_tasks_buf too small");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_id).stream();
  auto* tasks_ptr = reinterpret_cast<kv_sched::SimtTask*>(tasks_buf.data_ptr<uint8_t>());
  auto* slot_indptr_ptr = slot_indptr_buf.data_ptr<int32_t>();
  auto* num_tasks_ptr = reinterpret_cast<uint32_t*>(num_tasks_buf.data_ptr<int32_t>());

  kv_sched::OnDeviceMergePathPlanKernel<<<1, 512, 0, stream>>>(
      kv_indptr.data_ptr<int32_t>(), R, static_cast<uint32_t>(page_size),
      ctas_per_head, tasks_ptr, slot_indptr_ptr, num_tasks_ptr);

  const flashinfer::QKVLayout layout =
      is_nhd ? flashinfer::QKVLayout::kNHD : flashinfer::QKVLayout::kHND;
  flashinfer::paged_kv_t<DType, IdType> paged_kv(
      H_kv, static_cast<uint32_t>(page_size), HEAD_DIM, R, layout,
      reinterpret_cast<DType*>(k_cache.data_ptr()),
      reinterpret_cast<DType*>(v_cache.data_ptr()),
      kv_indices.data_ptr<int32_t>(),
      kv_indptr.data_ptr<int32_t>(),
      kv_last_page_len.data_ptr<int32_t>());

  Params params(
      reinterpret_cast<DType*>(q.data_ptr()),
      paged_kv,
      nullptr,
      qo_indptr.data_ptr<int32_t>(),
      nullptr,
      nullptr,
      reinterpret_cast<DType*>(out.data_ptr()),
      nullptr,
      nullptr,
      H_qo,
      static_cast<IdType>(H_qo * HEAD_DIM),
      static_cast<IdType>(HEAD_DIM),
      /*window_left=*/-1,
      /*logits_soft_cap=*/0.0f,
      static_cast<float>(sm_scale),
      /*rope_scale=*/1.0f,
      /*rope_theta=*/1e4f);

  cudaError_t err = flashinfer::UnifiedTcTaskDispatched<
      /*SAME_KV_STRIDES=*/true, /*CTA_TILE_Q=*/16, HEAD_DIM, HEAD_DIM,
      flashinfer::PosEncodingMode::kNone, /*USE_FP16_QK_REDUCTION=*/false,
      flashinfer::MaskMode::kNone, /*USE_TOKEN_HEAD_SF=*/false,
      Variant, Params>(
      params,
      tasks_ptr,
      max_tasks,
      num_tasks_ptr,
      reinterpret_cast<DType*>(tmp_v_buf.data_ptr()),
      tmp_s_buf.data_ptr<float>(),
      slot_indptr_ptr,
      /*has_splits=*/true,
      stream);
  TORCH_CHECK(err == cudaSuccess, "UnifiedTcTaskDispatched failed: ", cudaGetErrorString(err));
}

}  // namespace

void dev_mp_tc_decode_into(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    torch::Tensor kv_last_page_len,
    torch::Tensor qo_indptr,
    torch::Tensor out,
    torch::Tensor tasks_buf,
    torch::Tensor slot_indptr_buf,
    torch::Tensor num_tasks_buf,
    torch::Tensor tmp_v_buf,
    torch::Tensor tmp_s_buf,
    int64_t page_size,
    bool is_nhd,
    double sm_scale) {
  c10::cuda::CUDAGuard device_guard(q.device());
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.is_contiguous(), "q must be contiguous CUDA [R, H_qo, D]");
  TORCH_CHECK(k_cache.is_cuda() && k_cache.dim() == 4 && k_cache.is_contiguous(), "k_cache must be contiguous CUDA 4D");
  TORCH_CHECK(v_cache.is_cuda() && v_cache.dim() == 4 && v_cache.is_contiguous(), "v_cache must be contiguous CUDA 4D");
  TORCH_CHECK(out.is_cuda() && out.sizes() == q.sizes() && out.is_contiguous(), "out must match contiguous q shape");
  TORCH_CHECK(kv_indptr.dtype() == torch::kInt32 && kv_indices.dtype() == torch::kInt32 &&
                  kv_last_page_len.dtype() == torch::kInt32 && qo_indptr.dtype() == torch::kInt32,
              "metadata tensors must be int32");

  const int64_t D = q.size(2);
  TORCH_CHECK(D == 64 || D == 128, "Supported head_dim values are 64 and 128, got ", D);
  if (sm_scale <= 0.0) {
    sm_scale = 1.0 / std::sqrt(static_cast<double>(D));
  }

  if (q.scalar_type() == torch::kFloat16) {
    if (D == 128) {
      LaunchDevMpTcDecodeImpl<half, 128>(
          q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, qo_indptr,
          out, tasks_buf, slot_indptr_buf, num_tasks_buf, tmp_v_buf, tmp_s_buf,
          page_size, is_nhd, sm_scale);
    } else {
      LaunchDevMpTcDecodeImpl<half, 64>(
          q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, qo_indptr,
          out, tasks_buf, slot_indptr_buf, num_tasks_buf, tmp_v_buf, tmp_s_buf,
          page_size, is_nhd, sm_scale);
    }
  } else if (q.scalar_type() == torch::kBFloat16) {
    if (D == 128) {
      LaunchDevMpTcDecodeImpl<nv_bfloat16, 128>(
          q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, qo_indptr,
          out, tasks_buf, slot_indptr_buf, num_tasks_buf, tmp_v_buf, tmp_s_buf,
          page_size, is_nhd, sm_scale);
    } else {
      LaunchDevMpTcDecodeImpl<nv_bfloat16, 64>(
          q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, qo_indptr,
          out, tasks_buf, slot_indptr_buf, num_tasks_buf, tmp_v_buf, tmp_s_buf,
          page_size, is_nhd, sm_scale);
    }
  } else {
    TORCH_CHECK(false, "Only float16 and bfloat16 are supported");
  }
}

int64_t get_tc_max_grid(int64_t device_index) {
  return static_cast<int64_t>(GetMaxTcGridSize(static_cast<int>(device_index)));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dev_mp_tc_decode_into", &dev_mp_tc_decode_into, "2D Merge-Path Tensor-Core paged decode");
  m.def("get_tc_max_grid", &get_tc_max_grid, "Max TC16 CTA grid (2 * num_sms)");
}