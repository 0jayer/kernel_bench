#pragma once

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include <flashinfer/attention/cascade.cuh>
#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/state.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/cp_async.cuh>
#include <flashinfer/math.cuh>
#include <flashinfer/pos_enc.cuh>
#include <flashinfer/utils.cuh>
#include <flashinfer/vec_dtypes.cuh>

namespace flashinfer {

template <PosEncodingMode POS_ENCODING_MODE, uint32_t num_stages_smem,
          uint32_t tile_size_per_bdx, uint32_t vec_size, uint32_t bdx,
          uint32_t bdy, uint32_t bdz, typename AttentionVariant,
          typename Params>
__device__ __forceinline__ void UnifiedSimtSliceDevice(
    const Params& params, uint8_t smem[], const uint32_t batch_idx,
    const uint32_t kv_head_idx, const uint32_t chunk_start,
    const uint32_t chunk_end, typename Params::DTypeO* dst_o, float* dst_lse,
    const uint32_t dst_slot_idx, const uint32_t tx, const uint32_t ty,
    const uint32_t tz) {
  if (chunk_end <= chunk_start) return;
  auto block = cg::this_thread_block();
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;

  const DTypeQ* q = params.q;
  const auto paged_kv = params.paged_kv;
  const uint32_t num_qo_heads = params.num_qo_heads;
  constexpr uint32_t head_dim = bdx * vec_size;
  const uint32_t qo_head_idx = kv_head_idx * bdy + ty;
  const uint32_t chunk_size = chunk_end - chunk_start;

  AttentionVariant variant(params, batch_idx, smem);
  DTypeKV* k_smem = reinterpret_cast<DTypeKV*>(smem);
  DTypeKV* v_smem = reinterpret_cast<DTypeKV*>(
      smem + num_stages_smem * tile_size_per_bdx * bdy * bdz * head_dim *
                 sizeof(DTypeKV));
  constexpr uint32_t smem_kv_region =
      std::max(2 * num_stages_smem * tile_size_per_bdx * bdy * bdz * head_dim *
                   sizeof(DTypeKV),
               bdz * bdy * head_dim * sizeof(float));
  size_t* kv_offset_smem = reinterpret_cast<size_t*>(smem + smem_kv_region);
  float* smem_md = reinterpret_cast<float*>(smem + smem_kv_region);

  vec_t<float, vec_size> q_vec;
  vec_t<float, vec_size> freq;
  const uint32_t q_stride_n = params.q_stride_n;
  const uint32_t q_stride_h = params.q_stride_h;
  if constexpr (POS_ENCODING_MODE == PosEncodingMode::kRoPELlama) {
    const float rope_rcp_scale = params.rope_rcp_scale;
    const float rope_rcp_theta = params.rope_rcp_theta;
    const uint32_t kv_len = paged_kv.get_length(batch_idx);
    int32_t q_rope_offset_val = static_cast<int32_t>(kv_len) - 1;
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      freq[i] = rope_rcp_scale *
                __powf(rope_rcp_theta,
                       float(2 * ((tx * vec_size + i) % (head_dim / 2))) /
                           float(head_dim));
    }
    q_vec = vec_apply_llama_rope<vec_size, bdx>(
        q + batch_idx * q_stride_n + qo_head_idx * q_stride_h, freq,
        q_rope_offset_val);
  } else {
    q_vec.cast_load(q + batch_idx * q_stride_n + qo_head_idx * q_stride_h +
                    tx * vec_size);
  }

  uint32_t stage_idx = 0;
  constexpr uint32_t vec_bits = sizeof(DTypeKV) * vec_size * 8;
  const auto last_indptr = paged_kv.indptr[paged_kv.batch_size];

  static_assert(num_stages_smem <= bdx);
  const uint32_t packed_page_iter_base =
      paged_kv.indptr[batch_idx] * paged_kv.page_size + chunk_start;
#pragma unroll
  for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
    uint32_t q_page, r_off;
    paged_kv.page_size.divmod(
        packed_page_iter_base + ((j * bdz + tz) * bdy + ty) * bdx + tx, q_page,
        r_off);
    kv_offset_smem[((j * bdz + tz) * bdy + ty) * bdx + tx] =
        paged_kv.protective_get_kv_offset(q_page, kv_head_idx, r_off, 0,
                                          last_indptr);
  }
  block.sync();

  size_t kv_offset[tile_size_per_bdx];
#pragma unroll
  for (uint32_t iter = 0; iter < num_stages_smem; ++iter) {
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      kv_offset[j] =
          kv_offset_smem[((iter * bdz + tz) * bdy + ty) * tile_size_per_bdx +
                         j] +
          tx * vec_size;
    }
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch,
                          SharedMemFillMode::kNoFill>(
          k_smem + (((stage_idx * bdz + tz) * bdy + ty) * tile_size_per_bdx +
                    j) *
                       head_dim +
              tx * vec_size,
          paged_kv.k_data + kv_offset[j],
          ((iter * bdz + tz) * bdy + ty) * tile_size_per_bdx + j < chunk_size);
    }
    cp_async::commit_group();
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch,
                          SharedMemFillMode::kFillZero>(
          v_smem + (((stage_idx * bdz + tz) * bdy + ty) * tile_size_per_bdx +
                    j) *
                       head_dim +
              tx * vec_size,
          paged_kv.v_data + kv_offset[j],
          ((iter * bdz + tz) * bdy + ty) * tile_size_per_bdx + j < chunk_size);
    }
    cp_async::commit_group();
    stage_idx = (stage_idx + 1) % num_stages_smem;
  }

  state_t<vec_size> st;
  float s[bdy * tile_size_per_bdx];

#pragma unroll 2
  for (uint32_t iter = 0;
       iter < ceil_div(chunk_size, tile_size_per_bdx * bdy * bdz); ++iter) {
    if ((iter + num_stages_smem) % bdx == 0) {
#pragma unroll
      for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
        uint32_t q_page, r_off;
        paged_kv.page_size.divmod(
            packed_page_iter_base +
                ((iter + num_stages_smem) * tile_size_per_bdx * bdy * bdz +
                 ((j * bdz + tz) * bdy + ty) * bdx + tx),
            q_page, r_off);
        kv_offset_smem[((j * bdz + tz) * bdy + ty) * bdx + tx] =
            paged_kv.protective_get_kv_offset(q_page, kv_head_idx, r_off, 0,
                                              last_indptr);
      }
    }
    cp_async::wait_group<2 * num_stages_smem - 1>();
    block.sync();
    compute_qk<POS_ENCODING_MODE, vec_size, bdx, bdy * tile_size_per_bdx>(
        params, variant, batch_idx,
        k_smem + (stage_idx * bdz + tz) * bdy * tile_size_per_bdx * head_dim,
        q_vec, freq, chunk_start + iter * tile_size_per_bdx * bdy * bdz,
        iter * tile_size_per_bdx * bdy * bdz, chunk_size, qo_head_idx,
        kv_head_idx, s, st, tx, ty, tz);
    block.sync();

#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      kv_offset[j] =
          kv_offset_smem[((((iter + num_stages_smem) % bdx) * bdz + tz) * bdy +
                          ty) *
                             tile_size_per_bdx +
                         j] +
          tx * vec_size;
    }

#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch,
                          SharedMemFillMode::kNoFill>(
          k_smem + (((stage_idx * bdz + tz) * bdy + ty) * tile_size_per_bdx +
                    j) *
                       head_dim +
              tx * vec_size,
          paged_kv.k_data + kv_offset[j],
          (((iter + num_stages_smem) * bdz + tz) * bdy + ty) *
                  tile_size_per_bdx +
              j < chunk_size);
    }
    cp_async::commit_group();

    cp_async::wait_group<2 * num_stages_smem - 1>();
    block.sync();
    update_local_state<vec_size, bdx, bdy * tile_size_per_bdx>(
        v_smem + (stage_idx * bdz + tz) * bdy * tile_size_per_bdx * head_dim, s,
        stage_idx, st, tx);
    block.sync();

#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch,
                          SharedMemFillMode::kFillZero>(
          v_smem + (((stage_idx * bdz + tz) * bdy + ty) * tile_size_per_bdx +
                    j) *
                       head_dim +
              tx * vec_size,
          paged_kv.v_data + kv_offset[j],
          (((iter + num_stages_smem) * bdz + tz) * bdy + ty) *
                  tile_size_per_bdx +
              j < chunk_size);
    }
    cp_async::commit_group();
    stage_idx = (stage_idx + 1) % num_stages_smem;
  }
  cp_async::wait_group<0>();
  block.sync();

  sync_state<vec_size, bdx, bdy, bdz>(
      variant, st, reinterpret_cast<float*>(smem), smem_md, tx, ty, tz);
#pragma unroll
  for (size_t i = 0; i < vec_size; ++i) {
    st.o[i] = variant.OutputTransform(params, st.o[i], batch_idx, /*qo_idx=*/0,
                                      qo_head_idx, st.m, st.d, /*scale=*/1.0f);
  }

  if (tz == 0) {
    st.o.cast_store(
        dst_o +
        (static_cast<size_t>(dst_slot_idx) * num_qo_heads + qo_head_idx) *
            head_dim +
        tx * vec_size);
    if (dst_lse != nullptr) {
      dst_lse[static_cast<size_t>(dst_slot_idx) * num_qo_heads + qo_head_idx] =
          st.get_lse();
    }
  }
}

template <uint32_t HEAD_DIM, uint32_t NUM_STAGES_SMEM, uint32_t TILE_SIZE_PER_BDX,
          uint32_t VEC_SIZE, uint32_t BDX, uint32_t BDY, uint32_t BDZ>
constexpr uint32_t ComputeSimtDecodeSmemBytes(size_t kv_dtype_bytes) {
  return std::max(2U * NUM_STAGES_SMEM * TILE_SIZE_PER_BDX * BDY * BDZ *
                      HEAD_DIM * static_cast<uint32_t>(kv_dtype_bytes),
                  BDZ * BDY * HEAD_DIM * static_cast<uint32_t>(sizeof(float))) +
         std::max(TILE_SIZE_PER_BDX * (BDX * BDY * BDZ) *
                      static_cast<uint32_t>(sizeof(void*)),
                  2U * BDY * BDZ * static_cast<uint32_t>(sizeof(float)));
}

// Writethrough-safe MergeSplitSlotsKernel:
// Unsplit rows have slot_indptr[r+1] - slot_indptr[r] == 0 (already written
// directly to final O), so this kernel skips them cleanly.
template <uint32_t VEC_SIZE, uint32_t BDX, typename DTypeIn, typename DTypeO>
__global__ void MergeSplitSlotsKernel(
    const DTypeIn* __restrict__ tmp_v, const float* __restrict__ tmp_s,
    const int32_t* __restrict__ slot_indptr, DTypeO* __restrict__ out_o,
    uint32_t num_rows, uint32_t num_qo_heads) {
  const uint32_t head_dim = BDX * VEC_SIZE;
  const uint32_t tx = threadIdx.x;
  const uint32_t idx = blockIdx.x;
  if (idx >= num_rows * num_qo_heads) return;

  const uint32_t r = idx / num_qo_heads;
  const uint32_t h = idx % num_qo_heads;
  const int32_t beg = slot_indptr[r];
  const int32_t end = slot_indptr[r + 1];
  if (end - beg <= 1) return;

  state_t<VEC_SIZE> st;
  for (int32_t s_idx = beg; s_idx < end; ++s_idx) {
    vec_t<float, VEC_SIZE> v;
    v.cast_load(tmp_v +
                (static_cast<size_t>(s_idx) * num_qo_heads + h) * head_dim +
                tx * VEC_SIZE);
    const float lse = tmp_s[static_cast<size_t>(s_idx) * num_qo_heads + h];
    st.merge(v, lse, 1.0f);
  }
  st.normalize();
  st.o.cast_store(out_o +
                  (static_cast<size_t>(r) * num_qo_heads + h) * head_dim +
                  tx * VEC_SIZE);
}

__device__ __forceinline__ uint32_t MergePathDiagCta(uint64_t w,
                                                     uint64_t total_work,
                                                     uint32_t num_ctas) {
  uint32_t c = static_cast<uint32_t>((w * num_ctas) / total_work);
  if (c >= num_ctas) c = num_ctas - 1;
  while (c + 1 < num_ctas &&
         ((static_cast<uint64_t>(c + 1) * total_work) / num_ctas) <= w) {
    ++c;
  }
  while (c > 0 && ((static_cast<uint64_t>(c) * total_work) / num_ctas) > w) {
    --c;
  }
  return c;
}

// Zero-o_indptr O(1) MergeStates kernel for Fused In-Kernel Merge-Path:
// boundary_v shape: [2 * num_kv_heads * ctas_per_head, num_qo_heads, head_dim]
template <uint32_t VEC_SIZE, uint32_t BDX, typename DTypeIn, typename DTypeO>
__global__ void MergePathBoundaryFixupKernel(
    const DTypeIn* __restrict__ boundary_v, const float* __restrict__ boundary_s,
    const int32_t* __restrict__ kv_indptr, DTypeO* __restrict__ out_o,
    uint32_t num_rows, uint32_t num_kv_heads, uint32_t group_size,
    uint32_t ctas_per_head) {
  const uint32_t head_dim = BDX * VEC_SIZE;
  const uint32_t num_qo_heads = num_kv_heads * group_size;
  const uint32_t tx = threadIdx.x;
  const uint32_t idx = blockIdx.x;
  if (idx >= num_rows * num_qo_heads) return;

  const uint32_t r = idx / num_qo_heads;
  const uint32_t h_qo = idx % num_qo_heads;
  const uint32_t h_kv = h_qo / group_size;

  const int32_t p_start = kv_indptr[r];
  const int32_t p_end = kv_indptr[r + 1];
  const int32_t pages_r = p_end - p_start;
  if (pages_r <= 0) return;

  const uint64_t total_work =
      static_cast<uint64_t>(num_rows) + static_cast<uint64_t>(kv_indptr[num_rows]);
  const uint64_t w_page_begin =
      static_cast<uint64_t>(r) + static_cast<uint64_t>(p_start);
  const uint64_t w_page_end = w_page_begin + static_cast<uint64_t>(pages_r);

  const uint32_t c_first =
      MergePathDiagCta(w_page_begin, total_work, ctas_per_head);
  const uint32_t c_last =
      MergePathDiagCta(w_page_end - 1, total_work, ctas_per_head);
  if (c_first == c_last) return;

  state_t<VEC_SIZE> st;
  {
    const uint32_t slot = 2U * (h_kv * ctas_per_head + c_first) + 1U;
    vec_t<float, VEC_SIZE> v;
    v.cast_load(boundary_v +
                (static_cast<size_t>(slot) * num_qo_heads + h_qo) * head_dim +
                tx * VEC_SIZE);
    const float lse =
        boundary_s[static_cast<size_t>(slot) * num_qo_heads + h_qo];
    st.merge(v, lse, 1.0f);
  }
  for (uint32_t c = c_first + 1; c <= c_last; ++c) {
    const uint32_t slot = 2U * (h_kv * ctas_per_head + c);
    vec_t<float, VEC_SIZE> v;
    v.cast_load(boundary_v +
                (static_cast<size_t>(slot) * num_qo_heads + h_qo) * head_dim +
                tx * VEC_SIZE);
    const float lse =
        boundary_s[static_cast<size_t>(slot) * num_qo_heads + h_qo];
    st.merge(v, lse, 1.0f);
  }
  st.normalize();
  st.o.cast_store(out_o +
                  (static_cast<size_t>(r) * num_qo_heads + h_qo) * head_dim +
                  tx * VEC_SIZE);
}

}  // namespace flashinfer