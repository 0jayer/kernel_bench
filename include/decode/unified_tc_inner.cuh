#pragma once

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <sstream>

#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/cp_async.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/math.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/pos_enc.cuh>

#include "schedulers.cuh"

namespace flashinfer {

template <typename KTraits, bool SAME_KV_STRIDES = true, typename Params, typename SmemStorage>
__device__ __forceinline__ void UnifiedTcSliceDevice(
    const Params& params, SmemStorage& smem_storage,
    const kv_sched::SimtTask* __restrict__ tasks, uint32_t num_tasks,
    const uint32_t* __restrict__ num_tasks_ptr,
    typename Params::DTypeO* __restrict__ tmp_v,
    float* __restrict__ tmp_s,
    const dim3 tid = threadIdx, const uint32_t bx = blockIdx.x,
    const uint32_t kv_head_idx = blockIdx.z, const uint32_t num_kv_heads = gridDim.z) {
  using DTypeQ = typename Params::DTypeQ;
#if (__CUDA_ARCH__ < 800)
  if constexpr (std::is_same_v<DTypeQ, nv_bfloat16>) {
    FLASHINFER_RUNTIME_ASSERT("Prefill kernels do not support bf16 on sm75.");
  } else {
#endif
    using DTypeKV = typename Params::DTypeKV;
    using DTypeO = typename Params::DTypeO;
    using IdType = typename Params::IdType;
    using DTypeQKAccum = typename KTraits::DTypeQKAccum;
    using AttentionVariant = typename KTraits::AttentionVariant;
    [[maybe_unused]] constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
    [[maybe_unused]] constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
    [[maybe_unused]] constexpr uint32_t NUM_MMA_D_QK = KTraits::NUM_MMA_D_QK;
    [[maybe_unused]] constexpr uint32_t NUM_MMA_D_VO = KTraits::NUM_MMA_D_VO;
    [[maybe_unused]] constexpr uint32_t HEAD_DIM_QK = KTraits::HEAD_DIM_QK;
    [[maybe_unused]] constexpr uint32_t HEAD_DIM_VO = KTraits::HEAD_DIM_VO;
    [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
    [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_K;
    [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_V = KTraits::UPCAST_STRIDE_V;
    [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_O = KTraits::UPCAST_STRIDE_O;
    [[maybe_unused]] constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
    [[maybe_unused]] constexpr uint32_t NUM_WARPS_KV = KTraits::NUM_WARPS_KV;
    [[maybe_unused]] constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q;
    [[maybe_unused]] constexpr SwizzleMode SWIZZLE_MODE_KV = KTraits::SWIZZLE_MODE_KV;
    [[maybe_unused]] constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
    [[maybe_unused]] constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
    [[maybe_unused]] constexpr uint32_t KV_THR_LAYOUT_ROW = KTraits::KV_THR_LAYOUT_ROW;
    [[maybe_unused]] constexpr uint32_t KV_THR_LAYOUT_COL = KTraits::KV_THR_LAYOUT_COL;
    [[maybe_unused]] constexpr MaskMode MASK_MODE = KTraits::MASK_MODE;

    const uint32_t active_tasks =
        (num_tasks_ptr != nullptr) ? *num_tasks_ptr : num_tasks;
    if (bx >= active_tasks) return;

    const kv_sched::SimtTask task = tasks[bx];
    if (task.row_idx < 0) return;

    DTypeQ* q = params.q;
    IdType* q_indptr = params.q_indptr;
    DTypeO* out_o = params.o;
    const paged_kv_t<DTypeKV, IdType>& paged_kv = params.paged_kv;
    const uint_fastdiv& group_size = params.group_size;

    uint32_t* maybe_prefix_len_ptr = nullptr;
    if constexpr (has_maybe_prefix_len_ptr_v<Params>) {
      maybe_prefix_len_ptr = params.maybe_prefix_len_ptr;
    }
    uint16_t* maybe_token_pos_in_items_ptr = nullptr;
    if constexpr (has_maybe_token_pos_in_items_ptr_v<Params>) {
      maybe_token_pos_in_items_ptr = params.maybe_token_pos_in_items_ptr;
    }
    uint32_t token_pos_in_items_len = 0;
    if constexpr (has_token_pos_in_items_len_v<Params>) {
      token_pos_in_items_len = params.token_pos_in_items_len;
    }
    uint16_t* maybe_max_item_len_ptr = nullptr;
    if constexpr (has_maybe_max_item_len_ptr_v<Params>) {
      maybe_max_item_len_ptr = params.maybe_max_item_len_ptr;
    }
    uint8_t* maybe_k_cache_sf = nullptr;
    if constexpr (has_maybe_k_cache_sf_v<Params>) {
      maybe_k_cache_sf = reinterpret_cast<uint8_t*>(params.maybe_k_cache_sf);
    }
    uint8_t* maybe_v_cache_sf = nullptr;
    if constexpr (has_maybe_v_cache_sf_v<Params>) {
      maybe_v_cache_sf = reinterpret_cast<uint8_t*>(params.maybe_v_cache_sf);
    }
    const uint32_t k_sf_stride_page = params.k_sf_stride_page;
    const uint32_t k_sf_stride_n = params.k_sf_stride_n;
    const uint32_t k_sf_stride_h = params.k_sf_stride_h;
    const uint32_t v_sf_stride_page = params.v_sf_stride_page;
    const uint32_t v_sf_stride_n = params.v_sf_stride_n;
    const uint32_t v_sf_stride_h = params.v_sf_stride_h;

    static_assert(sizeof(DTypeQ) == 2 || KTraits::USE_FP8_MMA);
    auto block = cg::this_thread_block();
    const uint32_t lane_idx = tid.x, warp_idx = get_warp_idx<KTraits>(tid.y, tid.z);
    const uint32_t num_qo_heads = num_kv_heads * group_size;

    const uint32_t request_idx = static_cast<uint32_t>(task.row_idx);
    const uint32_t qo_tile_idx = 0U;

    auto smem = reinterpret_cast<uint8_t*>(&smem_storage);
    AttentionVariant variant(params, /*batch_idx=*/request_idx, smem);
    const uint32_t qo_len = variant.qo_len, kv_len = variant.kv_len,
                   window_left = variant.window_left;
    const uint32_t qo_upper_bound =
        min(qo_len, ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size));

    const uint32_t chunk_start = task.tok_start;
    const uint32_t chunk_end = min(task.tok_end, kv_len);
    if (chunk_end <= chunk_start) return;
    const uint32_t chunk_size = chunk_end - chunk_start;

    DTypeQKAccum s_frag[NUM_MMA_Q][NUM_MMA_KV][8];
    constexpr uint32_t O_FRAG_D =
        KTraits::USE_VO_SPLIT ? KTraits::NUM_MMA_D_VO_PER_WARP : KTraits::NUM_MMA_D_VO_TILE;
    alignas(16) float o_frag[NUM_MMA_Q][O_FRAG_D][8];
    [[maybe_unused]] float o_scale[NUM_MMA_Q][2];
    DTypeQKAccum m[NUM_MMA_Q][2];
    float d[NUM_MMA_Q][2];
    constexpr uint32_t LOCAL_ROPE_FREQ_ROWS =
        (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&
         !KTraits::USE_SHARED_ROPE_FREQ)
            ? (NUM_MMA_D_QK / 2)
            : 1;
    alignas(16) float local_rope_freq[LOCAL_ROPE_FREQ_ROWS][4];
    float(*rope_freq)[4] = local_rope_freq;

    if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama) {
      const float rope_rcp_scale = params.rope_rcp_scale;
      const float rope_rcp_theta = params.rope_rcp_theta;
      if constexpr (KTraits::USE_SHARED_ROPE_FREQ) {
        init_shared_rope_freq<KTraits>(smem_storage.rope_freq_smem, rope_rcp_scale, rope_rcp_theta,
                                       tid);
        rope_freq = smem_storage.rope_freq_smem[lane_idx % 4];
      } else {
        init_rope_freq<KTraits>(local_rope_freq, rope_rcp_scale, rope_rcp_theta, tid.x);
      }
    }

    const uint32_t qo_packed_idx_base =
        (qo_tile_idx * NUM_WARPS_Q + get_warp_idx_q<KTraits>(tid.y)) * NUM_MMA_Q * 16;
    const uint32_t q_stride_n = params.q_stride_n, q_stride_h = params.q_stride_h;
    smem_t<SWIZZLE_MODE_Q> qo_smem(smem_storage.q_smem);
    const uint32_t o_stride_n = num_qo_heads * HEAD_DIM_VO, o_stride_h = HEAD_DIM_VO;

    const bool is_split = (task.dst_slot >= 0);
    const uint32_t dst_slot = is_split ? static_cast<uint32_t>(task.dst_slot) : request_idx;
    DTypeO* dst_base_o = is_split ? tmp_v : out_o;

    DTypeQ* q_ptr_base =
        q + q_indptr[request_idx] * q_stride_n + (kv_head_idx * group_size) * q_stride_h;
    DTypeO* o_ptr_base = dst_base_o + static_cast<size_t>(dst_slot) * o_stride_n +
                         (kv_head_idx * group_size) * o_stride_h;

#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.wait;");
#endif

#pragma unroll 1
    for (uint32_t d_tile = 0; d_tile < (KTraits::USE_VO_SPLIT ? 1u : KTraits::NUM_D_VO_TILES);
         ++d_tile) {
      [[maybe_unused]] const uint32_t d_base = d_tile * KTraits::NUM_MMA_D_VO_TILE;
      if constexpr (KTraits::USE_VO_SPLIT) {
#pragma unroll
        for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
#pragma unroll
          for (uint32_t local_d = 0; local_d < KTraits::NUM_MMA_D_VO_PER_WARP; ++local_d) {
#pragma unroll
            for (uint32_t reg = 0; reg < 8; ++reg) o_frag[mma_q][local_d][reg] = 0.f;
          }
#pragma unroll
          for (uint32_t j = 0; j < 2; ++j) {
            m[mma_q][j] = DTypeQKAccum(-math::inf);
            d[mma_q][j] = 0.f;
          }
        }
      } else {
        init_states<KTraits>(variant, o_frag, m, d);
      }
      uint32_t q_smem_offset_r = qo_smem.get_permuted_offset<UPCAST_STRIDE_Q>(
          get_warp_idx_q<KTraits>(tid.y) * NUM_MMA_Q * 16 + lane_idx % 16, lane_idx / 16);

      load_q_global_smem<KTraits>(qo_packed_idx_base, qo_upper_bound, q_ptr_base, q_stride_n,
                                  q_stride_h, group_size, &qo_smem, tid);

      cp_async::commit_group();

      if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama) {
        cp_async::wait_group<0>();
        block.sync();
        IdType* q_rope_offset = nullptr;
        if constexpr (has_maybe_q_rope_offset_v<Params>) {
          q_rope_offset = params.maybe_q_rope_offset;
        }
        if (q_rope_offset == nullptr) {
          q_smem_inplace_apply_rotary<KTraits>(qo_packed_idx_base, qo_len, kv_len, group_size,
                                               &qo_smem, &q_smem_offset_r, rope_freq, tid);
        } else {
          q_smem_inplace_apply_rotary_with_pos<KTraits>(
              qo_packed_idx_base, q_rope_offset + q_indptr[request_idx], &qo_smem, group_size,
              &q_smem_offset_r, rope_freq, tid);
        }
        block.sync();
      }

      smem_t<SWIZZLE_MODE_KV> k_smem(smem_storage.k_smem),
          v_smem(KTraits::USE_KV_SHARED_SMEM ? smem_storage.k_smem : smem_storage.v_smem);
      constexpr uint32_t NUM_PAGED_KV_OFFSETS = NUM_MMA_KV * KV_THR_LAYOUT_COL / 2 / NUM_WARPS_Q;
      [[maybe_unused]] size_t
          thr_local_kv_offset_k[KTraits::USE_KV_SHARED_SMEM ? 1 : NUM_PAGED_KV_OFFSETS];
      [[maybe_unused]] size_t thr_local_kv_offset_v[KTraits::USE_KV_SHARED_SMEM || SAME_KV_STRIDES
                                                        ? 1
                                                        : NUM_PAGED_KV_OFFSETS];

      uint32_t k_smem_offset_r = k_smem.template get_permuted_offset<UPCAST_STRIDE_K>(
                   get_warp_idx_kv<KTraits>(tid.z) * NUM_MMA_KV * 16 + 8 * (lane_idx / 16) +
                       lane_idx % 8,
                   (lane_idx % 16) / 8),
               k_smem_offset_w = k_smem.template get_permuted_offset<UPCAST_STRIDE_K>(
                   warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL,
                   lane_idx % KV_THR_LAYOUT_COL);
      constexpr bool kRepackActive = KTraits::USE_KV_REPACK;
      [[maybe_unused]] uint32_t v_smem_offset_r = 0;
      uint32_t v_smem_offset_w = v_smem.template get_permuted_offset<UPCAST_STRIDE_V>(
          warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL,
          lane_idx % KV_THR_LAYOUT_COL);
      if constexpr (!KTraits::USE_VO_SPLIT && !kRepackActive) {
        v_smem_offset_r = v_smem.template get_permuted_offset<UPCAST_STRIDE_V>(
            get_warp_idx_kv<KTraits>(tid.z) * NUM_MMA_KV * 16 + lane_idx % 16, lane_idx / 16);
      }

      smem_t<SWIZZLE_MODE_KV> k_smem_bf16(smem_storage.kv_smem_repack_ptr()),
          v_smem_bf16(smem_storage.kv_smem_repack_ptr());
      uint32_t k_smem_offset_r_bf16 = 0, v_smem_offset_r_bf16 = 0;
      if constexpr (KTraits::USE_KV_REPACK) {
        k_smem_offset_r_bf16 = k_smem_bf16.template get_permuted_offset<KTraits::REPACK_STRIDE_QK>(
            get_warp_idx_kv<KTraits>(tid.z) * NUM_MMA_KV * 16 + 8 * (lane_idx / 16) + lane_idx % 8,
            (lane_idx % 16) / 8);
        v_smem_offset_r_bf16 = v_smem_bf16.template get_permuted_offset<KTraits::REPACK_STRIDE_VO>(
            get_warp_idx_kv<KTraits>(tid.z) * NUM_MMA_KV * 16 + lane_idx % 16, lane_idx / 16);
      }

      const IdType last_indptr = paged_kv.indptr[paged_kv.batch_size];

      uint32_t packed_page_iter_base =
          paged_kv.indptr[request_idx] * paged_kv.page_size + chunk_start;
      if constexpr (KTraits::USE_KV_SHARED_SMEM) {
        page_produce_kv_on_the_fly<false, KTraits>(&smem_storage, &k_smem_offset_w, paged_kv.k_data,
                                                   paged_kv, packed_page_iter_base, last_indptr,
                                                   kv_head_idx, 0, chunk_size, warp_idx, lane_idx);
      } else {
#pragma unroll
        for (uint32_t i = 0;
             i < NUM_MMA_KV * (SWIZZLE_MODE_KV == SwizzleMode::k128B ? 4 : 2) / NUM_WARPS_Q; ++i) {
          uint32_t page_iter, entry_idx;
          paged_kv.page_size.divmod(packed_page_iter_base + warp_idx * KV_THR_LAYOUT_ROW +
                                        lane_idx / KV_THR_LAYOUT_COL +
                                        KV_THR_LAYOUT_ROW * NUM_WARPS_Q * NUM_WARPS_KV * i,
                                    page_iter, entry_idx);
          constexpr uint32_t fp4_pack_factor = is_fp4_type_v<DTypeKV> ? 2 : 1;
          const uint32_t feat_idx =
              (lane_idx % KV_THR_LAYOUT_COL) * upcast_size<DTypeKV>() / fp4_pack_factor;
          thr_local_kv_offset_k[i] = paged_kv.protective_get_k_offset(
              page_iter, kv_head_idx, entry_idx, feat_idx, last_indptr);
          if constexpr (!SAME_KV_STRIDES) {
            thr_local_kv_offset_v[i] = paged_kv.protective_get_v_offset(
                page_iter, kv_head_idx, entry_idx, feat_idx, last_indptr);
          }
        }
        page_produce_kv<false, KTraits>(&smem_storage, &k_smem_offset_w, paged_kv.k_data, 0,
                                        thr_local_kv_offset_k, chunk_size, warp_idx, lane_idx);
      }
      page_produce_kv_sf<false, KTraits>(
          &smem_storage, maybe_k_cache_sf, packed_page_iter_base,
          last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx, k_sf_stride_page, k_sf_stride_h,
          k_sf_stride_n, paged_kv.page_size, paged_kv.indices, 0, chunk_size, warp_idx, lane_idx);
      page_produce_kv_token_head_sf<false, KTraits>(
          &smem_storage, reinterpret_cast<const float*>(maybe_k_cache_sf), packed_page_iter_base,
          last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx, k_sf_stride_page, k_sf_stride_h,
          k_sf_stride_n, paged_kv.page_size, paged_kv.indices, 0, chunk_size, warp_idx, lane_idx);
      cp_async::commit_group();
      if constexpr (!KTraits::USE_KV_SHARED_SMEM) {
        if constexpr (SAME_KV_STRIDES) {
          page_produce_kv<true, KTraits>(&smem_storage, &v_smem_offset_w, paged_kv.v_data, 0,
                                         thr_local_kv_offset_k, chunk_size, warp_idx, lane_idx);
        } else {
          page_produce_kv<true, KTraits>(&smem_storage, &v_smem_offset_w, paged_kv.v_data, 0,
                                         thr_local_kv_offset_v, chunk_size, warp_idx, lane_idx);
        }
        page_produce_kv_sf<true, KTraits>(&smem_storage, maybe_v_cache_sf, packed_page_iter_base,
                                          last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx,
                                          v_sf_stride_page, v_sf_stride_h, v_sf_stride_n,
                                          paged_kv.page_size, paged_kv.indices, 0, chunk_size,
                                          warp_idx, lane_idx);
        page_produce_kv_token_head_sf<true, KTraits>(
            &smem_storage, reinterpret_cast<const float*>(maybe_v_cache_sf), packed_page_iter_base,
            last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx, v_sf_stride_page,
            v_sf_stride_h, v_sf_stride_n, paged_kv.page_size, paged_kv.indices, 0, chunk_size,
            warp_idx, lane_idx);
        cp_async::commit_group();
      }

      uint32_t num_iterations_prefix = 0;
      uint32_t num_iterations_mask = 0;
      uint32_t num_iterations = 0;

      if constexpr (MASK_MODE != MaskMode::kMultiItemScoring) {
        num_iterations = ceil_div(
            (MASK_MODE == MaskMode::kCausal
                 ? min(chunk_size,
                       sub_if_greater_or_zero(
                           kv_len - qo_len + ceil_div(((qo_tile_idx + 1) * CTA_TILE_Q), group_size),
                           chunk_start))
                 : chunk_size),
            CTA_TILE_KV);
      } else if constexpr (MASK_MODE == MaskMode::kMultiItemScoring) {
        num_iterations_prefix = ceil_div(
            min(min(chunk_size,
                    sub_if_greater_or_zero(
                        kv_len - qo_len + ceil_div(((qo_tile_idx + 1) * CTA_TILE_Q), group_size),
                        chunk_start)),
                sub_if_greater_or_zero(__ldg(maybe_prefix_len_ptr + request_idx), chunk_start)),
            CTA_TILE_KV);
        num_iterations_mask =
            max(min(chunk_size,
                    sub_if_greater_or_zero(
                        sub_if_greater_or_zero(
                            kv_len - qo_len + ceil_div((qo_tile_idx * CTA_TILE_Q), group_size),
                            __ldg(maybe_max_item_len_ptr + request_idx)),
                        chunk_start)) /
                    (CTA_TILE_KV),
                num_iterations_prefix);
        num_iterations = max(
            num_iterations_mask,
            ceil_div(min(chunk_size, sub_if_greater_or_zero(
                                         kv_len - qo_len +
                                             ceil_div(((qo_tile_idx + 1) * CTA_TILE_Q), group_size),
                                         chunk_start)),
                     CTA_TILE_KV));
      }

      const uint32_t window_iteration = ceil_div(
          sub_if_greater_or_zero(kv_len + ceil_div((qo_tile_idx + 1) * CTA_TILE_Q, group_size),
                                 qo_len + window_left + chunk_start),
          CTA_TILE_KV);

      const uint32_t mask_iteration =
          (MASK_MODE == MaskMode::kCausal || MASK_MODE == MaskMode::kMultiItemScoring
               ? min(chunk_size,
                     sub_if_greater_or_zero(
                         kv_len + ceil_div((qo_tile_idx * CTA_TILE_Q), group_size) - qo_len,
                         chunk_start))
               : chunk_size) /
          CTA_TILE_KV;

#pragma unroll 1
      for (uint32_t iter = 0; iter < num_iterations;
           iter = (MASK_MODE == MaskMode::kMultiItemScoring)
                      ? ((iter + 1 == num_iterations_prefix) ? num_iterations_mask : (iter + 1))
                      : (iter + 1)) {
        const uint32_t prefetch_skip_step =
            (MASK_MODE == MaskMode::kMultiItemScoring)
                ? ((iter + 1 == num_iterations_prefix)
                       ? (num_iterations_mask - num_iterations_prefix)
                       : 0)
                : 0;
        const uint32_t next_packed_page_iter_base =
            packed_page_iter_base + (1 + prefetch_skip_step) * CTA_TILE_KV;
        if constexpr (!KTraits::USE_KV_SHARED_SMEM) {
          packed_page_iter_base = next_packed_page_iter_base;
#pragma unroll
          for (uint32_t i = 0;
               i < NUM_MMA_KV * (SWIZZLE_MODE_KV == SwizzleMode::k128B ? 4 : 2) / NUM_WARPS_Q;
               ++i) {
            uint32_t page_iter, entry_idx;
            paged_kv.page_size.divmod(packed_page_iter_base + warp_idx * KV_THR_LAYOUT_ROW +
                                          lane_idx / KV_THR_LAYOUT_COL +
                                          KV_THR_LAYOUT_ROW * NUM_WARPS_Q * NUM_WARPS_KV * i,
                                      page_iter, entry_idx);
            constexpr uint32_t fp4_pack_factor = is_fp4_type_v<DTypeKV> ? 2 : 1;
            const uint32_t feat_idx =
                (lane_idx % KV_THR_LAYOUT_COL) * upcast_size<DTypeKV>() / fp4_pack_factor;
            thr_local_kv_offset_k[i] = paged_kv.protective_get_k_offset(
                page_iter, kv_head_idx, entry_idx, feat_idx, last_indptr);
            if constexpr (!SAME_KV_STRIDES) {
              thr_local_kv_offset_v[i] = paged_kv.protective_get_v_offset(
                  page_iter, kv_head_idx, entry_idx, feat_idx, last_indptr);
            }
          }
        }
        if constexpr (KTraits::USE_KV_SHARED_SMEM) {
          cp_async::wait_group<0>();
        } else {
          cp_async::wait_group<1>();
        }
        block.sync();

        uint32_t kv_idx_base =
            chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>(tid.z)) * NUM_MMA_KV * 16;
        [[maybe_unused]] uint32_t kv_rope_base =
            kv_idx_base +
            (paged_kv.rope_pos_offset == nullptr ? 0 : paged_kv.rope_pos_offset[request_idx]);

        if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama) {
          if constexpr (!is_fp4_type_v<DTypeKV>) {
            k_smem_inplace_apply_rotary<KTraits>(
                (paged_kv.rope_pos_offset == nullptr ? 0 : paged_kv.rope_pos_offset[request_idx]) +
                    chunk_start + iter * CTA_TILE_KV,
                &k_smem, &k_smem_offset_r, rope_freq, tid);
            block.sync();
          }
        }

        if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&
                      is_fp4_type_v<DTypeKV>) {
          compute_qk_fp4_rope<KTraits>(
              &qo_smem, &q_smem_offset_r, &k_smem, &k_smem_offset_r,
              smem_storage.k_sf_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                         16 * KTraits::NUM_MMA_D_QK),
              lane_idx, kv_rope_base, rope_freq, s_frag);
        } else if constexpr (kRepackActive) {
          repack_kv_tile_to_16b<KTraits, KTraits::HEAD_DIM_QK>(
              smem_storage.k_smem, smem_storage.k_sf_smem_ptr(), smem_storage.kv_smem_repack_ptr(),
              warp_idx * WARP_SIZE + lane_idx);
          block.sync();
          compute_qk<KTraits, /*REPACK_BF16=*/true>(
              &qo_smem, &q_smem_offset_r, &k_smem_bf16, &k_smem_offset_r_bf16,
              smem_storage.k_sf_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                         16 * KTraits::NUM_MMA_D_QK),
              lane_idx, s_frag,
              smem_storage.k_scale_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                            16));
        } else if constexpr (KTraits::USE_FP8_MMA) {
          compute_qk_fp8<KTraits>(&qo_smem, &q_smem_offset_r, &k_smem, &k_smem_offset_r, s_frag);
        } else {
          compute_qk<KTraits>(
              &qo_smem, &q_smem_offset_r, &k_smem, &k_smem_offset_r,
              smem_storage.k_sf_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                         16 * KTraits::NUM_MMA_D_QK),
              lane_idx, s_frag,
              smem_storage.k_scale_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                            16));
        }
        logits_transform<KTraits>(params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
                                  kv_idx_base, qo_len, kv_len, chunk_end, group_size, s_frag, tid,
                                  kv_head_idx);

        if (MASK_MODE == MaskMode::kCustom) {
          logits_mask<KTraits>(params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
                               kv_idx_base, qo_len, kv_len, chunk_end, group_size, s_frag, tid,
                               kv_head_idx);
        } else {
          if constexpr (MASK_MODE != MaskMode::kMultiItemScoring) {
            if (iter >= mask_iteration || iter < window_iteration) {
              logits_mask<KTraits>(params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
                                   kv_idx_base, qo_len, kv_len, chunk_end, group_size, s_frag, tid,
                                   kv_head_idx);
            }
          } else if constexpr (MASK_MODE == MaskMode::kMultiItemScoring) {
            if (iter + 1 >= num_iterations_prefix) {
              logits_mask_multi_item_scoring<KTraits>(
                  params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base, kv_idx_base,
                  qo_len, kv_len, window_left, chunk_end, group_size, s_frag,
                  __ldg(maybe_prefix_len_ptr + request_idx),
                  maybe_token_pos_in_items_ptr + request_idx * token_pos_in_items_len, tid.x,
                  kv_head_idx);
            } else {
              if (iter >= mask_iteration || iter < window_iteration) {
                logits_mask<KTraits>(params, variant, /*batch_idx=*/request_idx, qo_packed_idx_base,
                                     kv_idx_base, qo_len, kv_len, chunk_end, group_size, s_frag,
                                     tid, kv_head_idx);
              }
            }
          }
        }

        if constexpr (KTraits::USE_VO_SPLIT) {
          vosplit_softmax_store_p<KTraits>(variant, s_frag, m, d, o_scale, &smem_storage,
                                           get_warp_idx_kv<KTraits>(tid.z),
                                           get_warp_idx_q<KTraits>(tid.y), lane_idx);
        } else {
          update_mdo_states<KTraits>(variant, s_frag, o_frag, m, d);
        }

        block.sync();
        if constexpr (KTraits::USE_KV_SHARED_SMEM) {
          page_produce_kv_on_the_fly<true, KTraits>(
              &smem_storage, &v_smem_offset_w, paged_kv.v_data, paged_kv, packed_page_iter_base,
              last_indptr, kv_head_idx, iter * CTA_TILE_KV, chunk_size, warp_idx, lane_idx);
          page_produce_kv_token_head_sf<true, KTraits>(
              &smem_storage, reinterpret_cast<const float*>(maybe_v_cache_sf),
              packed_page_iter_base, last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx,
              v_sf_stride_page, v_sf_stride_h, v_sf_stride_n, paged_kv.page_size, paged_kv.indices,
              iter * CTA_TILE_KV, chunk_size, warp_idx, lane_idx);
          cp_async::commit_group();
          cp_async::wait_group<0>();
        } else {
          page_produce_kv<false, KTraits>(&smem_storage, &k_smem_offset_w, paged_kv.k_data,
                                          (iter + 1) * CTA_TILE_KV, thr_local_kv_offset_k,
                                          chunk_size, warp_idx, lane_idx);
          page_produce_kv_sf<false, KTraits>(
              &smem_storage, maybe_k_cache_sf, packed_page_iter_base,
              last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx, k_sf_stride_page,
              k_sf_stride_h, k_sf_stride_n, paged_kv.page_size, paged_kv.indices,
              (iter + 1) * CTA_TILE_KV, chunk_size, warp_idx, lane_idx);
          page_produce_kv_token_head_sf<false, KTraits>(
              &smem_storage, reinterpret_cast<const float*>(maybe_k_cache_sf),
              packed_page_iter_base, last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx,
              k_sf_stride_page, k_sf_stride_h, k_sf_stride_n, paged_kv.page_size, paged_kv.indices,
              (iter + 1) * CTA_TILE_KV, chunk_size, warp_idx, lane_idx);
          cp_async::commit_group();
          cp_async::wait_group<1>();
        }
        block.sync();

        if constexpr (KTraits::USE_VO_SPLIT) {
          const uint32_t warp_vo_base =
              get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_D_VO_PER_WARP;
          if constexpr (KTraits::USE_FP8_MMA) {
            vosplit_compute_pv_fp8<KTraits>(&smem_storage, o_frag, o_scale, warp_vo_base,
                                            get_warp_idx_q<KTraits>(tid.y), lane_idx);
          } else {
            vosplit_compute_pv<KTraits>(&smem_storage, o_frag, o_scale, warp_vo_base,
                                        get_warp_idx_q<KTraits>(tid.y), lane_idx);
          }
        } else if constexpr (kRepackActive) {
          repack_kv_tile_to_16b<KTraits, KTraits::HEAD_DIM_VO>(
              smem_storage.v_smem, smem_storage.v_sf_smem_ptr(), smem_storage.kv_smem_repack_ptr(),
              warp_idx * WARP_SIZE + lane_idx);
          block.sync();
          compute_sfm_v<KTraits, /*REPACK_BF16=*/true>(
              &v_smem_bf16, &v_smem_offset_r_bf16,
              smem_storage.v_sf_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                         16 * KTraits::NUM_MMA_D_VO),
              lane_idx, s_frag, o_frag, d, d_base,
              smem_storage.v_scale_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                            16));
        } else {
          compute_sfm_v<KTraits>(
              &v_smem, &v_smem_offset_r,
              smem_storage.v_sf_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                         16 * KTraits::NUM_MMA_D_VO),
              lane_idx, s_frag, o_frag, d, d_base,
              smem_storage.v_scale_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                            16));
        }

        block.sync();
        if constexpr (KTraits::USE_KV_SHARED_SMEM) {
          page_produce_kv_on_the_fly<false, KTraits>(
              &smem_storage, &k_smem_offset_w, paged_kv.k_data, paged_kv,
              next_packed_page_iter_base, last_indptr, kv_head_idx, (iter + 1) * CTA_TILE_KV,
              chunk_size, warp_idx, lane_idx);
          page_produce_kv_token_head_sf<false, KTraits>(
              &smem_storage, reinterpret_cast<const float*>(maybe_k_cache_sf),
              next_packed_page_iter_base, last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx,
              k_sf_stride_page, k_sf_stride_h, k_sf_stride_n, paged_kv.page_size, paged_kv.indices,
              (iter + 1) * CTA_TILE_KV, chunk_size, warp_idx, lane_idx);
          cp_async::commit_group();
          packed_page_iter_base = next_packed_page_iter_base;
        } else {
          if constexpr (SAME_KV_STRIDES) {
            page_produce_kv<true, KTraits>(&smem_storage, &v_smem_offset_w, paged_kv.v_data,
                                           (iter + 1) * CTA_TILE_KV, thr_local_kv_offset_k,
                                           chunk_size, warp_idx, lane_idx);
          } else {
            page_produce_kv<true, KTraits>(&smem_storage, &v_smem_offset_w, paged_kv.v_data,
                                           (iter + 1) * CTA_TILE_KV, thr_local_kv_offset_v,
                                           chunk_size, warp_idx, lane_idx);
          }
          page_produce_kv_sf<true, KTraits>(
              &smem_storage, maybe_v_cache_sf, packed_page_iter_base,
              last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx, v_sf_stride_page,
              v_sf_stride_h, v_sf_stride_n, paged_kv.page_size, paged_kv.indices,
              (iter + 1) * CTA_TILE_KV, chunk_size, warp_idx, lane_idx);
          page_produce_kv_token_head_sf<true, KTraits>(
              &smem_storage, reinterpret_cast<const float*>(maybe_v_cache_sf),
              packed_page_iter_base, last_indptr * (uint32_t)paged_kv.page_size, kv_head_idx,
              v_sf_stride_page, v_sf_stride_h, v_sf_stride_n, paged_kv.page_size, paged_kv.indices,
              (iter + 1) * CTA_TILE_KV, chunk_size, warp_idx, lane_idx);
          cp_async::commit_group();
        }
      }
      cp_async::wait_group<0>();
      block.sync();

      finalize_m<KTraits>(variant, m);

      if constexpr (KTraits::USE_VO_SPLIT) {
        vosplit_write_o<KTraits>(o_frag, d, o_ptr_base, qo_packed_idx_base, qo_len,
                                 o_stride_n, o_stride_h,
                                 get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_D_VO_PER_WARP,
                                 group_size, lane_idx);
      } else {
        threadblock_sync_mdo_states<KTraits>(o_frag, &smem_storage, m, d, warp_idx, lane_idx, tid);
        transform_output<KTraits, Params>(params, variant, o_frag, m, d, /*batch_idx=*/request_idx,
                                          0U, qo_packed_idx_base, warp_idx, lane_idx,
                                          kv_head_idx, group_size);
        write_o_reg_gmem<KTraits>(o_frag, &qo_smem, o_ptr_base + d_base * 16, qo_packed_idx_base,
                                  qo_len, o_stride_n, o_stride_h, group_size, tid);
      }

      if constexpr (variant.use_softmax) {
        if (is_split && tmp_s != nullptr) {
          if (get_warp_idx_kv<KTraits>(tid.z) == 0) {
#pragma unroll
            for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
#pragma unroll
              for (uint32_t j = 0; j < 2; ++j) {
                uint32_t q, r;
                group_size.divmod(qo_packed_idx_base + lane_idx / 4 + j * 8 + mma_q * 16, q, r);
                const uint32_t qo_head_idx = kv_head_idx * group_size + r;
                const uint32_t qo_idx = q;
                if (qo_idx < qo_upper_bound) {
                  tmp_s[static_cast<size_t>(dst_slot) * num_qo_heads + qo_head_idx] =
                      math::ptx_log2(d[mma_q][j]) + float(m[mma_q][j]);
                }
              }
            }
          }
        }
      }
      block.sync();
    }

#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.launch_dependents;");
#endif
#if (__CUDA_ARCH__ < 800)
  }
#endif
}

template <bool SAME_KV_STRIDES, typename KTraits, typename Params>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void UnifiedTcTaskKernel(
    const __grid_constant__ Params params,
    const kv_sched::SimtTask* __restrict__ tasks, uint32_t num_tasks,
    const uint32_t* __restrict__ num_tasks_ptr,
    typename Params::DTypeO* __restrict__ tmp_v,
    float* __restrict__ tmp_s) {
  extern __shared__ uint8_t smem[];
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStoragePaged&>(smem);
  UnifiedTcSliceDevice<KTraits, SAME_KV_STRIDES>(
      params, smem_storage, tasks, num_tasks, num_tasks_ptr, tmp_v, tmp_s);
}

template <bool SAME_KV_STRIDES, uint32_t CTA_TILE_Q, uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO,
          PosEncodingMode POS_ENCODING_MODE, bool USE_FP16_QK_REDUCTION, MaskMode MASK_MODE,
          bool USE_TOKEN_HEAD_SF, typename AttentionVariant, typename Params>
cudaError_t UnifiedTcTaskDispatched(
    Params params, const kv_sched::SimtTask* tasks_d, uint32_t grid_tasks,
    const uint32_t* num_tasks_d, typename Params::DTypeO* tmp_v, float* tmp_s,
    const int32_t* slot_indptr_d, bool has_splits, cudaStream_t stream) {
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeQKAccum =
      typename std::conditional<USE_FP16_QK_REDUCTION && std::is_same_v<DTypeQ, half>, half,
                                float>::type;

  const uint32_t num_qo_heads = params.num_qo_heads;
  const uint32_t num_kv_heads = params.paged_kv.num_heads;
  const uint32_t num_rows = params.paged_kv.batch_size;
  if (grid_tasks == 0 || num_rows == 0) return cudaSuccess;

  constexpr bool kBf16VOSplit = ((sizeof(DTypeKV) == 2) || is_fp4_type_v<DTypeKV>) &&
                                (HEAD_DIM_VO >= 512) && (CTA_TILE_Q == 32);
  constexpr uint32_t NUM_MMA_Q = kBf16VOSplit ? 1 : get_num_mma_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_Q = kBf16VOSplit ? 2 : get_num_warps_q(CTA_TILE_Q);
  constexpr uint32_t NUM_WARPS_KV = kBf16VOSplit ? 2 : get_num_warps_kv(CTA_TILE_Q);

  dim3 nblks(grid_tasks, 1, num_kv_heads);
  dim3 nthrs(32, NUM_WARPS_Q, NUM_WARPS_KV);
  constexpr uint32_t NUM_MMA_D_QK = HEAD_DIM_QK / 16;

  int dev_id = 0;
  FLASHINFER_CUDA_CALL(cudaGetDevice(&dev_id));
  int max_smem_per_sm = 0;
  FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(&max_smem_per_sm,
                                              cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev_id));
  int max_smem_per_block_optin = 0;
  FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(&max_smem_per_block_optin,
                                              cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id));

  constexpr bool kUseRepack =
      use_kv_repack<DTypeKV, CTA_TILE_Q, HEAD_DIM_QK, HEAD_DIM_VO>(kPrefillLauncherRepacksFp4);
  constexpr bool kKVShared = !is_fp4_type_v<DTypeKV> && (HEAD_DIM_VO / 16 > 16) &&
                             ((HEAD_DIM_VO / 16) % NUM_WARPS_KV == 0) &&
                             (HEAD_DIM_QK == HEAD_DIM_VO) &&
                             (sizeof(DTypeKV) == 2 || CTA_TILE_Q > 16);
  constexpr bool kVOSplitDispatch =
      (HEAD_DIM_VO / 16 > 16 || std::is_same_v<DTypeQ, __nv_fp8_e4m3>) &&
      ((HEAD_DIM_VO / 16) % NUM_WARPS_KV == 0);
  constexpr uint32_t kKVSmemPerMmaKV =
      (kKVShared ? (HEAD_DIM_QK * 16 * NUM_WARPS_KV * sizeof(DTypeKV))
                 : ((HEAD_DIM_QK + HEAD_DIM_VO) * 16 * NUM_WARPS_KV * sizeof(DTypeKV))) +
      (kUseRepack ? ((HEAD_DIM_QK > HEAD_DIM_VO ? HEAD_DIM_QK : HEAD_DIM_VO) * 16 * NUM_WARPS_KV *
                     sizeof(DTypeQ))
                  : 0u) +
      (is_fp4_type_v<DTypeKV>
           ? ((HEAD_DIM_QK + HEAD_DIM_VO) * 16 * NUM_WARPS_KV / NVFP4_SF_VEC_SIZE)
           : 0u) +
      (kVOSplitDispatch ? (CTA_TILE_Q * NUM_WARPS_KV * 16 * sizeof(DTypeQ)) : 0u);
  constexpr uint32_t kVOSplitFixedSmem =
      kVOSplitDispatch ? (NUM_WARPS_KV * CTA_TILE_Q * 8u + 2048u) : 0u;
  constexpr uint32_t kSharedRopeFreqSmem = (POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&
                                            HEAD_DIM_QK > 256 && HEAD_DIM_QK == HEAD_DIM_VO)
                                               ? (4u * (NUM_MMA_D_QK / 2) * 4u * sizeof(float))
                                               : 0u;
  constexpr uint32_t kFixedSmem =
      CTA_TILE_Q * HEAD_DIM_QK * sizeof(DTypeQ) + kVOSplitFixedSmem + kSharedRopeFreqSmem;
  constexpr uint32_t kMinValidMmaKV =
      (sizeof(DTypeKV) == 1 && NUM_WARPS_Q > 2) ? (NUM_WARPS_Q / 2) : 1;
  constexpr uint32_t kScaleSmemPerMmaKV = USE_TOKEN_HEAD_SF ? (128 * NUM_WARPS_KV) : 0;
  constexpr uint32_t kKVSmemRepackTerm =
      (kUseRepack ? ((HEAD_DIM_QK > HEAD_DIM_VO ? HEAD_DIM_QK : HEAD_DIM_VO) * 16 * NUM_WARPS_KV *
                     sizeof(DTypeQ))
                  : 0u);
  constexpr uint32_t kKVSmemPerMmaKVNoRepack = kKVSmemPerMmaKV - kKVSmemRepackTerm;
  const bool kSmemFitsRepackWithScale =
      (kFixedSmem + kMinValidMmaKV * (kKVSmemPerMmaKV + kScaleSmemPerMmaKV)) <=
      (uint32_t)max_smem_per_block_optin;
  const bool disable_repack = USE_TOKEN_HEAD_SF && !kSmemFitsRepackWithScale;
  const uint32_t kKVSmemPerMmaKVEffective =
      disable_repack ? kKVSmemPerMmaKVNoRepack : kKVSmemPerMmaKV;
  const int num_ctas_per_sm =
      static_cast<uint32_t>(max_smem_per_sm) >= 2U * (kFixedSmem + kMinValidMmaKV * kKVSmemPerMmaKV) ? 2 : 1;
  const int max_smem_per_threadblock =
      min(max_smem_per_sm / num_ctas_per_sm, max_smem_per_block_optin);

  const uint32_t max_num_mma_kv_reg =
      (HEAD_DIM_VO >= 128 && NUM_MMA_Q == 2 && POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&
       !USE_FP16_QK_REDUCTION)
          ? 2
          : (8 / NUM_MMA_Q);
  const int max_num_mma_kv_smem_occ = (max_smem_per_threadblock - static_cast<int>(kFixedSmem)) /
                                      static_cast<int>(kKVSmemPerMmaKVEffective);
  int max_num_mma_kv_smem = max_num_mma_kv_smem_occ;
  if (USE_TOKEN_HEAD_SF) {
    const int max_num_mma_kv_smem_scale =
        (max_smem_per_block_optin - static_cast<int>(kFixedSmem)) /
        static_cast<int>(kKVSmemPerMmaKVEffective + kScaleSmemPerMmaKV);
    max_num_mma_kv_smem = min(max_num_mma_kv_smem_occ, max_num_mma_kv_smem_scale);
  }
  if (max_num_mma_kv_smem < 1) {
    FLASHINFER_ERROR("SMEM budget exceeded for UnifiedTcTaskDispatched.");
  }

  DISPATCH_NUM_MMA_KV(
      min(static_cast<uint32_t>(max_num_mma_kv_smem), max_num_mma_kv_reg), NUM_MMA_KV, {
        using KTraits =
            KernelTraits<MASK_MODE, CTA_TILE_Q, NUM_MMA_Q, NUM_MMA_KV, HEAD_DIM_QK / 16, HEAD_DIM_VO / 16,
                         NUM_WARPS_Q, NUM_WARPS_KV, POS_ENCODING_MODE, DTypeQ, DTypeKV, typename Params::DTypeO,
                         DTypeQKAccum, typename Params::IdType, AttentionVariant,
                         kPrefillLauncherRepacksFp4, USE_TOKEN_HEAD_SF>;
        if constexpr (KTraits::IsInvalid()) {
          FLASHINFER_ERROR("Invalid KTraits configuration in UnifiedTcTaskDispatched.");
        } else {
          using KTraitsNoRepack =
              KernelTraits<MASK_MODE, CTA_TILE_Q, NUM_MMA_Q, NUM_MMA_KV, HEAD_DIM_QK / 16, HEAD_DIM_VO / 16,
                           NUM_WARPS_Q, NUM_WARPS_KV, POS_ENCODING_MODE, DTypeQ, DTypeKV, typename Params::DTypeO,
                           DTypeQKAccum, typename Params::IdType, AttentionVariant,
                           kPrefillLauncherRepacksFp4, USE_TOKEN_HEAD_SF, true>;
          const size_t smem_size = disable_repack
                                       ? sizeof(typename KTraitsNoRepack::SharedStoragePaged)
                                       : sizeof(typename KTraits::SharedStoragePaged);
          auto kernel = UnifiedTcTaskKernel<SAME_KV_STRIDES, KTraits, Params>;
          FLASHINFER_CUDA_CALL(
              cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
          kernel<<<nblks, nthrs, smem_size, stream>>>(
              params, tasks_d, grid_tasks, num_tasks_d, tmp_v, tmp_s);
          if (has_splits && slot_indptr_d != nullptr) {
            constexpr uint32_t kMergeVec = 8U;
            constexpr uint32_t kMergeBdx = HEAD_DIM_VO / kMergeVec;
            MergeSplitSlotsKernel<kMergeVec, kMergeBdx, typename Params::DTypeO, typename Params::DTypeO>
                <<<num_rows * num_qo_heads, kMergeBdx, 0, stream>>>(
                    tmp_v, tmp_s, slot_indptr_d, params.o, num_rows, num_qo_heads);
          }
        }
      });
  return cudaSuccess;
}

}  // namespace flashinfer
