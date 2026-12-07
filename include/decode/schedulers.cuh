#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include <cub/block/block_scan.cuh>

#include "unified_simt_inner.cuh"

namespace kv_sched {

struct SimtTask {
  int32_t row_idx;
  uint32_t tok_start;
  uint32_t tok_end;
  int32_t dst_slot;  // -1 => writethrough to O[row_idx]; >= 0 => tmp_v[dst_slot]
};

template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM,
          flashinfer::PosEncodingMode POS_MODE, uint32_t NUM_STAGES_SMEM,
          uint32_t TILE_SIZE_PER_BDX, uint32_t VEC_SIZE, uint32_t BDX,
          uint32_t BDY, uint32_t BDZ, typename AttentionVariant, typename Params>
__global__ void UnifiedSimtTaskKernel(const __grid_constant__ Params params,
                                      const SimtTask* __restrict__ tasks,
                                      uint32_t num_tasks,
                                      typename Params::DTypeO* __restrict__ tmp_v,
                                      float* __restrict__ tmp_s) {
  const uint32_t task_idx = blockIdx.x;
  const uint32_t kv_head_idx = blockIdx.y;
  if (task_idx >= num_tasks) return;

  const SimtTask t = tasks[task_idx];
  if (t.row_idx < 0 || t.tok_end <= t.tok_start) return;

  extern __shared__ uint8_t smem[];
  const bool is_split = (t.dst_slot >= 0);
  typename Params::DTypeO* dst_o = is_split ? tmp_v : params.o;
  float* dst_lse = is_split ? tmp_s : params.lse;
  const uint32_t slot = is_split ? static_cast<uint32_t>(t.dst_slot)
                                 : static_cast<uint32_t>(t.row_idx);

  flashinfer::UnifiedSimtSliceDevice<POS_MODE, NUM_STAGES_SMEM,
                                     TILE_SIZE_PER_BDX, VEC_SIZE, BDX, BDY, BDZ,
                                     AttentionVariant, Params>(
      params, smem, static_cast<uint32_t>(t.row_idx), kv_head_idx, t.tok_start,
      t.tok_end, dst_o, dst_lse, slot, threadIdx.x, threadIdx.y, threadIdx.z);
}

// 1. Tangram Static AOT Split Map (Host planner, zero runtime length peeking)
inline void BuildTangramStaticPlan(const std::vector<int32_t>& seq_lens,
                                   const std::vector<int32_t>& static_splits_per_row,
                                   uint32_t page_size,
                                   std::vector<SimtTask>& tasks_out,
                                   std::vector<int32_t>& slot_indptr_out,
                                   int32_t& total_tmp_slots_out) {
  const uint32_t R = static_cast<uint32_t>(seq_lens.size());
  tasks_out.clear();
  slot_indptr_out.assign(R + 1, 0);
  int32_t cur_slot = 0;

  for (uint32_t r = 0; r < R; ++r) {
    const uint32_t len = static_cast<uint32_t>(seq_lens[r]);
    const uint32_t total_pages = (len + page_size - 1) / page_size;
    const uint32_t splits = static_cast<uint32_t>(std::max(1, static_splits_per_row[r]));
    if (splits == 1 || total_pages <= 1) {
      tasks_out.push_back({static_cast<int32_t>(r), 0, len, -1});
      slot_indptr_out[r + 1] = cur_slot;
    } else {
      const uint32_t pages_per_split = (total_pages + splits - 1) / splits;
      uint32_t active_splits = 0;
      for (uint32_t s = 0; s < splits; ++s) {
        const uint32_t p0 = s * pages_per_split;
        if (p0 >= total_pages) break;
        const uint32_t p1 = std::min(total_pages, (s + 1) * pages_per_split);
        const uint32_t t0 = p0 * page_size;
        const uint32_t t1 = std::min(len, p1 * page_size);
        tasks_out.push_back({static_cast<int32_t>(r), t0, t1,
                             cur_slot + static_cast<int32_t>(active_splits)});
        ++active_splits;
      }
      if (active_splits == 1) {
        tasks_out.back().dst_slot = -1;
      } else {
        cur_slot += static_cast<int32_t>(active_splits);
      }
      slot_indptr_out[r + 1] = cur_slot;
    }
  }
  total_tmp_slots_out = cur_slot;
}

// 2. Host 2D Merge-Path Planner
inline void BuildHostMergePathPlan(const std::vector<int32_t>& kv_indptr,
                                   const std::vector<int32_t>& seq_lens,
                                   uint32_t page_size, uint32_t num_ctas_per_head,
                                   std::vector<SimtTask>& tasks_out,
                                   std::vector<int32_t>& slot_indptr_out,
                                   int32_t& total_tmp_slots_out) {
  const uint32_t R = static_cast<uint32_t>(seq_lens.size());
  std::vector<uint64_t> work_indptr(R + 1, 0);
  for (uint32_t r = 0; r < R; ++r) {
    const uint64_t pages_r = static_cast<uint64_t>(kv_indptr[r + 1] - kv_indptr[r]);
    work_indptr[r + 1] = work_indptr[r] + pages_r + 1ULL;
  }
  const uint64_t total_work = work_indptr[R];

  struct Seg {
    uint32_t p0, p1;
  };
  std::vector<std::vector<Seg>> row_segs(R);

  auto find_row = [&](uint64_t w) -> uint32_t {
    auto it = std::upper_bound(work_indptr.begin(), work_indptr.end(), w);
    uint32_t r = static_cast<uint32_t>((it - work_indptr.begin()) - 1);
    return std::min(r, R - 1);
  };

  for (uint32_t c = 0; c < num_ctas_per_head; ++c) {
    const uint64_t d0 = (static_cast<uint64_t>(c) * total_work) / num_ctas_per_head;
    const uint64_t d1 = (static_cast<uint64_t>(c + 1) * total_work) / num_ctas_per_head;
    if (d0 >= d1) continue;

    const uint32_t r0 = find_row(d0);
    const uint32_t r1 = find_row(d1 - 1);
    for (uint32_t r = r0; r <= r1; ++r) {
      const uint64_t w_beg = work_indptr[r];
      const uint64_t pages_r = static_cast<uint64_t>(kv_indptr[r + 1] - kv_indptr[r]);
      const uint64_t w_end = w_beg + pages_r;
      const uint64_t c0 = std::max(d0, w_beg);
      const uint64_t c1 = std::min(d1, w_end);
      if (c0 < c1) {
        row_segs[r].push_back(
            {static_cast<uint32_t>(c0 - w_beg), static_cast<uint32_t>(c1 - w_beg)});
      }
    }
  }

  tasks_out.clear();
  slot_indptr_out.assign(R + 1, 0);
  int32_t cur_slot = 0;
  for (uint32_t r = 0; r < R; ++r) {
    const uint32_t len = static_cast<uint32_t>(seq_lens[r]);
    const auto& segs = row_segs[r];
    if (segs.size() == 1) {
      tasks_out.push_back({static_cast<int32_t>(r), 0, len, -1});
      slot_indptr_out[r + 1] = cur_slot;
    } else {
      for (const auto& sg : segs) {
        const uint32_t t0 = sg.p0 * page_size;
        const uint32_t t1 = std::min(len, sg.p1 * page_size);
        tasks_out.push_back({static_cast<int32_t>(r), t0, t1, cur_slot++});
      }
      slot_indptr_out[r + 1] = cur_slot;
    }
  }
  total_tmp_slots_out = cur_slot;
}

// 2b. Thresholded / Page-Snapped Host 2D Merge-Path Planner (H1a/H3b)
inline void BuildHostMergePathSnappedPlan(
    const std::vector<int32_t>& kv_indptr, const std::vector<int32_t>& seq_lens,
    uint32_t page_size, uint32_t num_ctas_per_head, uint32_t min_split_pages,
    uint32_t min_piece_pages, std::vector<SimtTask>& tasks_out,
    std::vector<int32_t>& slot_indptr_out, int32_t& total_tmp_slots_out) {
  const uint32_t R = static_cast<uint32_t>(seq_lens.size());
  std::vector<uint64_t> work_indptr(R + 1, 0);
  for (uint32_t r = 0; r < R; ++r) {
    const uint64_t pages_r = static_cast<uint64_t>(kv_indptr[r + 1] - kv_indptr[r]);
    work_indptr[r + 1] = work_indptr[r] + pages_r + 1ULL;
  }
  const uint64_t total_work = work_indptr[R];

  auto find_row = [&](uint64_t w) -> uint32_t {
    auto it = std::upper_bound(work_indptr.begin(), work_indptr.end(), w);
    uint32_t r = static_cast<uint32_t>((it - work_indptr.begin()) - 1);
    return std::min(r, R - 1);
  };

  std::vector<uint64_t> cuts(num_ctas_per_head + 1, 0);
  for (uint32_t c = 0; c <= num_ctas_per_head; ++c) {
    cuts[c] = (static_cast<uint64_t>(c) * total_work) / num_ctas_per_head;
  }
  for (uint32_t c = 1; c < num_ctas_per_head; ++c) {
    uint64_t d = std::max(cuts[c], cuts[c - 1]);
    if (d < total_work) {
      const uint32_t r = find_row(d);
      const uint64_t w_beg = work_indptr[r];
      const uint64_t pages_r = static_cast<uint64_t>(kv_indptr[r + 1] - kv_indptr[r]);
      const uint64_t w_end = w_beg + pages_r;
      if (d > w_beg && d < w_end) {
        const uint64_t left = d - w_beg;
        const uint64_t right = w_end - d;
        if (pages_r < min_split_pages || std::min(left, right) < min_piece_pages) {
          uint64_t snapped = (left <= right) ? w_beg : w_end;
          d = std::max(snapped, cuts[c - 1]);
        }
      }
    }
    cuts[c] = d;
  }
  cuts[num_ctas_per_head] = total_work;

  struct Seg {
    uint32_t p0, p1;
  };
  std::vector<std::vector<Seg>> row_segs(R);
  for (uint32_t c = 0; c < num_ctas_per_head; ++c) {
    const uint64_t d0 = cuts[c];
    const uint64_t d1 = cuts[c + 1];
    if (d0 >= d1) continue;
    const uint32_t r0 = find_row(d0);
    const uint32_t r1 = find_row(d1 - 1);
    for (uint32_t r = r0; r <= r1; ++r) {
      const uint64_t w_beg = work_indptr[r];
      const uint64_t pages_r = static_cast<uint64_t>(kv_indptr[r + 1] - kv_indptr[r]);
      const uint64_t w_end = w_beg + pages_r;
      const uint64_t c0 = std::max(d0, w_beg);
      const uint64_t c1 = std::min(d1, w_end);
      if (c0 < c1) {
        row_segs[r].push_back(
            {static_cast<uint32_t>(c0 - w_beg), static_cast<uint32_t>(c1 - w_beg)});
      }
    }
  }

  tasks_out.clear();
  slot_indptr_out.assign(R + 1, 0);
  int32_t cur_slot = 0;
  for (uint32_t r = 0; r < R; ++r) {
    const uint32_t len = static_cast<uint32_t>(seq_lens[r]);
    const auto& segs = row_segs[r];
    if (segs.size() == 1) {
      tasks_out.push_back({static_cast<int32_t>(r), 0, len, -1});
      slot_indptr_out[r + 1] = cur_slot;
    } else {
      for (const auto& sg : segs) {
        const uint32_t t0 = sg.p0 * page_size;
        const uint32_t t1 = std::min(len, sg.p1 * page_size);
        tasks_out.push_back({static_cast<int32_t>(r), t0, t1, cur_slot++});
      }
      slot_indptr_out[r + 1] = cur_slot;
    }
  }
  total_tmp_slots_out = cur_slot;
}

__device__ __forceinline__ uint32_t BinarySearchRow(
    const int32_t* __restrict__ kv_indptr, uint32_t num_rows, uint64_t w) {
  uint32_t lo = 0, hi = num_rows;
  while (lo + 1 < hi) {
    uint32_t mid = (lo + hi) >> 1;
    uint64_t w_mid =
        static_cast<uint64_t>(mid) + static_cast<uint64_t>(kv_indptr[mid]);
    if (w_mid <= w) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// 3. On-Device GPU Merge-Path Planner Kernel (parallel 512-thread BlockScan)
__global__ void OnDeviceMergePathPlanKernel(
    const int32_t* __restrict__ kv_indptr, uint32_t num_rows, uint32_t page_size,
    uint32_t ctas_per_head, SimtTask* __restrict__ tasks_out,
    int32_t* __restrict__ slot_indptr_out, uint32_t* __restrict__ num_tasks_out) {
  if (blockIdx.x > 0) return;

  constexpr uint32_t kBlockThreads = 512;
  using BlockScan = cub::BlockScan<uint64_t, kBlockThreads>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  const uint32_t tid = threadIdx.x;
  if (tid == 0) {
    slot_indptr_out[0] = 0;
  }
  if (num_rows == 0) {
    if (tid == 0) *num_tasks_out = 0;
    return;
  }

  const uint64_t total_work =
      static_cast<uint64_t>(num_rows) + static_cast<uint64_t>(kv_indptr[num_rows]);

  uint32_t base_task = 0;
  uint32_t base_slot = 0;

  for (uint32_t chunk = 0; chunk < num_rows; chunk += kBlockThreads) {
    const uint32_t r = chunk + tid;
    const bool valid = (r < num_rows);

    uint32_t row_tasks = 0;
    uint32_t row_slots = 0;
    int32_t pages_r = 0;
    uint64_t w_beg = 0;
    uint64_t w_end = 0;
    uint32_t c_first = 0;
    uint32_t c_last = 0;

    if (valid) {
      const int32_t p_start = kv_indptr[r];
      const int32_t p_end = kv_indptr[r + 1];
      pages_r = p_end - p_start;
      if (pages_r > 0) {
        w_beg = static_cast<uint64_t>(r) + static_cast<uint64_t>(p_start);
        w_end = w_beg + static_cast<uint64_t>(pages_r);
        c_first = flashinfer::MergePathDiagCta(w_beg, total_work, ctas_per_head);
        c_last = flashinfer::MergePathDiagCta(w_end - 1, total_work, ctas_per_head);
        if (c_first == c_last) {
          row_tasks = 1U;
          row_slots = 0U;
        } else {
          for (uint32_t c = c_first; c <= c_last; ++c) {
            const uint64_t d0 = (static_cast<uint64_t>(c) * total_work) / ctas_per_head;
            const uint64_t d1 = (static_cast<uint64_t>(c + 1) * total_work) / ctas_per_head;
            const uint32_t p0 = static_cast<uint32_t>(max(d0, w_beg) - w_beg);
            const uint32_t p1 = static_cast<uint32_t>(min(d1, w_end) - w_beg);
            if (p0 < p1) {
              ++row_tasks;
            }
          }
          if (row_tasks > 1U) {
            row_slots = row_tasks;
          }
        }
      }
    }

    const uint64_t packed_in =
        (static_cast<uint64_t>(row_tasks) << 32) | static_cast<uint64_t>(row_slots);
    uint64_t packed_off = 0;
    uint64_t packed_agg = 0;
    BlockScan(temp_storage).ExclusiveSum(packed_in, packed_off, packed_agg);

    if (valid) {
      const uint32_t task_off = base_task + static_cast<uint32_t>(packed_off >> 32);
      const uint32_t slot_off = base_slot + static_cast<uint32_t>(packed_off & 0xFFFFFFFFULL);

      if (pages_r > 0) {
        const uint32_t len_upper = static_cast<uint32_t>(pages_r) * page_size;
        if (row_tasks == 1U) {
          tasks_out[task_off] = {static_cast<int32_t>(r), 0, len_upper, -1};
        } else {
          uint32_t k = 0;
          for (uint32_t c = c_first; c <= c_last; ++c) {
            const uint64_t d0 = (static_cast<uint64_t>(c) * total_work) / ctas_per_head;
            const uint64_t d1 = (static_cast<uint64_t>(c + 1) * total_work) / ctas_per_head;
            const uint32_t p0 = static_cast<uint32_t>(max(d0, w_beg) - w_beg);
            const uint32_t p1 = static_cast<uint32_t>(min(d1, w_end) - w_beg);
            if (p0 < p1) {
              tasks_out[task_off + k] = {static_cast<int32_t>(r), p0 * page_size,
                                         p1 * page_size,
                                         static_cast<int32_t>(slot_off + k)};
              ++k;
            }
          }
        }
      }
      slot_indptr_out[r + 1] = static_cast<int32_t>(slot_off + row_slots);
    }

    base_task += static_cast<uint32_t>(packed_agg >> 32);
    base_slot += static_cast<uint32_t>(packed_agg & 0xFFFFFFFFULL);
    __syncthreads();
  }

  if (tid == 0) {
    *num_tasks_out = base_task;
  }
}

template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM,
          flashinfer::PosEncodingMode POS_MODE, uint32_t NUM_STAGES_SMEM,
          uint32_t TILE_SIZE_PER_BDX, uint32_t VEC_SIZE, uint32_t BDX,
          uint32_t BDY, uint32_t BDZ, typename AttentionVariant, typename Params>
__global__ void UnifiedSimtTaskClampedKernel(
    const __grid_constant__ Params params, const SimtTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks_ptr,
    typename Params::DTypeO* __restrict__ tmp_v, float* __restrict__ tmp_s) {
  const uint32_t task_idx = blockIdx.x;
  const uint32_t kv_head_idx = blockIdx.y;
  if (task_idx >= *num_tasks_ptr) return;

  const SimtTask t = tasks[task_idx];
  if (t.row_idx < 0) return;
  const uint32_t kv_len = params.paged_kv.get_length(t.row_idx);
  const uint32_t tok_end = min(t.tok_end, kv_len);
  if (tok_end <= t.tok_start) return;

  extern __shared__ uint8_t smem[];
  const bool is_split = (t.dst_slot >= 0);
  typename Params::DTypeO* dst_o = is_split ? tmp_v : params.o;
  float* dst_lse = is_split ? tmp_s : params.lse;
  const uint32_t slot = is_split ? static_cast<uint32_t>(t.dst_slot)
                                 : static_cast<uint32_t>(t.row_idx);

  flashinfer::UnifiedSimtSliceDevice<POS_MODE, NUM_STAGES_SMEM,
                                     TILE_SIZE_PER_BDX, VEC_SIZE, BDX, BDY, BDZ,
                                     AttentionVariant, Params>(
      params, smem, static_cast<uint32_t>(t.row_idx), kv_head_idx, t.tok_start,
      tok_end, dst_o, dst_lse, slot, threadIdx.x, threadIdx.y, threadIdx.z);
}

// 4. Fused In-Kernel GPU Merge-Path Kernel (zero D2H, zero o_indptr, <=2 slots/CTA)
template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM,
          flashinfer::PosEncodingMode POS_MODE, uint32_t NUM_STAGES_SMEM,
          uint32_t TILE_SIZE_PER_BDX, uint32_t VEC_SIZE, uint32_t BDX,
          uint32_t BDY, uint32_t BDZ, typename AttentionVariant, typename Params>
__global__ void InKernelMergePathDecodeKernel(
    const __grid_constant__ Params params,
    typename Params::DTypeO* __restrict__ boundary_v,
    float* __restrict__ boundary_s) {
  const uint32_t cta_c = blockIdx.x;
  const uint32_t kv_head_idx = blockIdx.y;
  const uint32_t ctas_per_head = gridDim.x;
  const auto paged_kv = params.paged_kv;
  const uint32_t R = paged_kv.batch_size;
  if (R == 0) return;

  const uint64_t total_work =
      static_cast<uint64_t>(R) + static_cast<uint64_t>(paged_kv.indptr[R]);
  const uint64_t d0 = (static_cast<uint64_t>(cta_c) * total_work) / ctas_per_head;
  const uint64_t d1 = (static_cast<uint64_t>(cta_c + 1) * total_work) / ctas_per_head;
  if (d0 >= d1) return;

  const uint32_t r0 = BinarySearchRow(paged_kv.indptr, R, d0);
  const uint32_t r1 = BinarySearchRow(paged_kv.indptr, R, d1 - 1);
  const uint32_t page_size = static_cast<uint32_t>(paged_kv.page_size);

  extern __shared__ uint8_t smem[];

  for (uint32_t r = r0; r <= r1; ++r) {
    const int32_t ind_beg = paged_kv.indptr[r];
    const int32_t ind_end = paged_kv.indptr[r + 1];
    const uint64_t pages_r = static_cast<uint64_t>(ind_end - ind_beg);
    if (pages_r == 0) continue;

    const uint64_t w_beg = static_cast<uint64_t>(r) + static_cast<uint64_t>(ind_beg);
    const uint64_t w_end = w_beg + pages_r;
    const uint64_t c0 = max(d0, w_beg);
    const uint64_t c1 = min(d1, w_end);
    if (c0 >= c1) continue;

    const uint32_t p0 = static_cast<uint32_t>(c0 - w_beg);
    const uint32_t p1 = static_cast<uint32_t>(c1 - w_beg);
    const uint32_t kv_len = paged_kv.get_length(r);
    const uint32_t tok_start = p0 * page_size;
    const uint32_t tok_end = min(p1 * page_size, kv_len);
    if (tok_end <= tok_start) continue;

    const bool is_entry_split = (p0 > 0);
    const bool is_exit_split = (p1 < pages_r);
    const bool is_split = is_entry_split || is_exit_split;

    if (!is_split) {
      flashinfer::UnifiedSimtSliceDevice<
          POS_MODE, NUM_STAGES_SMEM, TILE_SIZE_PER_BDX, VEC_SIZE, BDX, BDY,
          BDZ, AttentionVariant, Params>(
          params, smem, r, kv_head_idx, tok_start, tok_end, params.o, nullptr,
          r, threadIdx.x, threadIdx.y, threadIdx.z);
    } else {
      const uint32_t slot =
          2U * (kv_head_idx * ctas_per_head + cta_c) + (is_entry_split ? 0U : 1U);
      flashinfer::UnifiedSimtSliceDevice<
          POS_MODE, NUM_STAGES_SMEM, TILE_SIZE_PER_BDX, VEC_SIZE, BDX, BDY,
          BDZ, AttentionVariant, Params>(
          params, smem, r, kv_head_idx, tok_start, tok_end, boundary_v,
          boundary_s, slot, threadIdx.x, threadIdx.y, threadIdx.z);
    }
    __syncthreads();
  }
}

// 5. Sort + LPT (SELL-C-sigma -> Decode, C = 4 warps/CTA, global 1D atomicAdd LPT)
inline void BuildSortLptPermutation(const std::vector<int32_t>& seq_lens,
                                    uint32_t sigma,
                                    std::vector<int32_t>& perm_out) {
  const uint32_t R = static_cast<uint32_t>(seq_lens.size());
  perm_out.resize(R);
  for (uint32_t i = 0; i < R; ++i) perm_out[i] = static_cast<int32_t>(i);

  for (uint32_t w_start = 0; w_start < R; w_start += sigma) {
    uint32_t w_end = std::min(R, w_start + sigma);
    std::stable_sort(perm_out.begin() + w_start, perm_out.begin() + w_end,
                     [&](int32_t a, int32_t b) { return seq_lens[a] > seq_lens[b]; });
  }
}

template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM>
__global__ void SortLptWarpDecodeKernel(
    const __grid_constant__ flashinfer::BatchDecodeParams<half, half, half, int32_t> params,
    const int32_t* __restrict__ perm, uint32_t num_slices,
    uint32_t* __restrict__ slice_counter) {
  constexpr uint32_t kWarpThreads = 32;
  constexpr uint32_t kVecSize = HEAD_DIM / kWarpThreads;
  const uint32_t lane = threadIdx.x;
  const uint32_t warp_in_cta = threadIdx.y;
  const uint32_t R = params.paged_kv.batch_size;
  const uint32_t H_kv = params.num_qo_heads / GROUP_SIZE;
  const uint32_t total_work = num_slices * H_kv;
  const uint32_t page_size = static_cast<uint32_t>(params.paged_kv.page_size);
  const float sm_scale_log2 = params.sm_scale * flashinfer::math::log2e;

  __shared__ uint32_t s_work_idx;

  while (true) {
    if (lane == 0 && warp_in_cta == 0) {
      s_work_idx = atomicAdd(slice_counter, 1U);
    }
    __syncthreads();
    const uint32_t work_id = s_work_idx;
    if (work_id >= total_work) break;

    const uint32_t slice = work_id / H_kv;
    const uint32_t kv_head_idx = work_id % H_kv;
    const uint32_t sorted_idx = slice * 4U + warp_in_cta;

    if (sorted_idx < R) {
      const uint32_t r = static_cast<uint32_t>(perm[sorted_idx]);
      const uint32_t kv_len = params.paged_kv.get_length(r);
      const int32_t p_begin = params.paged_kv.indptr[r];

      for (uint32_t g_off = 0; g_off < GROUP_SIZE; ++g_off) {
        const uint32_t qo_head_idx = kv_head_idx * GROUP_SIZE + g_off;
        flashinfer::vec_t<float, kVecSize> q_vec;
        q_vec.cast_load(params.q + static_cast<size_t>(r) * params.q_stride_n +
                        static_cast<size_t>(qo_head_idx) * params.q_stride_h +
                        lane * kVecSize);

        flashinfer::state_t<kVecSize> st;
        constexpr uint32_t kTile = 4;
        uint32_t t = 0;
        for (; t + kTile <= kv_len; t += kTile) {
          flashinfer::vec_t<float, kVecSize> k_vecs[kTile];
          flashinfer::vec_t<float, kVecSize> v_vecs[kTile];
#pragma unroll
          for (uint32_t u = 0; u < kTile; ++u) {
            const uint32_t tok = t + u;
            const uint32_t p_rel = tok / page_size;
            const uint32_t tok_in_page = tok % page_size;
            const int32_t phys_page = params.paged_kv.indices[p_begin + p_rel];
            const size_t kv_off =
                static_cast<size_t>(phys_page) * params.paged_kv.stride_page +
                static_cast<size_t>(kv_head_idx) * params.paged_kv.stride_h +
                static_cast<size_t>(tok_in_page) * params.paged_kv.stride_n +
                lane * kVecSize;
            k_vecs[u].cast_load(params.paged_kv.k_data + kv_off);
            v_vecs[u].cast_load(params.paged_kv.v_data + kv_off);
          }
#pragma unroll
          for (uint32_t u = 0; u < kTile; ++u) {
            float logit = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kVecSize; ++i) {
              logit += q_vec[i] * k_vecs[u][i];
            }
#pragma unroll
            for (uint32_t off = 16; off > 0; off >>= 1) {
              logit += flashinfer::math::shfl_xor_sync(logit, off);
            }
            logit *= sm_scale_log2;

            const float m_prev = st.m;
            st.m = max(st.m, logit);
            const float o_scale = flashinfer::math::ptx_exp2(m_prev - st.m);
            const float p = flashinfer::math::ptx_exp2(logit - st.m);
            st.d = st.d * o_scale + p;
#pragma unroll
            for (uint32_t i = 0; i < kVecSize; ++i) {
              st.o[i] = st.o[i] * o_scale + p * v_vecs[u][i];
            }
          }
        }
        for (; t < kv_len; ++t) {
          const uint32_t p_rel = t / page_size;
          const uint32_t tok_in_page = t % page_size;
          const int32_t phys_page = params.paged_kv.indices[p_begin + p_rel];
          const size_t kv_off =
              static_cast<size_t>(phys_page) * params.paged_kv.stride_page +
              static_cast<size_t>(kv_head_idx) * params.paged_kv.stride_h +
              static_cast<size_t>(tok_in_page) * params.paged_kv.stride_n +
              lane * kVecSize;

          flashinfer::vec_t<float, kVecSize> k_vec, v_vec;
          k_vec.cast_load(params.paged_kv.k_data + kv_off);
          v_vec.cast_load(params.paged_kv.v_data + kv_off);

          float logit = 0.0f;
#pragma unroll
          for (uint32_t i = 0; i < kVecSize; ++i) {
            logit += q_vec[i] * k_vec[i];
          }
#pragma unroll
          for (uint32_t off = 16; off > 0; off >>= 1) {
            logit += flashinfer::math::shfl_xor_sync(logit, off);
          }
          logit *= sm_scale_log2;

          const float m_prev = st.m;
          st.m = max(st.m, logit);
          const float o_scale = flashinfer::math::ptx_exp2(m_prev - st.m);
          const float p = flashinfer::math::ptx_exp2(logit - st.m);
          st.d = st.d * o_scale + p;
#pragma unroll
          for (uint32_t i = 0; i < kVecSize; ++i) {
            st.o[i] = st.o[i] * o_scale + p * v_vec[i];
          }
        }

        st.normalize();
        st.o.cast_store(params.o +
                        (static_cast<size_t>(r) * params.num_qo_heads +
                         qo_head_idx) *
                            HEAD_DIM +
                        lane * kVecSize);
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Milestone 2.3 Tier 2 Supporting Baselines
// ============================================================================

// 6. CTA-per-Row (CSR-Vector equivalent: 1 CTA per (row, kv_head), no split)
template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM,
          flashinfer::PosEncodingMode POS_MODE, uint32_t NUM_STAGES_SMEM,
          uint32_t TILE_SIZE_PER_BDX, uint32_t VEC_SIZE, uint32_t BDX,
          uint32_t BDY, uint32_t BDZ, typename AttentionVariant, typename Params>
__global__ void CtaPerRowDecodeKernel(
    const __grid_constant__ Params params) {
  const uint32_t r = blockIdx.x;
  const uint32_t kv_head_idx = blockIdx.y;
  if (r >= params.paged_kv.batch_size) return;

  const uint32_t kv_len = params.paged_kv.get_length(r);
  if (kv_len == 0) return;

  extern __shared__ uint8_t smem[];
  flashinfer::UnifiedSimtSliceDevice<
      POS_MODE, NUM_STAGES_SMEM, TILE_SIZE_PER_BDX, VEC_SIZE, BDX, BDY, BDZ,
      AttentionVariant, Params>(
      params, smem, r, kv_head_idx, 0U, kv_len, params.o, nullptr, r,
      threadIdx.x, threadIdx.y, threadIdx.z);
}

// 7. Warp-per-Row (CSR-Scalar equivalent: unsorted C = 4 warps/CTA, kTile = 4)
template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM>
__global__ void WarpPerRowDecodeKernel(
    const __grid_constant__ flashinfer::BatchDecodeParams<half, half, half, int32_t> params) {
  constexpr uint32_t kWarpThreads = 32;
  constexpr uint32_t kVecSize = HEAD_DIM / kWarpThreads;
  const uint32_t lane = threadIdx.x;
  const uint32_t warp_in_cta = threadIdx.y;
  const uint32_t r = blockIdx.x * 4U + warp_in_cta;
  const uint32_t kv_head_idx = blockIdx.y;
  const uint32_t R = params.paged_kv.batch_size;
  if (r >= R) return;

  const uint32_t page_size = static_cast<uint32_t>(params.paged_kv.page_size);
  const float sm_scale_log2 = params.sm_scale * flashinfer::math::log2e;
  const uint32_t kv_len = params.paged_kv.get_length(r);
  const int32_t p_begin = params.paged_kv.indptr[r];

  for (uint32_t g_off = 0; g_off < GROUP_SIZE; ++g_off) {
    const uint32_t qo_head_idx = kv_head_idx * GROUP_SIZE + g_off;
    flashinfer::vec_t<float, kVecSize> q_vec;
    q_vec.cast_load(params.q + static_cast<size_t>(r) * params.q_stride_n +
                    static_cast<size_t>(qo_head_idx) * params.q_stride_h +
                    lane * kVecSize);

    flashinfer::state_t<kVecSize> st;
    constexpr uint32_t kTile = 4;
    uint32_t t = 0;
    for (; t + kTile <= kv_len; t += kTile) {
      flashinfer::vec_t<float, kVecSize> k_vecs[kTile];
      flashinfer::vec_t<float, kVecSize> v_vecs[kTile];
#pragma unroll
      for (uint32_t u = 0; u < kTile; ++u) {
        const uint32_t tok = t + u;
        const uint32_t p_rel = tok / page_size;
        const uint32_t tok_in_page = tok % page_size;
        const int32_t phys_page = params.paged_kv.indices[p_begin + p_rel];
        const size_t kv_off =
            static_cast<size_t>(phys_page) * params.paged_kv.stride_page +
            static_cast<size_t>(kv_head_idx) * params.paged_kv.stride_h +
            static_cast<size_t>(tok_in_page) * params.paged_kv.stride_n +
            lane * kVecSize;
        k_vecs[u].cast_load(params.paged_kv.k_data + kv_off);
        v_vecs[u].cast_load(params.paged_kv.v_data + kv_off);
      }
#pragma unroll
      for (uint32_t u = 0; u < kTile; ++u) {
        float logit = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kVecSize; ++i) {
          logit += q_vec[i] * k_vecs[u][i];
        }
#pragma unroll
        for (uint32_t off = 16; off > 0; off >>= 1) {
          logit += flashinfer::math::shfl_xor_sync(logit, off);
        }
        logit *= sm_scale_log2;

        const float m_prev = st.m;
        st.m = max(st.m, logit);
        const float o_scale = flashinfer::math::ptx_exp2(m_prev - st.m);
        const float p = flashinfer::math::ptx_exp2(logit - st.m);
        st.d = st.d * o_scale + p;
#pragma unroll
        for (uint32_t i = 0; i < kVecSize; ++i) {
          st.o[i] = st.o[i] * o_scale + p * v_vecs[u][i];
        }
      }
    }
    for (; t < kv_len; ++t) {
      const uint32_t p_rel = t / page_size;
      const uint32_t tok_in_page = t % page_size;
      const int32_t phys_page = params.paged_kv.indices[p_begin + p_rel];
      const size_t kv_off =
          static_cast<size_t>(phys_page) * params.paged_kv.stride_page +
          static_cast<size_t>(kv_head_idx) * params.paged_kv.stride_h +
          static_cast<size_t>(tok_in_page) * params.paged_kv.stride_n +
          lane * kVecSize;

      flashinfer::vec_t<float, kVecSize> k_vec, v_vec;
      k_vec.cast_load(params.paged_kv.k_data + kv_off);
      v_vec.cast_load(params.paged_kv.v_data + kv_off);

      float logit = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kVecSize; ++i) {
        logit += q_vec[i] * k_vec[i];
      }
#pragma unroll
      for (uint32_t off = 16; off > 0; off >>= 1) {
        logit += flashinfer::math::shfl_xor_sync(logit, off);
      }
      logit *= sm_scale_log2;

      const float m_prev = st.m;
      st.m = max(st.m, logit);
      const float o_scale = flashinfer::math::ptx_exp2(m_prev - st.m);
      const float p = flashinfer::math::ptx_exp2(logit - st.m);
      st.d = st.d * o_scale + p;
#pragma unroll
      for (uint32_t i = 0; i < kVecSize; ++i) {
        st.o[i] = st.o[i] * o_scale + p * v_vec[i];
      }
    }

    st.normalize();
    st.o.cast_store(params.o +
                    (static_cast<size_t>(r) * params.num_qo_heads +
                     qo_head_idx) *
                        HEAD_DIM +
                    lane * kVecSize);
  }
}

// 8. Paged-table ELL (dense [R, max_pages] page table + context_lens early exit)
template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM,
          flashinfer::PosEncodingMode POS_MODE, uint32_t NUM_STAGES_SMEM,
          uint32_t TILE_SIZE_PER_BDX, uint32_t VEC_SIZE, uint32_t BDX,
          uint32_t BDY, uint32_t BDZ, typename AttentionVariant, typename Params>
__global__ void PagedEllDecodeKernel(
    const __grid_constant__ Params params,
    const int32_t* __restrict__ context_lens) {
  const uint32_t r = blockIdx.x;
  const uint32_t kv_head_idx = blockIdx.y;
  if (r >= params.paged_kv.batch_size) return;

  const uint32_t kv_len = static_cast<uint32_t>(context_lens[r]);
  if (kv_len == 0) return;

  extern __shared__ uint8_t smem[];
  flashinfer::UnifiedSimtSliceDevice<
      POS_MODE, NUM_STAGES_SMEM, TILE_SIZE_PER_BDX, VEC_SIZE, BDX, BDY, BDZ,
      AttentionVariant, Params>(
      params, smem, r, kv_head_idx, 0U, kv_len, params.o, nullptr, r,
      threadIdx.x, threadIdx.y, threadIdx.z);
}

// 9. Fixed-Grid Split-K (SGLang / SparseEngine 3D grid (R, H_kv, MAX_KV_SPLITS))
template <uint32_t MAX_KV_SPLITS, uint32_t GROUP_SIZE, uint32_t HEAD_DIM,
          flashinfer::PosEncodingMode POS_MODE, uint32_t NUM_STAGES_SMEM,
          uint32_t TILE_SIZE_PER_BDX, uint32_t VEC_SIZE, uint32_t BDX,
          uint32_t BDY, uint32_t BDZ, typename AttentionVariant, typename Params>
__global__ void FixedGridSplitKDecodeKernel(
    const __grid_constant__ Params params,
    typename Params::DTypeO* __restrict__ tmp_v,
    float* __restrict__ tmp_s) {
  const uint32_t r = blockIdx.x;
  const uint32_t kv_head_idx = blockIdx.y;
  const uint32_t split_idx = blockIdx.z;
  const auto paged_kv = params.paged_kv;
  if (r >= paged_kv.batch_size) return;

  const uint32_t kv_len = paged_kv.get_length(r);
  const uint32_t num_pages =
      static_cast<uint32_t>(paged_kv.indptr[r + 1] - paged_kv.indptr[r]);
  if (num_pages == 0 || kv_len == 0) return;

  uint32_t active_splits = min(MAX_KV_SPLITS, max(1U, (kv_len + 255U) / 256U));
  const uint32_t pages_per_split = (num_pages + active_splits - 1U) / active_splits;
  active_splits = (num_pages + pages_per_split - 1U) / pages_per_split;
  if (split_idx >= active_splits) return;

  const uint32_t page_size = static_cast<uint32_t>(paged_kv.page_size);
  const uint32_t p0 = split_idx * pages_per_split;
  const uint32_t p1 = min(num_pages, (split_idx + 1U) * pages_per_split);
  const uint32_t tok_start = p0 * page_size;
  const uint32_t tok_end = min(kv_len, p1 * page_size);
  if (tok_end <= tok_start) return;

  extern __shared__ uint8_t smem[];
  if (active_splits == 1U) {
    flashinfer::UnifiedSimtSliceDevice<
        POS_MODE, NUM_STAGES_SMEM, TILE_SIZE_PER_BDX, VEC_SIZE, BDX, BDY, BDZ,
        AttentionVariant, Params>(
        params, smem, r, kv_head_idx, tok_start, tok_end, params.o, nullptr, r,
        threadIdx.x, threadIdx.y, threadIdx.z);
  } else {
    const uint32_t slot = r * MAX_KV_SPLITS + split_idx;
    flashinfer::UnifiedSimtSliceDevice<
        POS_MODE, NUM_STAGES_SMEM, TILE_SIZE_PER_BDX, VEC_SIZE, BDX, BDY, BDZ,
        AttentionVariant, Params>(
        params, smem, r, kv_head_idx, tok_start, tok_end, tmp_v, tmp_s, slot,
        threadIdx.x, threadIdx.y, threadIdx.z);
  }
}

template <uint32_t MAX_KV_SPLITS, uint32_t VEC_SIZE, uint32_t BDX,
          typename DTypeIn, typename DTypeO>
__global__ void FixedGridMergeKernel(
    const DTypeIn* __restrict__ tmp_v, const float* __restrict__ tmp_s,
    const int32_t* __restrict__ kv_indptr,
    const int32_t* __restrict__ kv_last_page_len, uint32_t page_size,
    DTypeO* __restrict__ out_o, uint32_t num_rows, uint32_t num_qo_heads) {
  const uint32_t head_dim = BDX * VEC_SIZE;
  const uint32_t tx = threadIdx.x;
  const uint32_t idx = blockIdx.x;
  if (idx >= num_rows * num_qo_heads) return;

  const uint32_t r = idx / num_qo_heads;
  const uint32_t h = idx % num_qo_heads;
  const uint32_t num_pages =
      static_cast<uint32_t>(kv_indptr[r + 1] - kv_indptr[r]);
  if (num_pages == 0) return;

  const uint32_t kv_len =
      (num_pages - 1U) * page_size + static_cast<uint32_t>(kv_last_page_len[r]);
  uint32_t active_splits = min(MAX_KV_SPLITS, max(1U, (kv_len + 255U) / 256U));
  const uint32_t pages_per_split = (num_pages + active_splits - 1U) / active_splits;
  active_splits = (num_pages + pages_per_split - 1U) / pages_per_split;
  if (active_splits <= 1U) return;

  flashinfer::state_t<VEC_SIZE> st;
  for (uint32_t s = 0; s < active_splits; ++s) {
    const uint32_t slot = r * MAX_KV_SPLITS + s;
    flashinfer::vec_t<float, VEC_SIZE> v;
    v.cast_load(tmp_v +
                (static_cast<size_t>(slot) * num_qo_heads + h) * head_dim +
                tx * VEC_SIZE);
    const float lse = tmp_s[static_cast<size_t>(slot) * num_qo_heads + h];
    st.merge(v, lse, 1.0f);
  }
  st.normalize();
  st.o.cast_store(out_o +
                  (static_cast<size_t>(r) * num_qo_heads + h) * head_dim +
                  tx * VEC_SIZE);
}

}  // namespace kv_sched