#pragma once

#include "check.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <cstdint>

namespace spmv {

namespace detail {

struct RowCarry {
  int32_t row;
  double val;
};

struct RowCarryOp {
  __device__ __forceinline__ RowCarry operator()(const RowCarry& a, const RowCarry& b) const {
    if (b.row < 0) return a;
    if (a.row < 0) return b;
    return (a.row == b.row) ? RowCarry{b.row, a.val + b.val} : b;
  }
};

// Global 2D merge-path binary search on (row_end[0..nrows-1], [0..nnz-1])
__device__ __forceinline__ void merge_path_global(
    int64_t diag,
    int32_t nrows,
    int32_t nnz,
    const int32_t* __restrict__ row_ptr,
    int32_t& out_a,
    int32_t& out_b) {
  int32_t a_min = static_cast<int32_t>(max(int64_t{0}, diag - static_cast<int64_t>(nnz)));
  int32_t a_max = static_cast<int32_t>(min(diag, static_cast<int64_t>(nrows)));

  while (a_min < a_max) {
    const int32_t a_mid = (a_min + a_max) >> 1;
    const int64_t b_idx = diag - static_cast<int64_t>(a_mid) - 1;
    if (static_cast<int64_t>(row_ptr[a_mid + 1]) <= b_idx) {
      a_min = a_mid + 1;
    } else {
      a_max = a_mid;
    }
  }
  out_a = a_min;
  out_b = static_cast<int32_t>(diag - static_cast<int64_t>(out_a));
}

// Local 2D merge-path binary search in shared-memory tile
__device__ __forceinline__ void merge_path_local(
    int32_t diag,
    int32_t num_rows,
    int32_t num_nz,
    int32_t tile_b_start,
    const int32_t* __restrict__ s_row_end,
    int32_t& out_a,
    int32_t& out_b) {
  int32_t a_min = max(0, diag - num_nz);
  int32_t a_max = min(diag, num_rows);

  while (a_min < a_max) {
    const int32_t a_mid = (a_min + a_max) >> 1;
    const int32_t b_idx = tile_b_start + (diag - a_mid) - 1;
    if (s_row_end[a_mid] <= b_idx) {
      a_min = a_mid + 1;
    } else {
      a_max = a_mid;
    }
  }
  out_a = a_min;
  out_b = diag - out_a;
}

} // namespace detail

// Task 2.5 (Phase 1): Merge-based CSR SpMV (Merrill & Garland, SC 2016)
template <int kBlockThreads = 128, int kItemsPerThread = 8>
__global__ void merge_csr_kernel(
    int32_t nrows,
    int32_t nnz,
    int32_t num_tiles,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_ind,
    const double*  __restrict__ values,
    const double*  __restrict__ x,
    double*        __restrict__ y,
    int32_t*       __restrict__ carry_row,
    double*        __restrict__ carry_val) {
  constexpr int kTileItems = kBlockThreads * kItemsPerThread;

  const int32_t tile_id = static_cast<int32_t>(blockIdx.x);
  if (tile_id >= num_tiles) return;

  const int64_t total_work = static_cast<int64_t>(nrows) + static_cast<int64_t>(nnz);
  const int64_t tile_diag_start = static_cast<int64_t>(tile_id) * kTileItems;
  const int64_t tile_diag_end = min(tile_diag_start + kTileItems, total_work);
  const int32_t tile_work = static_cast<int32_t>(tile_diag_end - tile_diag_start);

  __shared__ int32_t s_bounds[4]; // tile_a_start, tile_b_start, tile_a_end, tile_b_end
  __shared__ int32_t s_row_end[kTileItems + 1];

  if (threadIdx.x == 0) {
    detail::merge_path_global(tile_diag_start, nrows, nnz, row_ptr, s_bounds[0], s_bounds[1]);
    detail::merge_path_global(tile_diag_end,   nrows, nnz, row_ptr, s_bounds[2], s_bounds[3]);
  }
  __syncthreads();

  const int32_t tile_a_start = s_bounds[0];
  const int32_t tile_b_start = s_bounds[1];
  const int32_t tile_a_end   = s_bounds[2];
  const int32_t tile_b_end   = s_bounds[3];

  const int32_t num_tile_rows = tile_a_end - tile_a_start;
  const int32_t num_tile_nz   = tile_b_end - tile_b_start;

  const int32_t load_count = min(num_tile_rows + 1, nrows - tile_a_start);
  for (int32_t i = threadIdx.x; i < load_count; i += kBlockThreads) {
    s_row_end[i] = row_ptr[tile_a_start + i + 1];
  }
  if (threadIdx.x == 0 && num_tile_rows == (nrows - tile_a_start)) {
    s_row_end[num_tile_rows] = nnz;
  }
  __syncthreads();

  const int32_t t_diag_start = min(static_cast<int32_t>(threadIdx.x) * kItemsPerThread, tile_work);
  const int32_t t_diag_end   = min(t_diag_start + kItemsPerThread, tile_work);

  int32_t a_local = 0;
  int32_t b_local = 0;
  detail::merge_path_local(
      t_diag_start, num_tile_rows, num_tile_nz, tile_b_start, s_row_end, a_local, b_local);

  int32_t row = tile_a_start + a_local;
  int32_t nz  = tile_b_start + b_local;

  double running_sum = 0.0;
  bool has_finished = false;
  int32_t first_row = -1;
  double first_sum = 0.0;

  for (int32_t it = t_diag_start; it < t_diag_end; ++it) {
    if (nz < s_row_end[a_local]) {
      running_sum += values[nz] * __ldg(&x[col_ind[nz]]);
      ++nz;
    } else {
      if (!has_finished) {
        first_row = row;
        first_sum = running_sum;
        has_finished = true;
      } else {
        y[row] = running_sum;
      }
      running_sum = 0.0;
      ++a_local;
      ++row;
    }
  }

  using BlockScanT = cub::BlockScan<detail::RowCarry, kBlockThreads>;
  __shared__ typename BlockScanT::TempStorage scan_storage;

  const detail::RowCarry thread_carry{row, running_sum};
  detail::RowCarry prev_carry;
  detail::RowCarry block_carry;
  BlockScanT(scan_storage).ExclusiveScan(
      thread_carry, prev_carry, detail::RowCarry{-1, 0.0}, detail::RowCarryOp{}, block_carry);

  if (has_finished) {
    if (prev_carry.row == first_row) {
      first_sum += prev_carry.val;
    }
    y[first_row] = first_sum;
  }

  if (threadIdx.x == 0 && tile_id < num_tiles - 1) {
    carry_row[tile_id] = block_carry.row;
    carry_val[tile_id] = block_carry.val;
  }
}

// Task 2.5 (Phase 2): Deterministic, atomic-free fixup over cross-CTA row carries
__global__ void merge_csr_fixup_kernel(
    int32_t num_carries,
    const int32_t* __restrict__ carry_row,
    const double*  __restrict__ carry_val,
    double* __restrict__ y) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_carries) return;

  const int32_t r = carry_row[idx];
  if (r < 0) return;
  if (idx > 0 && carry_row[idx - 1] == r) return;

  double sum = carry_val[idx];
  for (int32_t j = idx + 1; j < num_carries && carry_row[j] == r; ++j) {
    sum += carry_val[j];
  }
  y[r] += sum;
}

inline int32_t merge_csr_num_tiles(int32_t nrows, int32_t nnz) {
  constexpr int64_t kTileItems = 128 * 8;
  const int64_t total_work = static_cast<int64_t>(nrows) + static_cast<int64_t>(nnz);
  if (total_work <= 0) return 0;
  return static_cast<int32_t>((total_work + kTileItems - 1) / kTileItems);
}

inline void launch_merge_csr(
    int32_t nrows,
    int32_t nnz,
    const int32_t* d_row_ptr,
    const int32_t* d_col_ind,
    const double*  d_values,
    const double*  d_x,
    double*        d_y,
    int32_t*       d_carry_row,
    double*        d_carry_val,
    cudaStream_t   stream = nullptr) {
  if (nrows <= 0) return;
  constexpr int kBlockThreads = 128;
  constexpr int kItemsPerThread = 8;
  const int32_t num_tiles = merge_csr_num_tiles(nrows, nnz);

  merge_csr_kernel<kBlockThreads, kItemsPerThread><<<num_tiles, kBlockThreads, 0, stream>>>(
      nrows, nnz, num_tiles, d_row_ptr, d_col_ind, d_values, d_x, d_y, d_carry_row, d_carry_val);
  CUDA_CHECK_LAST();

  const int32_t num_carries = num_tiles - 1;
  if (num_carries > 0) {
    constexpr int kFixupBlock = 256;
    const int fixup_grid = (num_carries + kFixupBlock - 1) / kFixupBlock;
    merge_csr_fixup_kernel<<<fixup_grid, kFixupBlock, 0, stream>>>(
        num_carries, d_carry_row, d_carry_val, d_y);
    CUDA_CHECK_LAST();
  }
}

} // namespace spmv