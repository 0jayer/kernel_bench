#pragma once

#include "check.cuh"

#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace spmv {

struct SellCSigmaHost {
  int32_t nrows = 0;
  int32_t ncols = 0;
  int32_t nnz = 0;
  int32_t C = 32;
  int32_t sigma = 4096;
  int32_t nslices = 0;
  int64_t total_slots = 0;
  std::vector<int32_t> perm;       // permuted row p -> original row perm[p]
  std::vector<int64_t> slice_ptr;  // size nslices + 1
  std::vector<int32_t> col_ind;    // size total_slots (-1 sentinel)
  std::vector<double>  values;     // size total_slots
};

inline SellCSigmaHost csr_to_sell_c_sigma(
    int32_t nrows,
    int32_t ncols,
    int32_t nnz,
    const std::vector<int32_t>& row_ptr,
    const std::vector<int32_t>& col_ind,
    const std::vector<double>& values,
    int32_t C = 32,
    int32_t sigma = 4096) {
  SellCSigmaHost S;
  S.nrows = nrows;
  S.ncols = ncols;
  S.nnz = nnz;
  S.C = C;
  S.sigma = sigma;
  S.nslices = (nrows + C - 1) / C;

  // 1) Windowed descending sort via composite key: (window_id, ~row_len)
  S.perm.resize(static_cast<std::size_t>(nrows));
  std::vector<std::uint64_t> sort_keys(static_cast<std::size_t>(nrows));
  for (int32_t i = 0; i < nrows; ++i) {
    S.perm[i] = i;
    const std::uint32_t len = static_cast<std::uint32_t>(row_ptr[i + 1] - row_ptr[i]);
    const std::uint64_t win = static_cast<std::uint64_t>(i / sigma);
    const std::uint64_t inv_len = static_cast<std::uint64_t>(0xFFFFFFFFu - len);
    sort_keys[i] = (win << 32) | inv_len;
  }
  thrust::stable_sort_by_key(thrust::host, sort_keys.begin(), sort_keys.end(), S.perm.begin());

  // 2) Compute slice slot counts and exclusive prefix sum -> slice_ptr
  std::vector<int64_t> slice_slots(static_cast<std::size_t>(S.nslices) + 1, 0);
  for (int32_t s = 0; s < S.nslices; ++s) {
    const int32_t p_begin = s * C;
    const int32_t p_end = std::min(p_begin + C, nrows);
    int32_t max_len = 0;
    for (int32_t p = p_begin; p < p_end; ++p) {
      const int32_t orig = S.perm[p];
      max_len = std::max(max_len, row_ptr[orig + 1] - row_ptr[orig]);
    }
    slice_slots[s] = static_cast<int64_t>(max_len) * C;
  }

  S.slice_ptr.resize(static_cast<std::size_t>(S.nslices) + 1, 0);
  thrust::exclusive_scan(
      thrust::host, slice_slots.begin(), slice_slots.end(), S.slice_ptr.begin(), int64_t{0});
  S.total_slots = S.slice_ptr[S.nslices];

  // 3) Pack entries column-major within each C-row slice
  S.col_ind.assign(static_cast<std::size_t>(S.total_slots), -1);
  S.values.assign(static_cast<std::size_t>(S.total_slots), 0.0);

  for (int32_t s = 0; s < S.nslices; ++s) {
    const int64_t base = S.slice_ptr[s];
    const int32_t p_begin = s * C;
    const int32_t p_end = std::min(p_begin + C, nrows);

    for (int32_t p = p_begin; p < p_end; ++p) {
      const int32_t lane = p - p_begin;
      const int32_t orig = S.perm[p];
      const int32_t r_start = row_ptr[orig];
      const int32_t r_len = row_ptr[orig + 1] - r_start;

      for (int32_t k = 0; k < r_len; ++k) {
        const int64_t dst = base + static_cast<int64_t>(k) * C + lane;
        S.col_ind[dst] = col_ind[r_start + k];
        S.values[dst]  = values[r_start + k];
      }
    }
  }
  return S;
}

// Task 2.4: SELL-C-sigma (C = 32, one thread per permuted row, one warp per slice)
template <typename IndexT, typename ValueT>
__global__ void sell_c_sigma_kernel(
    IndexT nrows,
    const IndexT* __restrict__ perm,
    const int64_t* __restrict__ slice_ptr,
    const IndexT* __restrict__ sell_col_ind,
    const ValueT* __restrict__ sell_values,
    const ValueT* __restrict__ x,
    ValueT* __restrict__ y) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const IndexT p = static_cast<IndexT>(tid);
  if (p >= nrows) return;

  const IndexT slice = p >> 5; // p / 32
  const int lane = static_cast<int>(threadIdx.x & 31);

  const int64_t slice_start = slice_ptr[slice];
  const int64_t slice_end   = slice_ptr[slice + 1];
  const IndexT  width       = static_cast<IndexT>((slice_end - slice_start) >> 5);

  ValueT sum = static_cast<ValueT>(0);
  int64_t idx = slice_start + lane;

  for (IndexT k = 0; k < width; ++k, idx += 32) {
    const IndexT col = sell_col_ind[idx];
    if (col < 0) break;
    sum += sell_values[idx] * __ldg(&x[col]);
  }

  y[perm[p]] = sum;
}

inline void launch_sell_c_sigma(
    int32_t nrows,
    const int32_t* d_perm,
    const int64_t* d_slice_ptr,
    const int32_t* d_sell_col_ind,
    const double* d_sell_values,
    const double* d_x,
    double* d_y,
    cudaStream_t stream = nullptr) {
  if (nrows <= 0) return;
  constexpr int kBlockSize = 256; // 8 slices of C=32 per block
  const int grid_size = (nrows + kBlockSize - 1) / kBlockSize;
  sell_c_sigma_kernel<int32_t, double><<<grid_size, kBlockSize, 0, stream>>>(
      nrows, d_perm, d_slice_ptr, d_sell_col_ind, d_sell_values, d_x, d_y);
  CUDA_CHECK_LAST();
}

} // namespace spmv