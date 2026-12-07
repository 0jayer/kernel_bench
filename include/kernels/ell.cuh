#pragma once

#include "check.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace spmv {

struct EllMatrixHost {
  int32_t nrows = 0;
  int32_t ncols = 0;
  int32_t nnz = 0;
  int32_t max_row_nnz = 0;
  int32_t stride = 0; // column-major stride (= nrows)
  std::vector<int32_t> col_ind;
  std::vector<double> values;
};

inline bool ell_required_bytes(int32_t nrows, int32_t max_row_nnz, std::size_t& out_bytes) {
  if (nrows <= 0 || max_row_nnz <= 0) {
    out_bytes = 0;
    return true;
  }
  const std::size_t r = static_cast<std::size_t>(nrows);
  const std::size_t k = static_cast<std::size_t>(max_row_nnz);
  constexpr std::size_t kBytesPerSlot = sizeof(int32_t) + sizeof(double);
  if (k > std::numeric_limits<std::size_t>::max() / r) return false;
  const std::size_t slots = r * k;
  if (slots > std::numeric_limits<std::size_t>::max() / kBytesPerSlot) return false;
  out_bytes = slots * kBytesPerSlot;
  return true;
}

inline bool ell_fits_in_vram(
    int32_t nrows,
    int32_t max_row_nnz,
    std::size_t& out_required_bytes,
    std::size_t& out_free_bytes,
    std::size_t safety_margin_bytes = 256ULL * 1024ULL * 1024ULL) {
  std::size_t total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&out_free_bytes, &total_bytes));

  if (!ell_required_bytes(nrows, max_row_nnz, out_required_bytes)) {
    out_required_bytes = std::numeric_limits<std::size_t>::max();
    return false;
  }
  if (out_free_bytes <= safety_margin_bytes) return false;
  return out_required_bytes <= (out_free_bytes - safety_margin_bytes);
}

inline EllMatrixHost csr_to_ell(
    int32_t nrows,
    int32_t ncols,
    int32_t nnz,
    int32_t max_row_nnz,
    const std::vector<int32_t>& row_ptr,
    const std::vector<int32_t>& col_ind,
    const std::vector<double>& values) {
  EllMatrixHost E;
  E.nrows = nrows;
  E.ncols = ncols;
  E.nnz = nnz;
  E.max_row_nnz = max_row_nnz;
  E.stride = nrows;

  const std::size_t total_slots =
      static_cast<std::size_t>(E.stride) * static_cast<std::size_t>(E.max_row_nnz);
  E.col_ind.assign(total_slots, -1);
  E.values.assign(total_slots, 0.0);

  for (int32_t i = 0; i < nrows; ++i) {
    const int32_t start = row_ptr[i];
    const int32_t end = row_ptr[i + 1];
    for (int32_t k = 0; k < (end - start); ++k) {
      const std::size_t dst =
          static_cast<std::size_t>(k) * static_cast<std::size_t>(E.stride) +
          static_cast<std::size_t>(i);
      E.col_ind[dst] = col_ind[start + k];
      E.values[dst]  = values[start + k];
    }
  }
  return E;
}

// Task 2.3: ELLPACK (column-major, one thread per row, early-exit on -1 sentinel)
template <typename IndexT, typename ValueT>
__global__ void ell_kernel(
    IndexT nrows,
    IndexT max_row_nnz,
    IndexT stride,
    const IndexT* __restrict__ ell_col_ind,
    const ValueT* __restrict__ ell_values,
    const ValueT* __restrict__ x,
    ValueT* __restrict__ y) {
  const IndexT row = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= nrows) return;

  ValueT sum = static_cast<ValueT>(0);
  const std::size_t s = static_cast<std::size_t>(stride);
  std::size_t idx = static_cast<std::size_t>(row);

  for (IndexT k = 0; k < max_row_nnz; ++k, idx += s) {
    const IndexT col = ell_col_ind[idx];
    if (col < 0) break;
    sum += ell_values[idx] * __ldg(&x[col]);
  }
  y[row] = sum;
}

inline void launch_ell(
    int32_t nrows,
    int32_t max_row_nnz,
    int32_t stride,
    const int32_t* d_ell_col_ind,
    const double* d_ell_values,
    const double* d_x,
    double* d_y,
    cudaStream_t stream = nullptr) {
  if (nrows <= 0) return;
  constexpr int kBlockSize = 256;
  const int grid_size = (nrows + kBlockSize - 1) / kBlockSize;
  ell_kernel<int32_t, double><<<grid_size, kBlockSize, 0, stream>>>(
      nrows, max_row_nnz, stride, d_ell_col_ind, d_ell_values, d_x, d_y);
  CUDA_CHECK_LAST();
}

} // namespace spmv