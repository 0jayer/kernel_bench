#pragma once

#include "check.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace spmv {

// Task 2.1: CSR Scalar (one thread per row)
template <typename IndexT, typename ValueT>
__global__ void csr_scalar_kernel(
    IndexT nrows,
    const IndexT* __restrict__ row_ptr,
    const IndexT* __restrict__ col_ind,
    const ValueT* __restrict__ values,
    const ValueT* __restrict__ x,
    ValueT* __restrict__ y) {
  const IndexT row = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= nrows) return;

  const IndexT start = row_ptr[row];
  const IndexT end   = row_ptr[row + 1];

  ValueT sum = static_cast<ValueT>(0);
  for (IndexT k = start; k < end; ++k) {
    sum += values[k] * __ldg(&x[col_ind[k]]);
  }
  y[row] = sum;
}

inline void launch_csr_scalar(
    int32_t nrows,
    const int32_t* d_row_ptr,
    const int32_t* d_col_ind,
    const double* d_values,
    const double* d_x,
    double* d_y,
    cudaStream_t stream = nullptr) {
  if (nrows <= 0) return;
  constexpr int kBlockSize = 256;
  const int grid_size = (nrows + kBlockSize - 1) / kBlockSize;
  csr_scalar_kernel<int32_t, double><<<grid_size, kBlockSize, 0, stream>>>(
      nrows, d_row_ptr, d_col_ind, d_values, d_x, d_y);
  CUDA_CHECK_LAST();
}

} // namespace spmv