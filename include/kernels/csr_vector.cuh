#pragma once

#include "check.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace spmv {

// Task 2.2: CSR Vector (one 32-thread warp per row)
template <typename IndexT, typename ValueT>
__global__ void csr_vector_kernel(
    IndexT nrows,
    const IndexT* __restrict__ row_ptr,
    const IndexT* __restrict__ col_ind,
    const ValueT* __restrict__ values,
    const ValueT* __restrict__ x,
    ValueT* __restrict__ y) {
  const int64_t tid     = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const IndexT  row     = static_cast<IndexT>(tid >> 5); // warp id
  const int     lane_id = static_cast<int>(threadIdx.x & 31);

  if (row >= nrows) return;

  const IndexT start = row_ptr[row];
  const IndexT end   = row_ptr[row + 1];

  ValueT sum = static_cast<ValueT>(0);
  for (IndexT k = start + lane_id; k < end; k += 32) {
    sum += values[k] * __ldg(&x[col_ind[k]]);
  }

  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }

  if (lane_id == 0) {
    y[row] = sum;
  }
}

inline void launch_csr_vector(
    int32_t nrows,
    const int32_t* d_row_ptr,
    const int32_t* d_col_ind,
    const double* d_values,
    const double* d_x,
    double* d_y,
    cudaStream_t stream = nullptr) {
  if (nrows <= 0) return;
  constexpr int kWarpsPerBlock = 8; // 256 threads/block
  constexpr int kBlockSize = kWarpsPerBlock * 32;
  const int grid_size = (nrows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  csr_vector_kernel<int32_t, double><<<grid_size, kBlockSize, 0, stream>>>(
      nrows, d_row_ptr, d_col_ind, d_values, d_x, d_y);
  CUDA_CHECK_LAST();
}

} // namespace spmv