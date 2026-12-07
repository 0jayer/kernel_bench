#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <stdexcept>
#include <string>

namespace spmv {

class CudaError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

namespace detail {

inline std::string format_err(const char* kind, const char* msg,
                              const char* expr, const char* file, int line) {
  return std::string(kind) + " error (" + msg + ") at " +
         file + ":" + std::to_string(line) + " in `" + expr + "`";
}

inline void throw_if_err(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    throw CudaError(format_err("CUDA", cudaGetErrorString(err), expr, file, line));
  }
}

inline void throw_if_err(cusparseStatus_t err, const char* expr, const char* file, int line) {
  if (err != CUSPARSE_STATUS_SUCCESS) {
    throw CudaError(format_err("cuSPARSE", cusparseGetErrorString(err), expr, file, line));
  }
}

inline void throw_if_err(cublasStatus_t err, const char* expr, const char* file, int line) {
  if (err != CUBLAS_STATUS_SUCCESS) {
    throw CudaError(format_err("cuBLAS", cublasGetStatusString(err), expr, file, line));
  }
}

} // namespace detail
} // namespace spmv

#define CUDA_CHECK(expr) \
  do { ::spmv::detail::throw_if_err((expr), #expr, __FILE__, __LINE__); } while (false)

#define CUSPARSE_CHECK(expr) \
  do { ::spmv::detail::throw_if_err((expr), #expr, __FILE__, __LINE__); } while (false)

#define CUBLAS_CHECK(expr) \
  do { ::spmv::detail::throw_if_err((expr), #expr, __FILE__, __LINE__); } while (false)

#define CUDA_CHECK_LAST() \
  do { ::spmv::detail::throw_if_err(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__); } while (false)
