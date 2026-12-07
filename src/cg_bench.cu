#include "check.cuh"
#include "csr_loader.hpp"
#include "spmv_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <thrust/device_vector.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct CudaStream {
  cudaStream_t s = nullptr;
  CudaStream() { CUDA_CHECK(cudaStreamCreate(&s)); }
  ~CudaStream() { if (s) cudaStreamDestroy(s); }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
};

struct CudaEvent {
  cudaEvent_t e = nullptr;
  CudaEvent() { CUDA_CHECK(cudaEventCreate(&e)); }
  ~CudaEvent() { if (e) cudaEventDestroy(e); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
};

struct CublasHandle {
  cublasHandle_t h = nullptr;
  explicit CublasHandle(cudaStream_t s) {
    CUBLAS_CHECK(cublasCreate(&h));
    CUBLAS_CHECK(cublasSetStream(h, s));
  }
  ~CublasHandle() { if (h) cublasDestroy(h); }
  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;
};

struct CusparseHandle {
  cusparseHandle_t h = nullptr;
  explicit CusparseHandle(cudaStream_t s) {
    CUSPARSE_CHECK(cusparseCreate(&h));
    CUSPARSE_CHECK(cusparseSetStream(h, s));
  }
  ~CusparseHandle() { if (h) cusparseDestroy(h); }
  CusparseHandle(const CusparseHandle&) = delete;
  CusparseHandle& operator=(const CusparseHandle&) = delete;
};

// Abstract SpMV operator y = A * x (pre-converted / pre-processed once before CG loop)
struct SpMvOperator {
  virtual ~SpMvOperator() = default;
  virtual void apply(const double* d_p, double* d_q, cudaStream_t s) = 0;
};

struct CuSparseCsrOp final : SpMvOperator {
  cusparseHandle_t handle = nullptr;
  cusparseSpMatDescr_t matA = nullptr;
  cusparseDnVecDescr_t vecP = nullptr;
  cusparseDnVecDescr_t vecQ = nullptr;
  cusparseSpMVAlg_t alg = CUSPARSE_SPMV_CSR_ALG1;
  thrust::device_vector<std::uint8_t> d_buf;
  void* buf_ptr = nullptr;
  double alpha = 1.0;
  double beta  = 0.0;

  CuSparseCsrOp(
      cusparseHandle_t h,
      int32_t nrows,
      int32_t ncols,
      int32_t nnz,
      const int32_t* d_row_ptr,
      const int32_t* d_col_ind,
      const double* d_values,
      double* d_p_init,
      double* d_q_init,
      cusparseSpMVAlg_t cs_alg)
      : handle(h), alg(cs_alg) {
    CUSPARSE_CHECK(cusparseCreateCsr(
        &matA, nrows, ncols, nnz,
        const_cast<int32_t*>(d_row_ptr),
        const_cast<int32_t*>(d_col_ind),
        const_cast<double*>(d_values),
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecP, ncols, d_p_init, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecQ, nrows, d_q_init, CUDA_R_64F));

    std::size_t buf_size = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecP, &beta, vecQ, CUDA_R_64F, alg, &buf_size));
    d_buf.resize(buf_size);
    buf_ptr = buf_size ? thrust::raw_pointer_cast(d_buf.data()) : nullptr;

    CUSPARSE_CHECK(cusparseSpMV_preprocess(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecP, &beta, vecQ, CUDA_R_64F, alg, buf_ptr));
  }

  ~CuSparseCsrOp() override {
    if (vecQ) cusparseDestroyDnVec(vecQ);
    if (vecP) cusparseDestroyDnVec(vecP);
    if (matA) cusparseDestroySpMat(matA);
  }

  void apply(const double* d_p, double* d_q, cudaStream_t s) override {
    CUSPARSE_CHECK(cusparseSetStream(handle, s));
    CUSPARSE_CHECK(cusparseDnVecSetValues(vecP, const_cast<double*>(d_p)));
    CUSPARSE_CHECK(cusparseDnVecSetValues(vecQ, d_q));
    CUSPARSE_CHECK(cusparseSpMV(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecP, &beta, vecQ, CUDA_R_64F, alg, buf_ptr));
  }
};

struct CsrScalarOp final : SpMvOperator {
  int32_t nrows = 0;
  const int32_t* d_row_ptr = nullptr;
  const int32_t* d_col_ind = nullptr;
  const double*  d_values  = nullptr;

  CsrScalarOp(int32_t n, const int32_t* rp, const int32_t* ci, const double* v)
      : nrows(n), d_row_ptr(rp), d_col_ind(ci), d_values(v) {}

  void apply(const double* d_p, double* d_q, cudaStream_t s) override {
    spmv::launch_csr_scalar(nrows, d_row_ptr, d_col_ind, d_values, d_p, d_q, s);
  }
};

struct CsrVectorOp final : SpMvOperator {
  int32_t nrows = 0;
  const int32_t* d_row_ptr = nullptr;
  const int32_t* d_col_ind = nullptr;
  const double*  d_values  = nullptr;

  CsrVectorOp(int32_t n, const int32_t* rp, const int32_t* ci, const double* v)
      : nrows(n), d_row_ptr(rp), d_col_ind(ci), d_values(v) {}

  void apply(const double* d_p, double* d_q, cudaStream_t s) override {
    spmv::launch_csr_vector(nrows, d_row_ptr, d_col_ind, d_values, d_p, d_q, s);
  }
};

struct EllOp final : SpMvOperator {
  int32_t nrows = 0;
  int32_t max_row_nnz = 0;
  int32_t stride = 0;
  thrust::device_vector<int32_t> d_col;
  thrust::device_vector<double>  d_val;

  explicit EllOp(const spmv::CsrMatrix& A) {
    const int32_t mr = A.max_row_nnz();
    std::size_t req_bytes = 0, free_bytes = 0;
    if (!spmv::ell_fits_in_vram(A.nrows, mr, req_bytes, free_bytes)) {
      throw std::runtime_error("OOM: ELL exceeds free VRAM");
    }
    const spmv::EllMatrixHost E = spmv::csr_to_ell(
        A.nrows, A.ncols, A.nnz, mr, A.row_ptr, A.col_ind, A.values);
    nrows = E.nrows;
    max_row_nnz = E.max_row_nnz;
    stride = E.stride;
    d_col.assign(E.col_ind.begin(), E.col_ind.end());
    d_val.assign(E.values.begin(), E.values.end());
  }

  void apply(const double* d_p, double* d_q, cudaStream_t s) override {
    spmv::launch_ell(
        nrows, max_row_nnz, stride,
        thrust::raw_pointer_cast(d_col.data()),
        thrust::raw_pointer_cast(d_val.data()),
        d_p, d_q, s);
  }
};

struct SellCSigmaOp final : SpMvOperator {
  int32_t nrows = 0;
  thrust::device_vector<int32_t> d_perm;
  thrust::device_vector<int64_t> d_slice_ptr;
  thrust::device_vector<int32_t> d_col;
  thrust::device_vector<double>  d_val;

  explicit SellCSigmaOp(const spmv::CsrMatrix& A, int32_t C = 32, int32_t sigma = 4096) {
    const spmv::SellCSigmaHost S = spmv::csr_to_sell_c_sigma(
        A.nrows, A.ncols, A.nnz, A.row_ptr, A.col_ind, A.values, C, sigma);
    nrows = S.nrows;
    d_perm.assign(S.perm.begin(), S.perm.end());
    d_slice_ptr.assign(S.slice_ptr.begin(), S.slice_ptr.end());
    d_col.assign(S.col_ind.begin(), S.col_ind.end());
    d_val.assign(S.values.begin(), S.values.end());
  }

  void apply(const double* d_p, double* d_q, cudaStream_t s) override {
    spmv::launch_sell_c_sigma(
        nrows,
        thrust::raw_pointer_cast(d_perm.data()),
        thrust::raw_pointer_cast(d_slice_ptr.data()),
        thrust::raw_pointer_cast(d_col.data()),
        thrust::raw_pointer_cast(d_val.data()),
        d_p, d_q, s);
  }
};

struct MergeCsrOp final : SpMvOperator {
  int32_t nrows = 0;
  int32_t nnz = 0;
  const int32_t* d_row_ptr = nullptr;
  const int32_t* d_col_ind = nullptr;
  const double*  d_values  = nullptr;
  thrust::device_vector<int32_t> d_carry_row;
  thrust::device_vector<double>  d_carry_val;

  MergeCsrOp(int32_t n, int32_t nz, const int32_t* rp, const int32_t* ci, const double* v)
      : nrows(n), nnz(nz), d_row_ptr(rp), d_col_ind(ci), d_values(v) {
    const int32_t num_tiles = spmv::merge_csr_num_tiles(nrows, nnz);
    const int32_t num_carries = std::max(0, num_tiles - 1);
    d_carry_row.assign(static_cast<std::size_t>(num_carries), -1);
    d_carry_val.assign(static_cast<std::size_t>(num_carries), 0.0);
  }

  void apply(const double* d_p, double* d_q, cudaStream_t s) override {
    spmv::launch_merge_csr(
        nrows, nnz, d_row_ptr, d_col_ind, d_values, d_p, d_q,
        d_carry_row.empty() ? nullptr : thrust::raw_pointer_cast(d_carry_row.data()),
        d_carry_val.empty() ? nullptr : thrust::raw_pointer_cast(d_carry_val.data()),
        s);
  }
};

struct CgRunStats {
  int iters = 0;
  bool converged = false;
  double final_rel_res = 0.0;
};

CgRunStats run_cg_loop(
    int32_t n,
    cublasHandle_t cublas,
    cudaStream_t stream,
    SpMvOperator& spmv_op,
    const double* d_b,
    double b_norm,
    double* d_x,
    double* d_r,
    double* d_p,
    double* d_q,
    double rel_tol,
    int max_iters,
    bool time_breakdown,
    double* out_spmv_ms) {
  CUDA_CHECK(cudaMemsetAsync(d_x, 0, static_cast<std::size_t>(n) * sizeof(double), stream));
  CUBLAS_CHECK(cublasDcopy(cublas, n, d_b, 1, d_r, 1));
  CUBLAS_CHECK(cublasDcopy(cublas, n, d_r, 1, d_p, 1));

  double rho_old = 0.0;
  CUBLAS_CHECK(cublasDdot(cublas, n, d_r, 1, d_r, 1, &rho_old));

  const double stop_sq = (rel_tol * b_norm) * (rel_tol * b_norm);
  double spmv_ms_acc = 0.0;
  CudaEvent ev_spmv_a, ev_spmv_b;

  int iter = 0;
  bool converged = (rho_old <= stop_sq);

  while (!converged && iter < max_iters) {
    if (time_breakdown) {
      CUDA_CHECK(cudaEventRecord(ev_spmv_a.e, stream));
      spmv_op.apply(d_p, d_q, stream);
      CUDA_CHECK(cudaEventRecord(ev_spmv_b.e, stream));
      CUDA_CHECK(cudaEventSynchronize(ev_spmv_b.e));
      float dt = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&dt, ev_spmv_a.e, ev_spmv_b.e));
      spmv_ms_acc += static_cast<double>(dt);
    } else {
      spmv_op.apply(d_p, d_q, stream);
    }

    double pq = 0.0;
    CUBLAS_CHECK(cublasDdot(cublas, n, d_p, 1, d_q, 1, &pq));
    if (pq <= 0.0) {
      throw std::runtime_error("CG breakdown (p^T A p <= 0): matrix is not SPD");
    }

    const double alpha = rho_old / pq;
    const double neg_alpha = -alpha;
    CUBLAS_CHECK(cublasDaxpy(cublas, n, &alpha, d_p, 1, d_x, 1));
    CUBLAS_CHECK(cublasDaxpy(cublas, n, &neg_alpha, d_q, 1, d_r, 1));

    double rho_new = 0.0;
    CUBLAS_CHECK(cublasDdot(cublas, n, d_r, 1, d_r, 1, &rho_new));
    ++iter;

    if (rho_new <= stop_sq) {
      rho_old = rho_new;
      converged = true;
      break;
    }

    const double beta = rho_new / rho_old;
    const double one = 1.0;
    CUBLAS_CHECK(cublasDscal(cublas, n, &beta, d_p, 1));
    CUBLAS_CHECK(cublasDaxpy(cublas, n, &one, d_r, 1, d_p, 1));
    rho_old = rho_new;
  }

  if (out_spmv_ms) {
    *out_spmv_ms = spmv_ms_acc;
  }
  const double rel_res = (b_norm > 0.0) ? (std::sqrt(rho_old) / b_norm) : 0.0;
  return CgRunStats{iter, converged, rel_res};
}

struct CgResultRow {
  std::string matrix;
  std::string alg;
  int32_t nrows = 0;
  int32_t nnz = 0;
  int iters = 0;
  bool converged = false;
  double setup_ms = 0.0;
  double solve_ms = 0.0;
  double us_per_iter = 0.0;
  double spmv_us_per_iter = 0.0;
  double cublas_us_per_iter = 0.0;
  double spmv_pct = 0.0;
  double true_rel_res = 0.0;
  double x_rel_err = 0.0;
  double speedup_vs_alg1 = 0.0;
  double speedup_vs_alg2 = 0.0;
};

struct Config {
  std::string matrices_dir = "/home/ojayer/cuda_work/matrices";
  std::string csv_path = "results/cg_results.csv";
  std::string filter_matrix;
  std::string filter_alg;
  double tol = 1e-8;
  int max_iters = 3000;
  int breakdown_iters = 200;
};

Config parse_args(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_val = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
      return argv[++i];
    };
    if (arg == "--matrices-dir")      cfg.matrices_dir = next_val("--matrices-dir");
    else if (arg == "--csv")          cfg.csv_path = next_val("--csv");
    else if (arg == "--matrix")       cfg.filter_matrix = next_val("--matrix");
    else if (arg == "--alg")          cfg.filter_alg = next_val("--alg");
    else if (arg == "--tol")          cfg.tol = std::stod(next_val("--tol"));
    else if (arg == "--max-iters")    cfg.max_iters = std::stoi(next_val("--max-iters"));
    else if (arg == "--breakdown-iters") cfg.breakdown_iters = std::stoi(next_val("--breakdown-iters"));
    else throw std::runtime_error("Unknown argument: " + arg);
  }
  return cfg;
}

std::unique_ptr<SpMvOperator> make_operator(
    const std::string& alg_name,
    const spmv::CsrMatrix& A,
    cusparseHandle_t cusparse,
    const int32_t* d_row_ptr,
    const int32_t* d_col_ind,
    const double*  d_values,
    double* d_p,
    double* d_q) {
  if (alg_name == "CSR_ALG1") {
    return std::make_unique<CuSparseCsrOp>(
        cusparse, A.nrows, A.ncols, A.nnz, d_row_ptr, d_col_ind, d_values, d_p, d_q,
        CUSPARSE_SPMV_CSR_ALG1);
  }
  if (alg_name == "CSR_ALG2") {
    return std::make_unique<CuSparseCsrOp>(
        cusparse, A.nrows, A.ncols, A.nnz, d_row_ptr, d_col_ind, d_values, d_p, d_q,
        CUSPARSE_SPMV_CSR_ALG2);
  }
  if (alg_name == "CSR_Scalar") {
    return std::make_unique<CsrScalarOp>(A.nrows, d_row_ptr, d_col_ind, d_values);
  }
  if (alg_name == "CSR_Vector") {
    return std::make_unique<CsrVectorOp>(A.nrows, d_row_ptr, d_col_ind, d_values);
  }
  if (alg_name == "ELL") {
    return std::make_unique<EllOp>(A);
  }
  if (alg_name == "SELL_C_Sigma") {
    return std::make_unique<SellCSigmaOp>(A, 32, 4096);
  }
  if (alg_name == "Merge_CSR") {
    return std::make_unique<MergeCsrOp>(A.nrows, A.nnz, d_row_ptr, d_col_ind, d_values);
  }
  throw std::runtime_error("Unknown algorithm: " + alg_name);
}

} // namespace

int main(int argc, char** argv) try {
  const Config cfg = parse_args(argc, argv);

  const std::vector<std::string> spd_matrices = {
      "cant",
      "consph",
      "FEM_3D_thermal2",
      "parabolic_fem",
      "thermal2",
  };
  const std::vector<std::string> algorithms = {
      "CSR_ALG1",
      "CSR_ALG2",
      "CSR_Scalar",
      "CSR_Vector",
      "ELL",
      "SELL_C_Sigma",
      "Merge_CSR",
  };

  CudaStream stream;
  CublasHandle cublas(stream.s);
  CusparseHandle cusparse(stream.s);

  std::vector<CgResultRow> all_rows;

  for (const std::string& mat_name : spd_matrices) {
    if (!cfg.filter_matrix.empty() && mat_name != cfg.filter_matrix) continue;

    const std::string path = spmv::resolve_matrix_path(cfg.matrices_dir, mat_name);
    const spmv::CsrMatrix A = spmv::load_mtx_as_csr(path);
    if (A.nrows != A.ncols) {
      throw std::runtime_error("Matrix is not square: " + mat_name);
    }
    const int32_t n = A.nrows;

    std::cout << "\n=== Matrix: " << mat_name << " (" << n << "x" << n
              << ", nnz=" << A.nnz << ") ===\n";

    thrust::device_vector<int32_t> d_row_ptr(A.row_ptr.begin(), A.row_ptr.end());
    thrust::device_vector<int32_t> d_col_ind(A.col_ind.begin(), A.col_ind.end());
    thrust::device_vector<double>  d_values(A.values.begin(), A.values.end());

    std::vector<double> h_x_true(static_cast<std::size_t>(n));
    for (int32_t j = 0; j < n; ++j) {
      h_x_true[j] = std::sin(static_cast<double>(j + 1) * 0.13);
    }
    thrust::device_vector<double> d_x_true(h_x_true.begin(), h_x_true.end());
    thrust::device_vector<double> d_b(static_cast<std::size_t>(n), 0.0);
    thrust::device_vector<double> d_x(static_cast<std::size_t>(n), 0.0);
    thrust::device_vector<double> d_r(static_cast<std::size_t>(n), 0.0);
    thrust::device_vector<double> d_p(static_cast<std::size_t>(n), 0.0);
    thrust::device_vector<double> d_q(static_cast<std::size_t>(n), 0.0);
    thrust::device_vector<double> d_tmp(static_cast<std::size_t>(n), 0.0);

    const int32_t* rp_ptr = thrust::raw_pointer_cast(d_row_ptr.data());
    const int32_t* ci_ptr = thrust::raw_pointer_cast(d_col_ind.data());
    const double*  va_ptr = thrust::raw_pointer_cast(d_values.data());
    double* x_true_ptr = thrust::raw_pointer_cast(d_x_true.data());
    double* b_ptr      = thrust::raw_pointer_cast(d_b.data());
    double* x_ptr      = thrust::raw_pointer_cast(d_x.data());
    double* r_ptr      = thrust::raw_pointer_cast(d_r.data());
    double* p_ptr      = thrust::raw_pointer_cast(d_p.data());
    double* q_ptr      = thrust::raw_pointer_cast(d_q.data());
    double* tmp_ptr    = thrust::raw_pointer_cast(d_tmp.data());

    // Reference cuSPARSE operator to build b = A * x_true and verify final true residual
    CuSparseCsrOp ref_op(
        cusparse.h, n, n, A.nnz, rp_ptr, ci_ptr, va_ptr, x_true_ptr, b_ptr,
        CUSPARSE_SPMV_CSR_ALG2);
    ref_op.apply(x_true_ptr, b_ptr, stream.s);

    double b_norm = 0.0;
    double x_true_norm = 0.0;
    CUBLAS_CHECK(cublasDnrm2(cublas.h, n, b_ptr, 1, &b_norm));
    CUBLAS_CHECK(cublasDnrm2(cublas.h, n, x_true_ptr, 1, &x_true_norm));
    CUDA_CHECK(cudaStreamSynchronize(stream.s));

    double alg1_solve_ms = 0.0;
    double alg2_solve_ms = 0.0;
    std::vector<CgResultRow> mat_rows;

    for (const std::string& alg_name : algorithms) {
      if (!cfg.filter_alg.empty() && alg_name != cfg.filter_alg) continue;

      // 1) Measure one-time format conversion / cuSPARSE preprocess setup
      CUDA_CHECK(cudaStreamSynchronize(stream.s));
      const auto setup_t0 = std::chrono::steady_clock::now();
      std::unique_ptr<SpMvOperator> op = make_operator(
          alg_name, A, cusparse.h, rp_ptr, ci_ptr, va_ptr, p_ptr, q_ptr);
      CUDA_CHECK(cudaStreamSynchronize(stream.s));
      const auto setup_t1 = std::chrono::steady_clock::now();
      const double setup_ms =
          std::chrono::duration<double, std::milli>(setup_t1 - setup_t0).count();

      // 2) Warmup (up to 50 iterations)
      run_cg_loop(
          n, cublas.h, stream.s, *op, b_ptr, b_norm,
          x_ptr, r_ptr, p_ptr, q_ptr, cfg.tol, std::min(50, cfg.max_iters), false, nullptr);
      CUDA_CHECK(cudaStreamSynchronize(stream.s));

      // 3) Clean uninstrumented full CG solve (CUDA events around full solve only)
      CudaEvent ev_start, ev_stop;
      CUDA_CHECK(cudaEventRecord(ev_start.e, stream.s));
      const CgRunStats stats = run_cg_loop(
          n, cublas.h, stream.s, *op, b_ptr, b_norm,
          x_ptr, r_ptr, p_ptr, q_ptr, cfg.tol, cfg.max_iters, false, nullptr);
      CUDA_CHECK(cudaEventRecord(ev_stop.e, stream.s));
      CUDA_CHECK(cudaEventSynchronize(ev_stop.e));

      float solve_ms_f = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&solve_ms_f, ev_start.e, ev_stop.e));
      const double solve_ms = static_cast<double>(solve_ms_f);

      // Verify true residual ||b - A * x_cg|| / ||b|| and solution error ||x_cg - x_true|| / ||x_true||
      ref_op.apply(x_ptr, tmp_ptr, stream.s);
      const double neg_one = -1.0;
      CUBLAS_CHECK(cublasDaxpy(cublas.h, n, &neg_one, b_ptr, 1, tmp_ptr, 1));
      double true_res_norm = 0.0;
      CUBLAS_CHECK(cublasDnrm2(cublas.h, n, tmp_ptr, 1, &true_res_norm));

      CUBLAS_CHECK(cublasDcopy(cublas.h, n, x_ptr, 1, tmp_ptr, 1));
      CUBLAS_CHECK(cublasDaxpy(cublas.h, n, &neg_one, x_true_ptr, 1, tmp_ptr, 1));
      double x_err_norm = 0.0;
      CUBLAS_CHECK(cublasDnrm2(cublas.h, n, tmp_ptr, 1, &x_err_norm));
      CUDA_CHECK(cudaStreamSynchronize(stream.s));

      const double true_rel_res = (b_norm > 0.0) ? (true_res_norm / b_norm) : 0.0;
      const double x_rel_err = (x_true_norm > 0.0) ? (x_err_norm / x_true_norm) : 0.0;

      // 4) Per-iteration breakdown pass (SpMV vs cuBLAS share)
      const int bd_cap = std::max(1, std::min(cfg.breakdown_iters, stats.iters));
      double bd_spmv_ms = 0.0;
      const CgRunStats bd_stats = run_cg_loop(
          n, cublas.h, stream.s, *op, b_ptr, b_norm,
          x_ptr, r_ptr, p_ptr, q_ptr, 0.0, bd_cap, true, &bd_spmv_ms);
      CUDA_CHECK(cudaStreamSynchronize(stream.s));

      const double us_per_iter =
          (stats.iters > 0) ? (solve_ms * 1000.0 / static_cast<double>(stats.iters)) : 0.0;
      const double spmv_us_per_iter =
          (bd_stats.iters > 0) ? (bd_spmv_ms * 1000.0 / static_cast<double>(bd_stats.iters)) : 0.0;
      const double cublas_us_per_iter = std::max(0.0, us_per_iter - spmv_us_per_iter);
      const double spmv_pct =
          (us_per_iter > 0.0) ? std::min(100.0, 100.0 * spmv_us_per_iter / us_per_iter) : 0.0;

      if (alg_name == "CSR_ALG1") alg1_solve_ms = solve_ms;
      if (alg_name == "CSR_ALG2") alg2_solve_ms = solve_ms;

      CgResultRow row;
      row.matrix = mat_name;
      row.alg = alg_name;
      row.nrows = n;
      row.nnz = A.nnz;
      row.iters = stats.iters;
      row.converged = stats.converged;
      row.setup_ms = setup_ms;
      row.solve_ms = solve_ms;
      row.us_per_iter = us_per_iter;
      row.spmv_us_per_iter = spmv_us_per_iter;
      row.cublas_us_per_iter = cublas_us_per_iter;
      row.spmv_pct = spmv_pct;
      row.true_rel_res = true_rel_res;
      row.x_rel_err = x_rel_err;
      mat_rows.push_back(row);
    }

    for (CgResultRow& r : mat_rows) {
      r.speedup_vs_alg1 = (alg1_solve_ms > 0.0 && r.solve_ms > 0.0) ? (alg1_solve_ms / r.solve_ms) : 0.0;
      r.speedup_vs_alg2 = (alg2_solve_ms > 0.0 && r.solve_ms > 0.0) ? (alg2_solve_ms / r.solve_ms) : 0.0;
      all_rows.push_back(r);
    }

    std::cout << std::left
              << std::setw(14) << "Alg"
              << std::right
              << std::setw(7)  << "Iters"
              << std::setw(6)  << "Conv"
              << std::setw(10) << "Setup(ms)"
              << std::setw(11) << "Solve(ms)"
              << std::setw(10) << "us/iter"
              << std::setw(10) << "SpMV(us)"
              << std::setw(10) << "cuBLAS"
              << std::setw(8)  << "SpMV%"
              << std::setw(9)  << "vsALG1"
              << std::setw(9)  << "vsALG2"
              << std::setw(12) << "TrueRes"
              << "\n";

    for (const CgResultRow& r : mat_rows) {
      std::cout << std::left << std::setw(14) << r.alg
                << std::right << std::fixed
                << std::setw(7)  << r.iters
                << std::setw(6)  << (r.converged ? "Yes" : "No")
                << std::setw(10) << std::setprecision(2) << r.setup_ms
                << std::setw(11) << std::setprecision(2) << r.solve_ms
                << std::setw(10) << std::setprecision(1) << r.us_per_iter
                << std::setw(10) << std::setprecision(1) << r.spmv_us_per_iter
                << std::setw(10) << std::setprecision(1) << r.cublas_us_per_iter
                << std::setw(7)  << std::setprecision(1) << r.spmv_pct << "%"
                << std::setw(8)  << std::setprecision(3) << r.speedup_vs_alg1 << "x"
                << std::setw(8)  << std::setprecision(3) << r.speedup_vs_alg2 << "x"
                << std::setw(12) << std::scientific << std::setprecision(2) << r.true_rel_res
                << "\n";
    }
  }

  std::ofstream csv(cfg.csv_path);
  if (!csv) {
    throw std::runtime_error("Failed to open CSV output path: " + cfg.csv_path);
  }
  csv << "Matrix,Alg,Rows,NNZ,Iters,Converged,Setup_ms,Solve_ms,us_per_iter,"
         "SpMV_us_per_iter,cuBLAS_us_per_iter,SpMV_pct,Speedup_vs_ALG1,"
         "Speedup_vs_ALG2,True_Rel_Res,X_Rel_Err\n";
  for (const CgResultRow& r : all_rows) {
    csv << r.matrix << "," << r.alg << "," << r.nrows << "," << r.nnz << ","
        << r.iters << "," << (r.converged ? "Yes" : "No") << ","
        << r.setup_ms << "," << r.solve_ms << "," << r.us_per_iter << ","
        << r.spmv_us_per_iter << "," << r.cublas_us_per_iter << ","
        << r.spmv_pct << "," << r.speedup_vs_alg1 << ","
        << r.speedup_vs_alg2 << "," << r.true_rel_res << "," << r.x_rel_err << "\n";
  }
  std::cout << "\nSaved CSV to " << cfg.csv_path << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Error: " << e.what() << "\n";
  return 1;
}