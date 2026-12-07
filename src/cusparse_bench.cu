#include "check.cuh"
#include "csr_loader.hpp"
#include "spmv_kernels.cuh"

#include <cusparse.h>
#include <nvbench/nvbench.cuh>
#include <nvtx3/nvToolsExt.h>
#include <thrust/device_vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct HostProblem {
  std::string key;
  std::string label;
  spmv::CsrMatrix A;
  std::vector<double> x;
  spmv::CpuRef ref;
};

std::string& g_mtx_path() {
  static std::string path;
  return path;
}

std::string& g_matrices_dir() {
  static std::string dir = "/home/ojayer/cuda_work/matrices";
  return dir;
}

bool& g_use_tiny() {
  static bool tiny = false;
  return tiny;
}

void parse_custom_args(std::vector<std::string>& args) {
  for (auto it = args.begin(); it != args.end();) {
    if (*it == "--mtx") {
      auto next = std::next(it);
      if (next == args.end()) {
        throw std::runtime_error("Missing file path after --mtx");
      }
      g_mtx_path() = *next;
      it = args.erase(it, std::next(next));
    } else if (it->rfind("--mtx=", 0) == 0) {
      g_mtx_path() = it->substr(6);
      it = args.erase(it);
    } else if (*it == "--matrices-dir") {
      auto next = std::next(it);
      if (next == args.end()) {
        throw std::runtime_error("Missing directory path after --matrices-dir");
      }
      g_matrices_dir() = *next;
      it = args.erase(it, std::next(next));
    } else if (it->rfind("--matrices-dir=", 0) == 0) {
      g_matrices_dir() = it->substr(15);
      it = args.erase(it);
    } else if (*it == "--tiny") {
      g_use_tiny() = true;
      it = args.erase(it);
    } else {
      ++it;
    }
  }
}

const HostProblem& get_host_problem(const std::string& matrix_name) {
  static HostProblem cache;

  const bool override_mode = g_use_tiny() || !g_mtx_path().empty();
  const std::string key = g_use_tiny()
      ? "<tiny>"
      : (!g_mtx_path().empty() ? ("file:" + g_mtx_path()) : ("suite:" + matrix_name));

  if (cache.key == key) {
    return cache;
  }

  HostProblem next;
  next.key = key;
  if (g_use_tiny()) {
    next.label = "<built-in 4x4>";
    next.A = spmv::make_tiny_csr();
  } else {
    const std::string path =
        override_mode ? g_mtx_path() : spmv::resolve_matrix_path(g_matrices_dir(), matrix_name);
    next.label = path;
    next.A = spmv::load_mtx_as_csr(path);
  }

  next.x.resize(static_cast<std::size_t>(next.A.ncols));
  for (int32_t j = 0; j < next.A.ncols; ++j) {
    next.x[j] = std::sin(static_cast<double>(j + 1) * 0.13);
  }
  next.ref = spmv::cpu_spmv_csr(next.A, next.x);

  cache = std::move(next);
  return cache;
}

enum class SpMVAlg {
  CuSparseAlg1,
  CuSparseAlg2,
  CsrScalar,
  CsrVector,
  Ell,
  SellCSigma,
  MergeCsr,
};

SpMVAlg parse_alg(const std::string& name) {
  if (name == "CSR_ALG1")     return SpMVAlg::CuSparseAlg1;
  if (name == "CSR_ALG2")     return SpMVAlg::CuSparseAlg2;
  if (name == "CSR_Scalar")   return SpMVAlg::CsrScalar;
  if (name == "CSR_Vector")   return SpMVAlg::CsrVector;
  if (name == "ELL")          return SpMVAlg::Ell;
  if (name == "SELL_C_Sigma") return SpMVAlg::SellCSigma;
  if (name == "Merge_CSR")    return SpMVAlg::MergeCsr;
  throw std::runtime_error("Unknown SpMV algorithm: " + name);
}

void verify_against_refs(
    const std::string& alg_name,
    const std::string& matrix_label,
    const HostProblem& prob,
    const std::vector<double>& h_y,
    const std::vector<double>* h_y_cusparse) {
  const spmv::CsrMatrix& A = prob.A;

  double max_rel_err = 0.0;
  double max_bwd_err = 0.0;
  double max_cusparse_bwd_err = 0.0;

  for (int32_t i = 0; i < A.nrows; ++i) {
    const double err = std::abs(h_y[i] - prob.ref.y[i]);
    const double rel_denom = std::max(1.0, std::abs(prob.ref.y[i]));
    max_rel_err = std::max(max_rel_err, err / rel_denom);

    const double bwd = (prob.ref.abs_sum[i] == 0.0)
        ? (err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
        : (err / prob.ref.abs_sum[i]);
    max_bwd_err = std::max(max_bwd_err, bwd);

    if (h_y_cusparse != nullptr) {
      const double cs_err = std::abs(h_y[i] - (*h_y_cusparse)[i]);
      const double cs_bwd = (prob.ref.abs_sum[i] == 0.0)
          ? (cs_err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
          : (cs_err / prob.ref.abs_sum[i]);
      max_cusparse_bwd_err = std::max(max_cusparse_bwd_err, cs_bwd);
    }
  }

  const double tol = std::max(
      1e-13,
      100.0 * static_cast<double>(prob.ref.max_row_nnz) * std::numeric_limits<double>::epsilon());

  std::cerr << "[verify] alg=" << alg_name
            << " matrix=" << matrix_label
            << " (" << A.nrows << "x" << A.ncols << ", nnz=" << A.nnz
            << ", max_row_nnz=" << prob.ref.max_row_nnz << ")"
            << " max_rel_err=" << max_rel_err
            << " max_bwd_err=" << max_bwd_err;
  if (h_y_cusparse != nullptr) {
    std::cerr << " max_cusparse_bwd_err=" << max_cusparse_bwd_err;
  }
  std::cerr << " tol=" << tol << "\n";

  if (max_bwd_err > tol || (h_y_cusparse != nullptr && max_cusparse_bwd_err > tol)) {
    throw std::runtime_error("SpMV verification failed for " + alg_name);
  }
}

std::vector<double> run_cusparse_once(
    const spmv::CsrMatrix& A,
    const thrust::device_vector<int32_t>& d_row_ptr,
    const thrust::device_vector<int32_t>& d_col_ind,
    const thrust::device_vector<double>& d_values,
    const thrust::device_vector<double>& d_x,
    cusparseSpMVAlg_t cs_alg) {
  thrust::device_vector<double> d_y_ref(static_cast<std::size_t>(A.nrows), 0.0);

  cusparseHandle_t handle = nullptr;
  cusparseSpMatDescr_t matA = nullptr;
  cusparseDnVecDescr_t vecX = nullptr;
  cusparseDnVecDescr_t vecY = nullptr;

  CUSPARSE_CHECK(cusparseCreate(&handle));
  CUSPARSE_CHECK(cusparseCreateCsr(
      &matA, A.nrows, A.ncols, A.nnz,
      const_cast<int32_t*>(thrust::raw_pointer_cast(d_row_ptr.data())),
      const_cast<int32_t*>(thrust::raw_pointer_cast(d_col_ind.data())),
      const_cast<double*>(thrust::raw_pointer_cast(d_values.data())),
      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
  CUSPARSE_CHECK(cusparseCreateDnVec(
      &vecX, A.ncols,
      const_cast<double*>(thrust::raw_pointer_cast(d_x.data())), CUDA_R_64F));
  CUSPARSE_CHECK(cusparseCreateDnVec(
      &vecY, A.nrows, thrust::raw_pointer_cast(d_y_ref.data()), CUDA_R_64F));

  const double alpha = 1.0;
  const double beta  = 0.0;
  size_t buf_size = 0;
  CUSPARSE_CHECK(cusparseSpMV_bufferSize(
      handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha, matA, vecX, &beta, vecY, CUDA_R_64F, cs_alg, &buf_size));

  thrust::device_vector<std::uint8_t> d_buf(buf_size);
  void* buf_ptr = buf_size ? thrust::raw_pointer_cast(d_buf.data()) : nullptr;

  CUSPARSE_CHECK(cusparseSpMV_preprocess(
      handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha, matA, vecX, &beta, vecY, CUDA_R_64F, cs_alg, buf_ptr));

  CUSPARSE_CHECK(cusparseSpMV(
      handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
      &alpha, matA, vecX, &beta, vecY, CUDA_R_64F, cs_alg, buf_ptr));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> h_y_ref(static_cast<std::size_t>(A.nrows));
  thrust::copy(d_y_ref.begin(), d_y_ref.end(), h_y_ref.begin());

  CUSPARSE_CHECK(cusparseDestroyDnVec(vecY));
  CUSPARSE_CHECK(cusparseDestroyDnVec(vecX));
  CUSPARSE_CHECK(cusparseDestroySpMat(matA));
  CUSPARSE_CHECK(cusparseDestroy(handle));
  return h_y_ref;
}

void bench_spmv(nvbench::state& state) {
  const std::string matrix_name = state.get_string("Matrix");
  const std::string alg_name = state.get_string("Alg");

  const bool override_mode = g_use_tiny() || !g_mtx_path().empty();
  if (override_mode && matrix_name != "cant") {
    state.skip("Single-matrix --mtx/--tiny override active.");
    return;
  }

  const SpMVAlg alg = parse_alg(alg_name);
  const HostProblem& prob = get_host_problem(matrix_name);
  const spmv::CsrMatrix& A = prob.A;
  const std::string matrix_label = override_mode ? prob.label : matrix_name;

  thrust::device_vector<int32_t> d_row_ptr(A.row_ptr.begin(), A.row_ptr.end());
  thrust::device_vector<int32_t> d_col_ind(A.col_ind.begin(), A.col_ind.end());
  thrust::device_vector<double>  d_values(A.values.begin(), A.values.end());
  thrust::device_vector<double>  d_x(prob.x.begin(), prob.x.end());
  thrust::device_vector<double>  d_y(static_cast<std::size_t>(A.nrows), 0.0);

  const int32_t* row_ptr_ptr = thrust::raw_pointer_cast(d_row_ptr.data());
  const int32_t* col_ind_ptr = thrust::raw_pointer_cast(d_col_ind.data());
  const double*  values_ptr  = thrust::raw_pointer_cast(d_values.data());
  const double*  x_ptr       = thrust::raw_pointer_cast(d_x.data());
  double*        y_ptr       = thrust::raw_pointer_cast(d_y.data());

  const std::size_t bytes_read =
      (static_cast<std::size_t>(A.nrows) + 1) * sizeof(int32_t) +
      static_cast<std::size_t>(A.nnz) * sizeof(int32_t) +
      static_cast<std::size_t>(A.nnz) * sizeof(double) +
      static_cast<std::size_t>(A.ncols) * sizeof(double);

  state.add_element_count(A.nnz, "NNZ");
  state.add_global_memory_reads<char>(bytes_read);
  state.add_global_memory_writes<double>(static_cast<std::size_t>(A.nrows));

  if (alg == SpMVAlg::CuSparseAlg1 || alg == SpMVAlg::CuSparseAlg2) {
    const cusparseSpMVAlg_t cs_alg =
        (alg == SpMVAlg::CuSparseAlg1) ? CUSPARSE_SPMV_CSR_ALG1 : CUSPARSE_SPMV_CSR_ALG2;

    cusparseHandle_t handle = nullptr;
    cusparseSpMatDescr_t matA = nullptr;
    cusparseDnVecDescr_t vecX = nullptr;
    cusparseDnVecDescr_t vecY = nullptr;

    CUSPARSE_CHECK(cusparseCreate(&handle));
    CUSPARSE_CHECK(cusparseCreateCsr(
        &matA, A.nrows, A.ncols, A.nnz,
        const_cast<int32_t*>(row_ptr_ptr),
        const_cast<int32_t*>(col_ind_ptr),
        const_cast<double*>(values_ptr),
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecX, A.ncols, const_cast<double*>(x_ptr), CUDA_R_64F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecY, A.nrows, y_ptr, CUDA_R_64F));

    const double alpha = 1.0;
    const double beta  = 0.0;

    size_t buf_size = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecX, &beta, vecY, CUDA_R_64F, cs_alg, &buf_size));

    thrust::device_vector<std::uint8_t> d_buf(buf_size);
    void* buf_ptr = buf_size ? thrust::raw_pointer_cast(d_buf.data()) : nullptr;

    CUSPARSE_CHECK(cusparseSpMV_preprocess(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecX, &beta, vecY, CUDA_R_64F, cs_alg, buf_ptr));

    CUSPARSE_CHECK(cusparseSpMV(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecX, &beta, vecY, CUDA_R_64F, cs_alg, buf_ptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> h_y(static_cast<std::size_t>(A.nrows));
    thrust::copy(d_y.begin(), d_y.end(), h_y.begin());
    verify_against_refs(alg_name, matrix_label, prob, h_y, nullptr);

    nvtxRangePushA("spmv_exec");
    const std::string nvtx_label = matrix_name + ":" + alg_name;
    nvtxRangePushA(nvtx_label.c_str());
    state.exec([&](nvbench::launch& launch) {
      CUSPARSE_CHECK(cusparseSetStream(handle, launch.get_stream().get_stream()));
      CUSPARSE_CHECK(cusparseSpMV(
          handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
          &alpha, matA, vecX, &beta, vecY, CUDA_R_64F, cs_alg, buf_ptr));
    });
    nvtxRangePop();
    nvtxRangePop();

    CUSPARSE_CHECK(cusparseDestroyDnVec(vecY));
    CUSPARSE_CHECK(cusparseDestroyDnVec(vecX));
    CUSPARSE_CHECK(cusparseDestroySpMat(matA));
    CUSPARSE_CHECK(cusparseDestroy(handle));
    return;
  }

  // Custom kernel path: verify against both cuSPARSE (CSR_ALG2) and CpuRef
  const std::vector<double> h_y_cusparse = run_cusparse_once(
      A, d_row_ptr, d_col_ind, d_values, d_x, CUSPARSE_SPMV_CSR_ALG2);

  if (alg == SpMVAlg::Ell) {
    thrust::device_vector<int32_t>().swap(d_row_ptr);
    thrust::device_vector<int32_t>().swap(d_col_ind);
    thrust::device_vector<double>().swap(d_values);

    std::size_t req_bytes = 0;
    std::size_t free_bytes = 0;
    if (!spmv::ell_fits_in_vram(A.nrows, prob.ref.max_row_nnz, req_bytes, free_bytes)) {
      const double req_gib = static_cast<double>(req_bytes) / (1024.0 * 1024.0 * 1024.0);
      const double free_gib = static_cast<double>(free_bytes) / (1024.0 * 1024.0 * 1024.0);
      std::cerr << "[skip] alg=ELL matrix=" << matrix_label
                << " OOM: requires " << req_gib << " GiB, free VRAM " << free_gib << " GiB\n";
      state.skip("OOM: ELL storage exceeds free GPU VRAM.");
      return;
    }

    try {
      const spmv::EllMatrixHost E = spmv::csr_to_ell(
          A.nrows, A.ncols, A.nnz, prob.ref.max_row_nnz,
          A.row_ptr, A.col_ind, A.values);

      thrust::device_vector<int32_t> d_ell_col(E.col_ind.begin(), E.col_ind.end());
      thrust::device_vector<double>  d_ell_val(E.values.begin(), E.values.end());

      const int32_t* ell_col_ptr = thrust::raw_pointer_cast(d_ell_col.data());
      const double*  ell_val_ptr = thrust::raw_pointer_cast(d_ell_val.data());

      spmv::launch_ell(
          E.nrows, E.max_row_nnz, E.stride, ell_col_ptr, ell_val_ptr, x_ptr, y_ptr);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<double> h_y(static_cast<std::size_t>(A.nrows));
      thrust::copy(d_y.begin(), d_y.end(), h_y.begin());
      verify_against_refs(alg_name, matrix_label, prob, h_y, &h_y_cusparse);

      nvtxRangePushA("spmv_exec");
      const std::string nvtx_label = matrix_name + ":" + alg_name;
      nvtxRangePushA(nvtx_label.c_str());
      state.exec([&](nvbench::launch& launch) {
        spmv::launch_ell(
            E.nrows, E.max_row_nnz, E.stride, ell_col_ptr, ell_val_ptr, x_ptr, y_ptr,
            launch.get_stream().get_stream());
      });
      nvtxRangePop();
      nvtxRangePop();
    } catch (const std::bad_alloc& e) {
      std::cerr << "[skip] alg=ELL matrix=" << matrix_label << " OOM (host): " << e.what() << "\n";
      state.skip("OOM: ELL host allocation failed.");
    } catch (const std::exception& e) {
      if (std::string(e.what()).find("memory") != std::string::npos ||
          std::string(e.what()).find("bad_alloc") != std::string::npos) {
        std::cerr << "[skip] alg=ELL matrix=" << matrix_label << " OOM (device): " << e.what() << "\n";
        state.skip("OOM: ELL device allocation failed.");
      } else {
        throw;
      }
    }
    return;
  }

  if (alg == SpMVAlg::SellCSigma) {
    thrust::device_vector<int32_t>().swap(d_row_ptr);
    thrust::device_vector<int32_t>().swap(d_col_ind);
    thrust::device_vector<double>().swap(d_values);

    const spmv::SellCSigmaHost S = spmv::csr_to_sell_c_sigma(
        A.nrows, A.ncols, A.nnz, A.row_ptr, A.col_ind, A.values, 32, 4096);

    const double pad_ratio =
        (A.nnz > 0) ? (static_cast<double>(S.total_slots) / static_cast<double>(A.nnz)) : 1.0;
    std::cerr << "[format] alg=SELL_C_Sigma matrix=" << matrix_label
              << " C=" << S.C << " sigma=" << S.sigma
              << " slots=" << S.total_slots
              << " pad_ratio=" << pad_ratio << "x\n";

    thrust::device_vector<int32_t> d_perm(S.perm.begin(), S.perm.end());
    thrust::device_vector<int64_t> d_slice_ptr(S.slice_ptr.begin(), S.slice_ptr.end());
    thrust::device_vector<int32_t> d_sell_col(S.col_ind.begin(), S.col_ind.end());
    thrust::device_vector<double>  d_sell_val(S.values.begin(), S.values.end());

    const int32_t* perm_ptr      = thrust::raw_pointer_cast(d_perm.data());
    const int64_t* slice_ptr_ptr = thrust::raw_pointer_cast(d_slice_ptr.data());
    const int32_t* sell_col_ptr  = thrust::raw_pointer_cast(d_sell_col.data());
    const double*  sell_val_ptr  = thrust::raw_pointer_cast(d_sell_val.data());

    spmv::launch_sell_c_sigma(
        S.nrows, perm_ptr, slice_ptr_ptr, sell_col_ptr, sell_val_ptr, x_ptr, y_ptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> h_y(static_cast<std::size_t>(A.nrows));
    thrust::copy(d_y.begin(), d_y.end(), h_y.begin());
    verify_against_refs(alg_name, matrix_label, prob, h_y, &h_y_cusparse);

    nvtxRangePushA("spmv_exec");
    const std::string nvtx_label = matrix_name + ":" + alg_name;
    nvtxRangePushA(nvtx_label.c_str());
    state.exec([&](nvbench::launch& launch) {
      spmv::launch_sell_c_sigma(
          S.nrows, perm_ptr, slice_ptr_ptr, sell_col_ptr, sell_val_ptr, x_ptr, y_ptr,
          launch.get_stream().get_stream());
    });
    nvtxRangePop();
    nvtxRangePop();
    return;
  }

  if (alg == SpMVAlg::MergeCsr) {
    const int32_t num_tiles = spmv::merge_csr_num_tiles(A.nrows, A.nnz);
    const int32_t num_carries = std::max(0, num_tiles - 1);
    thrust::device_vector<int32_t> d_carry_row(static_cast<std::size_t>(num_carries), -1);
    thrust::device_vector<double>  d_carry_val(static_cast<std::size_t>(num_carries), 0.0);

    int32_t* carry_row_ptr = num_carries ? thrust::raw_pointer_cast(d_carry_row.data()) : nullptr;
    double*  carry_val_ptr = num_carries ? thrust::raw_pointer_cast(d_carry_val.data()) : nullptr;

    spmv::launch_merge_csr(
        A.nrows, A.nnz, row_ptr_ptr, col_ind_ptr, values_ptr, x_ptr, y_ptr,
        carry_row_ptr, carry_val_ptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> h_y(static_cast<std::size_t>(A.nrows));
    thrust::copy(d_y.begin(), d_y.end(), h_y.begin());
    verify_against_refs(alg_name, matrix_label, prob, h_y, &h_y_cusparse);

    nvtxRangePushA("spmv_exec");
    const std::string nvtx_label = matrix_name + ":" + alg_name;
    nvtxRangePushA(nvtx_label.c_str());
    state.exec([&](nvbench::launch& launch) {
      spmv::launch_merge_csr(
          A.nrows, A.nnz, row_ptr_ptr, col_ind_ptr, values_ptr, x_ptr, y_ptr,
          carry_row_ptr, carry_val_ptr, launch.get_stream().get_stream());
    });
    nvtxRangePop();
    nvtxRangePop();
    return;
  }

  auto launch_custom = [&](cudaStream_t stream) {
    if (alg == SpMVAlg::CsrScalar) {
      spmv::launch_csr_scalar(A.nrows, row_ptr_ptr, col_ind_ptr, values_ptr, x_ptr, y_ptr, stream);
    } else {
      spmv::launch_csr_vector(A.nrows, row_ptr_ptr, col_ind_ptr, values_ptr, x_ptr, y_ptr, stream);
    }
  };

  launch_custom(nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> h_y(static_cast<std::size_t>(A.nrows));
  thrust::copy(d_y.begin(), d_y.end(), h_y.begin());
  verify_against_refs(alg_name, matrix_label, prob, h_y, &h_y_cusparse);

  nvtxRangePushA("spmv_exec");
  const std::string nvtx_label = matrix_name + ":" + alg_name;
  nvtxRangePushA(nvtx_label.c_str());
  state.exec([&](nvbench::launch& launch) {
    launch_custom(launch.get_stream().get_stream());
  });
  nvtxRangePop();
  nvtxRangePop();
}

} // namespace

NVBENCH_BENCH(bench_spmv)
    .add_string_axis("Matrix", {
        "cant",
        "consph",
        "FEM_3D_thermal2",
        "parabolic_fem",
        "thermal2",
        "rma10",
        "scircuit",
        "web-Google",
        "webbase-1M",
        "gupta2",
    })
    .add_string_axis("Alg", {
        "CSR_ALG1",
        "CSR_ALG2",
        "CSR_Scalar",
        "CSR_Vector",
        "ELL",
        "SELL_C_Sigma",
        "Merge_CSR",
    });

#undef NVBENCH_MAIN_CUSTOM_ARGS_HANDLER
#define NVBENCH_MAIN_CUSTOM_ARGS_HANDLER(args) parse_custom_args(args)
#include <nvbench/main.cuh>
NVBENCH_MAIN