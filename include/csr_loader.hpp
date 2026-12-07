#pragma once

#include <fast_matrix_market/fast_matrix_market.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spmv {

struct CsrMatrix {
  int32_t nrows = 0;
  int32_t ncols = 0;
  int32_t nnz = 0;
  std::vector<int32_t> row_ptr;
  std::vector<int32_t> col_ind;
  std::vector<double> values;

  int32_t max_row_nnz() const {
    int32_t m = 0;
    for (int32_t i = 0; i < nrows; ++i) {
      m = std::max(m, row_ptr[i + 1] - row_ptr[i]);
    }
    return m;
  }
};

struct CpuRef {
  std::vector<double> y;
  std::vector<double> abs_sum;
  int32_t max_row_nnz = 0;
};

// Built-in 4x4 fallback for quick smoke tests
inline CsrMatrix make_tiny_csr() {
  CsrMatrix A;
  A.nrows = 4;
  A.ncols = 4;
  A.nnz = 9;
  A.row_ptr = {0, 2, 5, 7, 9};
  A.col_ind = {0, 1, 0, 1, 2, 1, 2, 0, 3};
  A.values  = {4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, 2.0, 3.0};
  return A;
}

inline CsrMatrix load_mtx_as_csr(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Failed to open matrix file: " + path);
  }

  int64_t nrows64 = 0, ncols64 = 0;
  std::vector<int64_t> coo_rows, coo_cols;
  std::vector<double> coo_vals;

  // Symmetric .mtx files automatically expand (i, j) -> (i, j) and (j, i);
  // pattern .mtx files automatically receive default scalar 1.0.
  fast_matrix_market::read_matrix_market_triplet(
      file, nrows64, ncols64, coo_rows, coo_cols, coo_vals);

  const int64_t nnz64 = static_cast<int64_t>(coo_rows.size());
  constexpr int64_t kMax32 = std::numeric_limits<int32_t>::max();
  if (nrows64 > kMax32 || ncols64 > kMax32 || nnz64 > kMax32) {
    throw std::runtime_error("Matrix dimensions/nnz exceed int32_t range");
  }

  CsrMatrix A;
  A.nrows = static_cast<int32_t>(nrows64);
  A.ncols = static_cast<int32_t>(ncols64);
  A.nnz   = static_cast<int32_t>(nnz64);

  // 1) Count entries per row
  A.row_ptr.assign(static_cast<std::size_t>(A.nrows) + 1, 0);
  for (int64_t r : coo_rows) {
    ++A.row_ptr[static_cast<std::size_t>(r) + 1];
  }

  // 2) Exclusive prefix sum -> row_ptr
  for (int32_t i = 0; i < A.nrows; ++i) {
    A.row_ptr[i + 1] += A.row_ptr[i];
  }

  // 3) Scatter triplets into CSR arrays
  A.col_ind.resize(static_cast<std::size_t>(A.nnz));
  A.values.resize(static_cast<std::size_t>(A.nnz));
  std::vector<int32_t> write_pos = A.row_ptr;

  for (int32_t k = 0; k < A.nnz; ++k) {
    const int32_t r = static_cast<int32_t>(coo_rows[k]);
    const int32_t dst = write_pos[r]++;
    A.col_ind[dst] = static_cast<int32_t>(coo_cols[k]);
    A.values[dst]  = coo_vals[k];
  }

  // 4) Sort columns within each row (canonical CSR)
  std::vector<std::pair<int32_t, double>> row_buf;
  for (int32_t i = 0; i < A.nrows; ++i) {
    const int32_t start = A.row_ptr[i];
    const int32_t end   = A.row_ptr[i + 1];
    const int32_t len   = end - start;
    if (len <= 1) continue;

    row_buf.resize(static_cast<std::size_t>(len));
    for (int32_t idx = 0; idx < len; ++idx) {
      row_buf[idx] = {A.col_ind[start + idx], A.values[start + idx]};
    }
    std::sort(row_buf.begin(), row_buf.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int32_t idx = 0; idx < len; ++idx) {
      A.col_ind[start + idx] = row_buf[idx].first;
      A.values[start + idx]  = row_buf[idx].second;
    }
  }

  return A;
}

inline CpuRef cpu_spmv_csr(const CsrMatrix& A, const std::vector<double>& x) {
  CpuRef ref;
  ref.y.assign(static_cast<std::size_t>(A.nrows), 0.0);
  ref.abs_sum.assign(static_cast<std::size_t>(A.nrows), 0.0);

  for (int32_t i = 0; i < A.nrows; ++i) {
    const int32_t row_nnz = A.row_ptr[i + 1] - A.row_ptr[i];
    ref.max_row_nnz = std::max(ref.max_row_nnz, row_nnz);

    double sum = 0.0;
    double abs_acc = 0.0;
    for (int32_t k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
      const double prod = A.values[k] * x[A.col_ind[k]];
      sum += prod;
      abs_acc += std::abs(prod);
    }
    ref.y[i] = sum;
    ref.abs_sum[i] = abs_acc;
  }
  return ref;
}

inline std::string resolve_matrix_path(const std::string& matrices_dir, const std::string& name) {
  namespace fs = std::filesystem;
  const fs::path base(matrices_dir);
  const fs::path nested = base / name / (name + ".mtx");
  if (fs::exists(nested)) return nested.string();
  const fs::path flat = base / (name + ".mtx");
  if (fs::exists(flat)) return flat.string();
  throw std::runtime_error(
      "Could not find matrix '" + name + "' at '" + nested.string() +
      "' or '" + flat.string() + "'");
}

} // namespace spmv