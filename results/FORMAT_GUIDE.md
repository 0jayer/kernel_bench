
---

# Sparse Matrix Storage & Kernel Format Guide

*Measured on NVIDIA GeForce RTX 5060 Ti (`sm_120`, 448 GB/s peak DRAM, 32 MiB L2) across 10 SuiteSparse matrices in FP64.*

## Quick Decision Table

| Nonzero Pattern | Key Metrics | Fastest Custom Kernel | Avoid | Notes vs. `cuSPARSE` |
|---|---|---|---|---|
| **Even, long rows** (`cant`, `consph`) | `mean >= 32`, `cv < 0.3` | **`CSR_Vector`** | `CSR_Scalar` (2–3× slower) | Ties `CSR_ALG1` in Batch (`63.4–64.8` vs `63.9–66.3 GFLOP/s`) with zero setup cost |
| **Even, uniform short rows** (`parabolic_fem`) | `mean < 32`, `max/mean ~ 1.0` | **`ELL`** | `CSR_Vector` (5× slower) | **Beats cuSPARSE in Batch** (`63.6` vs `57.5 GFLOP/s`, `100%` warp eff, `93.7%` DRAM) |
| **Even, slightly varying short rows** (`FEM_3D_thermal2`, `thermal2`) | `mean < 32`, `max/mean 1.1–1.6` | **`SELL-C-σ`** (`C=32, σ=4096`) | `CSR_Vector` (4–5× slower) | `99.8%` warp eff; within `2–7%` of cuSPARSE in Batch (`55.2–61.9 GFLOP/s`) |
| **Moderate row variance** (`rma10`) | `cv ~ 0.5–0.6`, `max/mean ~ 3` | **`SELL-C-σ`** *(Batch)* / **`CSR_Vector`** *(Cold)* | `ELL` (padding waste) | `SELL-C-σ` hits `112.8 GFLOP/s` Batch (**1.87× faster** than cuSPARSE) |
| **Uneven, mostly short rows** (`scircuit`, `web-Google`) | `mean ~ 5–6`, `>99% rows < 32`, `max < 500` | **`CSR_Scalar`** | `CSR_Vector`, `ELL` | **Beats cuSPARSE** (`56.3` / `45.5 GFLOP/s`) by skipping merge/fixup overhead |
| **Severe uneven, low mean + extreme hubs** (`webbase-1M`) | `mean < 10`, `max > 1000`, `cv > 5` | **`Merge_CSR`** | `ELL` (OOM), `SELL-C-σ` (1 thr/row), `CSR_Vector` | Only custom format that scales (`29.7 GFLOP/s`); `CSR_ALG2` leads (`58.2 GFLOP/s`) |
| **Severe uneven, high mean + extreme hubs** (`gupta2`) | `mean >= 32`, `max > 1000`, `cv > 5` | **`CSR_Vector`** (2nd: **`Merge_CSR`**) | `ELL`, `SELL-C-σ` (1 thr/row), `CSR_Scalar` | `CSR_Vector` reaches `58.3 GFLOP/s` (`77.3%` DRAM); `CSR_ALG1` leads (`64.8 GFLOP/s`) |

---

## Why Each Pattern Selects Its Winner

1. **Even + Long Rows (`cant`, `consph`) $\rightarrow$ `CSR_Vector`**
   * One 32-thread warp per row turns strided `col_ind`/`values` loads into fully coalesced 128B transactions (**85.6–87.2% DRAM peak** vs. **39.6–42.1%** for `CSR_Scalar`), requiring zero preprocessing or format conversion.
2. **Even + Short Rows (`parabolic_fem`, `FEM_3D_thermal2`, `thermal2`) $\rightarrow$ `ELL` or `SELL-C-σ`**
   * `CSR_Vector` wastes ~78% of each warp on 7-nnz rows (**61.3% warp eff**, **12.0 GFLOP/s**).
   * Column-major `ELL` (`max/mean ≈ 1.0`) and `SELL-C-σ` (`1.1 < max/mean < 1.6`) assign 1 thread per row with coalesced column strides, reaching **99.8–100.0% warp efficiency** and **92.6–93.8% DRAM peak**.
3. **Moderate Variance (`rma10`) $\rightarrow$ `SELL-C-σ`**
   * $\sigma$-window sorting (`\sigma = 4096`) groups rows of similar length into $C = 32$ slices, cutting `ELL`'s `2.86×` padding down to minimal DRAM bytes (`29.1 MB` vs. `36.2 MB` for `ELL`) and reaching **99.3% warp efficiency**.
4. **Uneven, Short-Dominated Graphs (`scircuit`, `web-Google`) $\rightarrow$ `CSR_Scalar`**
   * With $>99.4\%$ of rows under 32 entries and random `x[col_ind]` gathers capping hardware DRAM throughput at ~55–63%, `CSR_Scalar` avoids `CSR_Vector`'s idle warp lanes and `Merge_CSR`'s binary-search/fixup kernel overhead.
5. **Extreme Hub-Row Graphs (`webbase-1M`, `gupta2`) $\rightarrow$ `Merge_CSR` (or `CSR_Vector` if `mean >= 32`)**
   * `ELL` blows up memory (**~52.5 GiB OOM** on `webbase-1M`; **84.4 MB** DRAM waste on `gupta2`).
   * **Crucial pitfall observed in 1-thread-per-row `SELL-C-σ`:** Even though $\sigma$-sorting kept `gupta2` DRAM traffic tiny (`53.6 MB`), one thread stepping serially through an `8,413`-entry hub row at stride-32 (`256B` jumps) stalls the entire GPU (`5.34 ms`, **2.1% DRAM peak**). `Merge_CSR` splits `nrows + nnz` evenly across all threads via 2D merge-path search + deterministic fixup, cutting `webbase-1M` from `3,040 µs` down to `209 µs` and `gupta2` from `5,338 µs` down to `219 µs`.

---

## Conjugate Gradient Solver Takeaways (Task 3)

* **When SpMV gains transfer to full solve:** On high-degree matrices (`cant`, `consph`, ~64–72 nnz/row), SpMV accounts for **76–84%** of each CG iteration; `CSR_Vector` matches `CSR_ALG1` (`0.982×`) and beats `CSR_ALG2` (`1.032×`) on `cant` with `0.001 ms` setup cost.
* **When Amdahl's Law limits full-solve speedup:** On low-degree matrices (`parabolic_fem`, `thermal2`, `7` nnz/row), cuBLAS vector operations and dot-product syncs take **33–40%** of every iteration (`62–80 µs/iter` on `parabolic_fem`). Even though `ELL` beat `CSR_ALG1` by **10.5%** in SpMV, the full CG solve improved by only **1.0%** (`272.9 ms` vs. `275.6 ms`) and trailed `CSR_ALG2` (`266.3 ms`).
* **Amortizing format conversion:** Host-side `ELL` (`15–78 ms`) and `SELL-C-σ` (`17–72 ms`) conversion outweighs per-iteration savings on fast-converging solves (`FEM_3D_thermal2`, 350 iterations), whereas `CSR_Vector` / `CSR_Scalar` / `Merge_CSR` operate directly on CSR with negligible setup (`0.001–0.05 ms`).
* **Default recommendation when pattern is unknown:** Use **`cuSPARSE` (`CSR_ALG2` / `CSR_ALG1`)**, which matches or beats custom kernels across almost all patterns (**93–99% warp efficiency**) with near-zero setup (`0.02–0.15 ms`).