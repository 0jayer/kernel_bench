
# FlashInfer 0.7.6 Architecture & Scheduler Audit (for M3A / M3B)

**Scope:** Direct source audit of FlashInfer `0.7.6` headers in  
`.venv/lib/python3.12/site-packages/flashinfer/data/include/flashinfer/attention/`:
- `scheduler.cuh` (complete)
- `decode.cuh` (complete)
- `prefill.cuh` (`BatchPrefillWithPagedKVCacheDevice`, `BatchPrefillWithPagedKVCacheKernel`, `BatchPrefillWithRaggedKVCacheDispatched`, `BatchPrefillWithPagedKVCacheDispatched`)

Cross-checked against `src/kv_verify.cu` and `src/kv_decode_gqa_simt_bench.cu`.

---

## 1. High-Level Difference Between the Two Decode Backends

FlashInfer `0.7.6` exposes two distinct paged-KV attention backends capable of running `qo_len = 1` decode:

| Property | SIMT Decode (`decode.cuh`) | Tensor-Core Prefill/Decode (`prefill.cuh`) |
|---|---|---|
| **Planner** | `DecodePlan` / `DecodePlanImpl` | `PrefillPlan` / `PrefillPlanImpl` |
| **Grid layout** | `(padded_batch_size, num_kv_heads, 1)` | `(padded_batch_size, 1, num_kv_heads)` |
| **Core math** | SIMT FP32 dot products & vector FMA | Tensor Core MMA (`CTA_TILE_Q = 16` for decode) |
| **GQA head packing** | `bdy = GROUP_SIZE` (`1, 4, 8`) threads in Y | Packs `qo_len * GROUP_SIZE` rows into `CTA_TILE_Q = 16` Q-tile |
| **Split-KV grid limit (`max_grid_size`)** | Dynamic via `cudaOccupancyMaxActiveBlocksPerMultiprocessor * num_sm` | **Hardcoded `2 * num_sm`** (`num_blocks_per_sm = 2` in `PrefillPlanImpl`) |
| **Chunking model** | Single scalar `kv_chunk_size` (in tokens) across all requests | Single scalar `kv_chunk_size` (in tokens) across all requests |
| **Post-split reduction** | `VariableLengthMergeStates` (indexed by `o_indptr`, `batch_size` rows) | `VariableLengthMergeStates` (indexed by `merge_indptr`, `total_num_rows` rows) |

---

## 2. `scheduler.cuh` Findings

### 2.1 `DecodePlanImpl` + `BatchDecodeWithPagedKVCacheWorkEstimationDispatched`
1. **Occupancy-based split budget:**
   - Queries `cudaOccupancyMaxActiveBlocksPerMultiprocessor` on `BatchDecodeWithPagedKVCacheKernel` (`num_threads = max(128, bdx * bdy) = 128` for `g ∈ {1, 4, 8}`, `bdx = 16`, `bdy = GROUP_SIZE`, `bdz = 8 / 2 / 1`).
   - Sets `max_grid_size = num_blocks_per_sm * num_sm` and `gdy = num_kv_heads`.
2. **Split cliff (`batch_size * gdy >= max_grid_size`):**
   - Immediately forces `split_kv = false` and `new_batch_size = batch_size` (no KV splitting at all).
   - On RTX 5060 Ti (`36` SMs): `max_grid_size = 72` (`g=1`), `324` (`g=4`), `288` (`g=8`). At `H_kv = 8`, `split_kv` shuts off permanently once `B >= 9` (`g=1`), `B >= 41` (`g=4`), or `B >= 36` (`g=8`).
3. **Uniform chunking when `split_kv = true`:**
   - `PartitionPagedKVCacheBinarySearchMinNumPagePerBatch` binary-searches a **single** `max_num_pages_per_batch` (lower-bounded by `max(128 / page_size, 1U)` pages = 128 tokens) such that `sum_i ceil_div(num_pages[i], mid) * gdy <= max_grid_size`.
   - Materializes `request_indices`, `kv_tile_indices`, `o_indptr`, and a 1-element scalar `kv_chunk_size_ptr_h[0] = kv_chunk_size_in_pages * page_size`.

### 2.2 `PrefillPlanImpl` + `PrefillSplitQOKVIndptr` (Critical for M3B)
1. **Hardcoded `2 CTAs/SM` split budget (`PrefillPlanImpl`):**
   - Unlike `DecodePlanImpl`, `PrefillPlanImpl` **does not** call `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. It hardcodes:
     ```cpp
     int num_blocks_per_sm = 2;
     int64_t available_ctas = static_cast<int64_t>(num_blocks_per_sm) * num_sm - num_colocated_ctas;
     uint32_t max_batch_size_if_split = max_grid_size / num_kv_heads;
     ```
   - On 36 SMs (`max_grid_size = 72`):
     - **Request-level (`H_kv = 8`):** `max_batch_size_if_split = 72 / 8 = 9`. Therefore, `PrefillPlan` **cannot split any batch with `B >= 10`** (including `B = 16` and `B = 64`), regardless of sequence skew (`Extreme_Outlier`).
     - **Group-Varlen (`H_kv = 1`, `R = B * 8`):** `max_batch_size_if_split = 72`. Splits at `B = 4` (`R = 32`), hits the cliff at `B = 16` (`R = 128`) and `B = 64` (`R = 512`).
2. **`cta_tile_q` selection:**
   - When `enable_cuda_graph == false`, `PrefillSplitQOKVIndptr` computes `avg_packed_qo_len = mean((qo_indptr[i+1] - qo_indptr[i]) * gqa_group_size)` and calls `FA2DetermineCtaTileQ(...)`.
   - For decode (`qo_len = 1`, `g ∈ {1, 4, 8}`), `packed_qo_len = g ≤ 8`, so `cta_tile_q = 16`.
3. **Uniform `kv_chunk_size` binary search (`PrefillBinarySearchKVChunkSize`):**
   - Binary-searches a **single** global `kv_chunk_size` (in pages, lower bound `min_kv_chunk_size = max(128 / page_size, 1U)` = `8` pages = `128` tokens at `Bc = 16`) such that:
     $$\sum_{i=0}^{B-1} \lceil \text{packed\_qo\_len}_i / \text{cta\_tile\_q} \rceil \cdot \lceil \text{kv\_len\_pages}_i / \text{mid} \rceil \le \text{max\_batch\_size\_if\_split}$$
   - Sets `split_kv = enable_cuda_graph || (low < max_kv_len)`. When `B > max_batch_size_if_split`, `low == max_kv_len`, so `split_kv = false`.
   - When `B = 4, H_kv = 8` on `Extreme_Outlier` (`[32768, 128, 128, 128]`), `max_batch_size_if_split = 9` leaves at most `9 - 3 = 6` chunks for the `32768`-token outlier while forcing uniform chunk size `kv_chunk_size_ptr_h[0] = kv_chunk_size * page_size`.
4. **Other planners in `scheduler.cuh`:**
   - `PrefillSM90Plan`, `TwoStageHolisticPlan`, and `MLAPlan` use `MinHeap` cost-balanced scheduling across SMs/clusters, but target Hopper SM90+ / holistic / MLA kernels rather than the portable FA2 `BatchPrefillWithPagedKVCacheKernel` path.

---

## 3. `decode.cuh` Findings (SIMT Substrate)

1. **Threadblock & tile geometry (`BatchDecodeWithPagedKVCacheDispatched`, `HEAD_DIM = 128`, FP16):**
   - `vec_size = 8`, `bdx = 16` (`16 * 8 = 128`).
   - `bdy = GROUP_SIZE`, `num_threads = 128`, `bdz = 128 / (16 * GROUP_SIZE)` (`8, 2, 1` for `g = 1, 4, 8`).
   - `tile_size_per_bdx = (GROUP_SIZE == 1) ? 4U : 1U`, giving `32` KV tokens/stage at `g = 1` and `8` KV tokens/stage at `g = 4, 8`.
2. **Memory & register invariants:**
   - `q_vec` is always held in FP32 registers (`vec_t<float, 8>`).
   - `cp.async` pipelines `K` and `V` through `num_stages_smem` SMEM stages; page table lookups (`paged_kv.page_size.divmod` + `protective_get_kv_offset`) are batched every `bdx = 16` iterations into `kv_offset_smem`.
   - `sync_state` (when `bdz > 1`, i.e., `g = 1, 4`) reuses the `K+V` SMEM buffer for `float st.o`, sizing `smem_kv_region = max(2 * num_stages_smem * ..., bdz * bdy * head_dim * sizeof(float))`.
3. **Why `UnifiedSimtSliceDevice` transfers cleanly:**
   - The inner loop only needs `(batch_idx, chunk_start, chunk_end)` and `(o_ptr, lse_ptr)`—everything from Q load through `cp.async` + `compute_qk` + `update_local_state` + `sync_state` is scheduling-agnostic.

---

## 4. `prefill.cuh` Findings (Tensor-Core `CTA_TILE_Q = 16` Substrate for M3B)

### 4.1 Launcher & Shared-Memory Sizing (`BatchPrefillWithPagedKVCacheDispatched`)
- **Grid:** `nblks(padded_batch_size, 1, num_kv_heads)` (`blockIdx.z` is `kv_head_idx`).
- **Block:** `nthrs(32, NUM_WARPS_Q, NUM_WARPS_KV)`.
- **SMEM / `NUM_MMA_KV` selection:**
  - Computes `num_ctas_per_sm = max_smem_per_sm >= 2 * (kFixedSmem + kMinValidMmaKV * kKVSmemPerMmaKV) ? 2 : 1` (targets 2 CTAs/SM when SMEM allows).
  - Selects the largest `NUM_MMA_KV` fitting `min(max_smem_per_sm / num_ctas_per_sm, max_smem_per_block_optin)` and `max_num_mma_kv_reg = 8 / NUM_MMA_Q`.
  - For `HEAD_DIM = 128`, FP16, `CTA_TILE_Q = 16`: `kKVShared = false`, `kVOSplitDispatch = false`, `kUseRepack = false`.

### 4.2 Exact Scheduling Seam Inside `BatchPrefillWithPagedKVCacheDevice`
1. **Input work mapping:**
   ```cpp
   if (block_valid_mask && !block_valid_mask[bx]) return;
   const uint32_t request_idx = request_indices[bx];
   const uint32_t qo_tile_idx = qo_tile_indices[bx];
   const uint32_t kv_tile_idx = kv_tile_indices[bx];
   ```
2. **Where the single-scalar chunk bottleneck lives:**
   ```cpp
   const uint32_t kv_chunk_size = *(params.kv_chunk_size_ptr);
   ...
   const uint32_t kv_start_idx = sub_if_greater_or_zero(
       kv_len + (qo_tile_idx * CTA_TILE_Q) / group_size, qo_len + window_left);
   const uint32_t max_chunk_size = partition_kv ? kv_chunk_size : kv_len - kv_start_idx;
   const uint32_t chunk_start =
       partition_kv ? min(kv_tile_idx * max_chunk_size + kv_start_idx, kv_len) : kv_start_idx;
   const uint32_t chunk_end =
       partition_kv ? min((kv_tile_idx + 1) * max_chunk_size + kv_start_idx, kv_len) : kv_len;
   ```
   All KV-loop bounds (`packed_page_iter_base`, `num_iterations`, `chunk_size`, `kv_idx_base`, `mask_iteration`, `window_iteration`) derive strictly from `(request_idx, qo_tile_idx, chunk_start, chunk_end)`.

3. **Important output/LSE addressing details for M3B Step 2:**
   - **Partial buffer base (`o_ptr_base`):**
     ```cpp
     DTypeO* o_ptr_base = partition_kv
         ? o + (o_indptr[request_idx] + kv_tile_idx) * o_stride_n + (kv_head_idx * group_size) * o_stride_h
         : o + o_indptr[request_idx] * o_stride_n + (kv_head_idx * group_size) * o_stride_h;
     ```
   - **Stride & LSE indexing at epilogue:**
     ```cpp
     const uint32_t num_kv_chunks =
         ceil_div(min(kv_len_safe, window_left + CTA_TILE_Q), kv_chunk_size);
     ```
     - `write_o_reg_gmem` uses `o_stride_n = partition_kv ? num_kv_chunks * o_stride_n : o_stride_n`.
     - `lse` is written at `(o_indptr[request_idx] + qo_idx * num_kv_chunks + kv_tile_idx) * num_qo_heads + qo_head_idx`.
     - **Decode simplification (`qo_len == 1`):** Because `qo_idx` is always `0` and `qo_tile_idx` is always `0` (for `g ≤ 16`), `qo_idx * num_kv_chunks == 0`. Thus both `O` and `lse` index simply to slot `o_indptr[request_idx] + kv_tile_idx`—**except** `num_kv_chunks` must be non-zero (safe as long as `kv_chunk_size > 0`), and if a custom 2D Merge-Path scheduler assigns variable split counts or arbitrary task slots `(out_slot)` / hybrid direct-vs-split writes, the thin wrapper only needs to replace those outer `chunk_start / chunk_end / o_ptr_base / lse_idx` calculations while leaving the entire MMA / `cp.async` / softmax / `write_o_reg_gmem` inner body **100% invariant**.

4. **Merge kernel compatibility (`VariableLengthMergeStates`):**
   - `BatchPrefillWithPagedKVCacheDispatched` calls `VariableLengthMergeStates(tmp_v, tmp_s, params.merge_indptr, o, lse, params.max_total_num_rows, params.total_num_rows, num_qo_heads, HEAD_DIM_VO, enable_pdl, stream)`.
   - For decode (`qo_len = 1` per request), `total_num_rows == batch_size`, and `merge_indptr` is identical in structure to `slot_indptr` (`length = R + 1`), meaning our existing `Host_MergePath`, `Host_MergePath_Snap`, `Dev_MergePath`, and `MergePathBoundaryFixupKernel` slot layouts map cleanly onto `prefill.cuh`.
