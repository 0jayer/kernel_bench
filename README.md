# From SpMV to PagedAttention: Load-Balanced Scheduling for Dynamic GPU KV-Cache Decode

> **Project Log, Technical Documentation & Session Handoff** (Updated: Dec 19, 2026)

## 1. Project Goal, Layer & Research Design

### What Layer We Work On
```text
[1] LLM Model (Qwen3-4B / Llama-3 weights & math)      ← Unchanged
[2] Pruning / Eviction Policy (Ada-KV, Twilight)       ← Unchanged (inputs/traces)
[3] Inference Engine (vLLM, SGLang, SparseEngine)      ← Unchanged (optional plugin in Phase 4)
[4] Attention Kernel  ├─ Memory layout & math loop     ← HELD FIXED (FlashInfer 0.7.6 exact code)
                      └─ CTA WORK SCHEDULER            ← ★ THIS PROJECT ★
```

* **Core Idea:** Dynamic KV-cache pruning (`Ada-KV`, `Twilight`) and continuous batching create wildly uneven `(request, kv_head)` lengths over scattered physical pages—structurally identical to **Sparse Matrix-Vector Multiplication (SpMV)**. We adapt classical SpMV schedulers (`Sort+LPT`, `Paged ELL`, and CPU/GPU `2D Merge-Path`) over **zero-copy `HND` paged KV storage** and **FlashInfer `0.7.6`'s invariant inner loops** (`decode.cuh` SIMT and `prefill.cuh` Tensor Core `CTA_TILE_Q = 16` + `MergeStates`), comparing against:
  * **FlashInfer** (`DecodePlanImpl` / `PrefillPlan` CPU dynamic planner)
  * **Tangram** (`Tangram_AOT` offline static split map)
  * **SparseEngine / SGLang** (`FixedGrid_SplitK` 3D grid)
  * **Classic SpMV baselines** (`Warp-per-Row`, `CTA-per-Row`, `Paged_ELL`, `Sort_LPT`)
* **4-Experiment Structure:**
  1. **Exp 1 — SpMV → PagedAttention Transfer & Breakdown** (`H2`) — **DONE**
  2. **Exp 2 — Controlled Scheduler Isolation at `g = 1` SIMT** (`H1a, H1b`, synthetic + real `ShareGPT` 93.5K + real `Qwen3-4B` 4K & `LongBench-v2` 10K–24.5K + Python `.plan()`) — **DONE**
  3. **Exp 3 — Modern GQA `g ∈ {1, 4, 8}`: SIMT Saturation & Tensor-Core `prefill.cuh` Scheduling** (`H3a, H3b`) — **NEXT**
  4. **Exp 4 — PyTorch CUDA Extension / `SparseEngine` Plugin & End-to-End `Qwen3-4B` Demo** — **OPTIONAL CAPSTONE**
* **Engineering Rule:** Reuse production NVIDIA/CUDA & FlashInfer headers (`cuSPARSE`, `cuBLAS`, `Thrust`, `CUB`, `NVBench`, `NVTX3`, `ncu`, `flashinfer 0.7.6`) so inner-loop microarchitecture remains strictly controlled.

---

## 2. Progress Snapshot (How Far We Are / How Much Is Left)

| Phase / Milestone | Status | Key Artifact / Result |
|---|---|---|
| **Phase 1:** 5 FP64 SpMV kernels + CG solver (`10` SuiteSparse matrices) | ✅ **Done** | Verified vs. `cuSPARSE` (`3.1e-16`–`1.23e-15` bwd err), `FORMAT_GUIDE.md` |
| **Step 0:** Python `sm_120` FlashInfer gate (`g ∈ {1,4,8}`, `Bc ∈ {1..64}`) | ✅ **Done** | 30/30 PASS (`max_err <= 0.00195`) |
| **M2.1:** C++ `kv_verify` & `sched_verify` parity gates | ✅ **Done** | 45/45 PASS (`max_err <= 0.00049`) |
| **M2.2:** Tier 1 `g=1` synthetic core sweep + `ncu` profiling | ✅ **Done** | 336/336 PASS (`results/kv_decode_tier1_g1.csv`, `ncu_m22_summary.csv`) |
| **M2.3:** Tier 2 baselines (`ELL`, `Warp`, `CTA`, `FixedGrid_SplitK`), `Bc`, pruning, wave-cap | ✅ **Done** | 318/318 PASS (`results/kv_decode_tier2_g1.csv`) |
| **Exp 2 Real Traces (4K):** Full `ShareGPT` (93.5K) + `Qwen3-4B` (`64` prompts `<=4K`) | ✅ **Done** | 168/168 PASS (`results/kv_decode_real_traces_g1.csv`, `real_traces_g1_summary.png`) |
| **Exp 2 Real Traces (LongBench-v2):** All 503 analyzed; `74` untruncated `10K–24.5K` via `Qwen3-4B` + `All503_131K` + honest L0 Tangram calibration | ✅ **Done** | 322 run + 28 VRAM-skipped (`results/kv_decode_longbench_g1.csv`, `longbench_v2_g1_summary.png`) |
| **Exp 2 Python `.plan()` Bridge:** Stock Python `flashinfer.plan()` timing (`g=1, 4`) | ✅ **Done** | `50–68 µs/layer` (`1.80–2.43 ms` per 36 layers) |
| **M3A (Exp 3A):** SIMT GQA saturation diagnostic (`decode.cuh`, `g ∈ {1,4,8}`, `ncu` + `Q_FP32`) | ⏳ **Next** | Pinpoint register/SFU/issue saturation + `max_grid_size: 72→288` |
| **M3B (Exp 3B):** Tensor-Core `prefill.cuh` (`CTA_TILE_Q=16`, `g ∈ {1,4,8}`) scheduling | ⏳ **Next** | Reuse `twilight_g4_qwen3_4b.trace` & `longbench_v2_twilight_g4_qwen3_4b.trace`! |
| **M4:** Synthesis, paper draft, optional PyTorch/`SparseEngine` E2E `Qwen3-4B` plugin | ⏳ **Pending** | Transfer matrix, selection guide, manuscript |

---

## 3. Hardware & Software Environment

* **Workstation:** Linux (`/home/ojayer/cuda_work`; local reference clone of SparseEngine at `~/Experiment/SparseEngine`)
* **GPU:** NVIDIA GeForce RTX 5060 Ti (`sm_120` Blackwell, 36 SMs, 2572 MHz boost, ~23.7 TFLOP/s FP32, ~0.37 TFLOP/s FP64, 47.4–94.9 TFLOP/s dense BF16/FP16 Tensor Core, 32 MiB L2, **448 GB/s** GDDR7 peak, **15,847 MiB** VRAM [~14,957 MiB free], no ECC)
* **System RAM:** **14 GiB** total (`~10 GiB` available, `15 GiB` swap) — keep CPU offloading disabled when VS Code is open.
* **Toolchain:**
  * CMake `>= 3.31`, CUDA Toolkit `13.1` (`V13.1.115`), C++17 / CUDA 17, `-DCMAKE_CUDA_ARCHITECTURES=120`
  * `.venv` (`uv`): `torch 2.14.1+cu130`, `flashinfer 0.7.6`, `ninja`, `transformers 5.27.1`, `datasets 5.2.0`, `huggingface-hub 2.7.0`, `tokenizers 0.23.3`, `pyarrow 26.0.1`
  * FlashInfer headers: `.venv/lib/python3.12/site-packages/flashinfer/data/` (`include/`, `cutlass/include/`, `spdlog/include/`)
  * HuggingFace cache (local override): `/home/ojayer/cuda_work/.hf_cache` (use `HF_HOME=/home/ojayer/cuda_work/.hf_cache HF_HUB_OFFLINE=1`; default system `HF_HOME` pointed to unwritable `/run/media/ojayer/11EFB8A608BB93BC/hf_cache`).
  * Cached HF assets (do **NOT** commit to Git):
    * `Qwen/Qwen3-4B` (BF16, `8.04 GB`, ungated, `36` layers, `H_qo=32`, `H_kv=8`, `D=128`, **`g=4` GQA**, `max_position_embeddings=40960`, `rope_type=default`)
    * `anon8231489123/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json` (`94,145` entries; canonical vLLM/SGLang/FlashInfer benchmark dataset)
    * `THUDM/LongBench-v2/data.json` (`503` prompts total)
  * `fast_matrix_market v1.7.6` and `NVIDIA/nvbench` (`main`, linked as `nvbench::nvbench`) via CMake `FetchContent`

---

## 4. Repository Structure

```text
/home/ojayer/cuda_work/
├── CMakeLists.txt                              # All Phase 1 + Phase 2 + Real/LongBench targets
├── include/
│   ├── check.cuh                               # CUDA/cuSPARSE/cuBLAS check macros
│   ├── csr_loader.hpp                          # Phase 1 canonical 0-based FP64 CSR loader + CpuRef
│   ├── spmv_kernels.cuh                        # Phase 1 umbrella header
│   ├── kernels/                                # csr_scalar, csr_vector, ell, sell_c_sigma, merge_csr
│   └── decode/
│       ├── unified_simt_inner.cuh              # UnifiedSimtSliceDevice (decode.cuh:445-620), MergeSplitSlotsKernel, MergePathBoundaryFixupKernel
│       ├── schedulers.cuh                      # Tier 1 + Tier 2 custom schedulers + 512-thread CUB BlockScan OnDeviceMergePathPlanKernel
│       └── trace_loader.hpp                    # Plain-text .trace file loader (request + group_varlen + offline ratios)
├── src/
│   ├── cusparse_bench.cu                       # Phase 1 NVBench SpMV (10 matrices x 7 algs)
│   ├── cg_bench.cu                             # Phase 1 cuBLAS + SpMV CG solver (5 SPD matrices)
│   ├── kv_verify.cu                            # M2.1a/b: FlashInfer SIMT + TC16 + Group Varlen parity
│   ├── sched_verify.cu                         # M2.1c: Custom Tier 1 scheduler parity (45/45 PASS)
│   ├── kv_decode_bench.cu                      # M2.2: Tier 1 g=1 synthetic NVBench (336 configs)
│   ├── kv_decode_tier2_bench.cu                # M2.3: Tier 2 baselines, Bc, pruning, wave-cap (318 configs)
│   ├── kv_decode_real_bench.cu                 # Exp 2: ShareGPT + Qwen3-4B (<=4K) real traces, B={4,16,64,256} (168 configs)
│   └── kv_decode_longbench_bench.cu            # Exp 2: LongBench-v2 (10K-24.5K + All503_131K) + honest L0 Tangram (350 configs)
├── scripts/
│   ├── summarize_results.py                    # Phase 1 CSV/Markdown merger
│   ├── run_ncu_m22.sh / parse_ncu_m22.py       # M2.2 18-config Nsight Compute runner & parser
│   ├── extract_real_traces.py                  # Extracts ShareGPT 256 sample + Qwen3-4B 4K AdaKV/Twilight traces
│   ├── analyze_sharegpt_full.py                # Tokenizes all 93,503 ShareGPT chats -> stratified 256 trace + plot
│   ├── visualize_traces.py                     # 4-panel trace overview (ShareGPT, AdaKV L18, Twilight L18, 36 layers)
│   ├── visualize_real_bench.py                 # 6-panel plots + tables for results/kv_decode_real_traces_g1.csv
│   ├── analyze_longbench_v2.py                 # Length inspection across all 503 LongBench-v2 prompts
│   ├── visualize_longbench_v2.py               # Domain/tag boxplot & log-rank curve for all 503 prompts
│   ├── extract_longbench_traces.py             # Qwen3-4B chunked-prefill capture on 74 untruncated <=24K prompts + All503_131K
│   ├── debug_vram.py                           # Per-prompt CUDA VRAM allocation/leak diagnostic
│   ├── bench_flashinfer_python_plan.py         # Stock Python flashinfer.plan() latency (g=1,4; B=4..256; 36L projection)
│   └── visualize_longbench_bench.py            # 6-panel plots + tables for results/kv_decode_longbench_g1.csv
├── traces/                                     # Plain-text integer length traces + overview PNGs
└── results/                                    # Verified CSVs, ncu summary, and benchmark PNG figures
```

---

## 5. Exact Build & Run Commands

```bash
# Build all targets
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j

# Phase 2 verification & synthetic benchmarks
./build/kv_verify
./build/sched_verify
./build/kv_decode_bench -a Bc=16 --csv results/kv_decode_tier1_g1.csv
sudo NCU_BIN="$(which ncu)" bash scripts/run_ncu_m22.sh
python3 scripts/parse_ncu_m22.py
./build/kv_decode_tier2_bench --csv results/kv_decode_tier2_g1.csv

# Exp 2 real-trace benchmarks & Python FlashInfer .plan() measurement
./build/kv_decode_real_bench --csv results/kv_decode_real_traces_g1.csv
.venv/bin/python scripts/visualize_real_bench.py
./build/kv_decode_longbench_bench --csv results/kv_decode_longbench_g1.csv
.venv/bin/python scripts/visualize_longbench_bench.py
.venv/bin/python scripts/bench_flashinfer_python_plan.py

# Real trace extraction (requires cached HF files in .hf_cache)
HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/home/ojayer/cuda_work/.hf_cache \
  .venv/bin/python scripts/extract_longbench_traces.py
```

---

## 6. Verified Literature & Codebase Audits

1. **FlashInfer `0.7.6` (`scheduler.cuh`, `decode.cuh`, `prefill.cuh`, `cascade.cuh`, `heap.h`):**
   * `DecodePlanImpl` (`scheduler.cuh:438`) calls `PartitionPagedKVCacheBinarySearchMinNumPagePerBatch`. When `batch_size * H_kv > max_grid_size` (`72` on 36-SM RTX 5060 Ti at `g=1`), `new_batch_size == batch_size` and **`split_kv = false`** — verified directly from upstream `scheduler.cuh` source.
   * At `g=1`, `tile_size_per_bdx=4` (`SMEM=37,888 B`, `max_grid_size=72`). At `g ∈ {4,8}`, `tile_size_per_bdx=1`, quadrupling `max_grid_size` (~288) and triggering aggressive Split-K splitting in M3A.
   * `decode.cuh:766` & `prefill.cuh:5209` write `DTypeO* tmp_v` (**`260 B`/QO head** = FP16 `D=128` + FP32 `lse`, `32.5×` over 8 B FP64 SpMV, scaling as **`g × 260 B`** under GQA). `MinHeap` (`heap.h`) is SM90-only.
   * `UnifiedSimtSliceDevice` faithfully extracts `decode.cuh:445-620` (confirmed via `ncu`: identical `37,888 B` SMEM and `99.5%–99.98%` warp eff). `Sort_LPT` and `Warp_per_Row` use a warp-local `kTile=4` register loop (no `cp.async`/SMEM) because 4 independent warps cannot execute CTA-wide `block.sync()`.
   * `MergePathBoundaryFixupKernel` vs. `InKernelMergePathDecodeKernel` boundary math verified free of off-by-one bugs (`d1 == w_end` edge case writes directly to `O`, next CTA skips `r`, fixup sees `c_first == c_last`).
2. **SparseEngine (`arXiv:2609.39068v2` PDF + local `~/Experiment/SparseEngine/src`):**
   * Verified via `grep`: **zero** occurrences of `merge_path`, `mergepath`, or `sort_lpt` in `SparseEngine/src`.
   * Decode attention (`operators/decode_attention.py`, `operators/flashinfer_decode_state.py`, `kernels/triton/paged_flash_decoding.py`) delegates exclusively to stock `flashinfer.BatchDecodeWithPagedKVCacheWrapper` or Triton `fixed_grid_flash_decode_stage2`.
   * Table 14 (p. 27): On uniform 128K SnapKV (`B=16`), SparseEngine beats Tangram overall (`10.0 vs. 15.0 ms/step`) via `Other Compute` (`3.83 vs. 9.24 ms`), while **`Attention` is virtually tied (`5.02 vs. 5.13 ms`, ~50% of step)**.
   * Appendix C.1 (p. 21): Even on 80 GB H100s, SparseEngine middle-truncated LongBench-v2 at **`130,944` tokens**.
3. **Dataset Usage Across Literature:**
   * **FlashInfer:** `ShareGPT_V3_unfiltered_cleaned_split.json` + synthetic `Variable` (`512–2048`) + `32K` prefix.
   * **Ada-KV / Twilight:** LongBench v1 (mean `6,711` tokens) + RULER (`Twilight` on 32k/128k).
   * **Tangram:** Multi-turn (`SCBench`, `LoCoMo`, `Realtalk`), calibrating offline on 50 pilot samples (`α=2`).
   * **SparseEngine:** LongBench v1 + LongBench v2 (`130,944` cap) + agent replays.
4. **Methodology Caveats to State Honestly in the Paper:**
   * **`Tangram_AOT` at `B >= 16` (`g=1`):** Under `N_CTA = 72`, `72 / R < 1` forces `static_splits_per_row[r] = 1`, collapsing Tangram to unsplit `CTA_per_Row`. Adding `B = 4, 8` enabled genuine static splitting (`52–128` split slots). In `kv_decode_real_bench.cu`, Tangram accidentally received *oracle* head ratios from the evaluated layer; **`kv_decode_longbench_bench.cu` fixed this** via honest offline Layer-0 pilot-half calibration evaluated on held-out prompts at `L12` (`AdaKV`) / `L06` (`Twilight`).
   * **Wave-cap vs. SM-cap (`kv_decode_tier2_bench.cu`):** `bench_sm_cap_sweep` sets `max_persistent_ctas = 36 vs. 72` (1 vs. 2 CTAs/SM), while **all 36 physical SMs and full 448 GB/s DRAM remain active**. Report accurately as a **persistent wave/partition-cap sweep**, not an 18-SM hardware partition.
   * **`InKern` vs. `Dev` gap at `B = 256`:** `Dev_MergePath` launches `~2,192` short-lived task CTAs (plus a `~6–7 µs` planner kernel), whereas `InKern_MergePath` launches **`72` persistent CTAs** looping over rows—so `InKern`'s `14–85 µs` edge over `Dev` combines zero sync **plus** persistent multi-row fusion.
   * **Random FP16 `Q, K, V` values:** Standard kernel benchmarking practice (attention kernel latency depends only on shapes, page table, and `seq_lens`, not FP16 values). Real traces supply real `seq_lens` (not end-to-end model `tok/s` yet).

---

## 7. Real Trace Statistics Extracted (`traces/`)

| Trace File | Source / Model | Rows / Scope | Min | p50 | p95 | Max | Mean | CV |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `sharegpt_qwen3.trace` | `ShareGPT_V3` random sample | `256` reqs | 68 | 1,637 | 2,322 | 4,325 | 1,446.1 | 0.51 |
| `sharegpt_full_stratified256.trace` | Full `ShareGPT_V3` (`n=92,219 >=64` of `93,503`) | `256` stratified | 74 | 1,710 | 2,411 | 4,614 | 1,477.4 | 0.53 |
| `adakv_qwen3_4b.trace` | `Qwen3-4B` (`<=4K`, 25% keep, 36L) | `L12` (`64×8`) | 74 | 562 | 1,912 | 2,863 | 734.5 | 0.69 |
| `twilight_g1_qwen3_4b.trace` | `Qwen3-4B` (`<=4K`, top-`p=0.90`, `g=1`) | `L06` (`64×8`) | 16 | 101 | 894 | 1,739 | 232.5 | 1.38 |
| `twilight_g4_qwen3_4b.trace` | `Qwen3-4B` (`<=4K`, top-`p=0.90`, `g=4` union) | `L06` (`64×8`) | 16 | 398 | 1,576 | 2,586 | 530.2 | 0.94 |
| `longbench_v2_all503_131k.trace` | All `503` `LongBench-v2` (capped `130,944`) | `503` reqs | 10,154 | 99,527 | 130,944 | 130,944 | 86,686.6 | — |
| `longbench_v2_req_qwen3.trace` | All `74` untruncated `LongBench-v2 <=24K` | `74` reqs | 10,154 | 17,830 | 24,195 | 24,576 | 17,842.4 | — |
| `longbench_v2_adakv_qwen3_4b.trace` | `Qwen3-4B` (`74` untruncated `<=24K`, 25% keep) | `L12` (`74×8`) | 974 | 4,459 | 8,269 | 9,465 | 4,460.6 | — |
| `longbench_v2_twilight_g1_qwen3_4b.trace` | `Qwen3-4B` (`74` untruncated `<=24K`, `g=1`) | `L06` (`74×8`) | 19 | 279 | 2,916 | 4,883 | 645.4 | **257× span** |
| `longbench_v2_twilight_g4_qwen3_4b.trace` | `Qwen3-4B` (`74` untruncated `<=24K`, `g=4` union) | `L06` (`74×8`) | 30 | 637 | 3,878 | 5,593 | 1,157.2 | **186× span** |

* **Key empirical findings from `Qwen3-4B` traces:**
  * **Full `ShareGPT_V3` (`n=93,503`):** `>=4096`: `0.28%`, `>=8192`: `0.06%`, `>=16384`: `0.02%` (moderate chat skew, peak near ~2K from 2023 context limits).
  * **Full `LongBench-v2` (`n=503`):** `min=9,999`, `p50=99,446`, `p90=515,035`, `max=4,163,734` (`28` `<=16K`, `78` `<=24K`, `116` `<=32K`).
  * **GQA union coarsening (`Twilight`):** `g=4` inflates active tokens **`1.79×–2.52×`** over `g=1` (`L18` 4K: `349.4 vs. 138.8`; `L06` 24K: `1157.2 vs. 645.4`)—directly confirming Twilight Appendix F on real `Qwen3-4B` weights.
  * **Cross-layer drift (`Twilight`):** `L06` mean is `645.4` (`g=1`) vs. `L18` mean `50.6` (**`12.8×`** shift across layers!).

---

## 8. Key Results Summary (Phases 1 & 2 Complete, `g = 1`)

### Phase 1 (FP64 SpMV + CG, RTX 5060 Ti 448 GB/s Peak)
* `ELL` hit `93.7%` DRAM peak (`1.105×` vs. cuSPARSE) on `parabolic_fem`, OOM'd on `webbase-1M` (`~52.5 GiB`).
* `SELL_C_Sigma` (`C=32, σ=4096`) hit `112.77 GFLOP/s` (`1.866×` vs. cuSPARSE) on `rma10` and `93.8%` DRAM peak on `thermal2`, collapsed to `2–4%` on hub rows (`webbase-1M`), resolved by `Merge_CSR` (`29.71 GFLOP/s`).
* Wrong-format CG penalty: **`2.2×–3.6×`** slowdowns.

### Phase 2 Synthetic (`kv_decode_tier1_g1.csv`, `kv_decode_tier2_g1.csv`, `ncu_m22_summary.csv`)
* **Peak efficiency:** `InKern_MergePath` reached **`420.89 GB/s` (`93.94%`)** in NVBench and **`96.01%` DRAM peak** in `ncu` (`SM_Imbal_MaxAvg = 1.003`, `MergeStates` traffic `0.02%–0.06%`).
* **FlashInfer 36-SM split cliff:** `split_kv = 0` for all `B >= 16` (`128 > 72`), causing `SM_Imbal_MaxAvg = 3.802` (`21.16×` max/min, `76.4%` DRAM peak) on `Extreme_Outlier B=16`. `InKern_MergePath` ran **`1.29×–1.33×` faster** on `Extreme_Outlier`, **`1.23×` faster** on `Twilight_Dynamic (B=16, Dynamic)`, and **`1.37×–1.48×` faster** at `Bc = 4 / 1`.
* **CPU planning vs. GPU:** At `B = 256` Group Varlen, C++ `Host_MergePath` spent `~82–90 µs` planning + `~13–14 µs` D2H/H2D (`CUDAGraph_OK=0`) vs. `Dev_MergePath`'s **`6.24–7.62 µs`** GPU planner (`CUDAGraph_OK=1`).
* **H2 SpMV transfer vs. breakdown:** `Sort_LPT` collapsed to **`6.4%` DRAM peak (`5.0 ms` vs. `0.36 ms`)** on `Extreme_Outlier`; `Paged_ELL` suffered **`4.14×–51.36×` metadata bloat** with zero speedup; `FixedGrid_SplitK` matched on outliers but lost on `Uniform` / `Zipf` due to dead CTAs.
* **H1a snapping at `g=1`:** `Host_MergePath_Snap` trimmed split slots but yielded `<1–6 µs` gains (merge traffic only `20–73 KB`). Re-tested at `g=8` (`8×` larger merge volume) in M3B.
* *(Note on `ncu` on `sm_120`: `dram__bytes_read/write.sum` reported 0; `dram__bytes.sum` captured exact totals. `MergeStates` had `50%` warp eff from `kBdx=16` half-warp launches.)*

### Exp 2 Real Traces (`kv_decode_real_traces_g1.csv` — 168/168 PASS, `MaxErr <= 2.1e-4`)
* **`AdaKV_Real` (`<=4K`):** `InKern_MergePath` fastest at `B = 4, 16, 64` (**`1.22×`**, **`1.16×`**, **`1.02×`** vs. `FlashInfer_Cxx Dynamic`).
* **`Twilight_Real` (`<=4K`):** `InKern_MergePath` **`1.37×` faster** (`51.9 vs. 71.3 µs`) and `Dev_MergePath` **`1.29×` faster** (`55.4 µs`) at `B = 16` (`66.8%` vs. `48.7%` BW). At tiny `B = 4` (`8,565` tokens), `Tangram_AOT` (`20.6 µs`) edged `InKern` (`24.7 µs`, `~4 µs` fixup overhead).
* **`ShareGPT_Real` (`93.5K` stratified):** `InKern_MergePath` #1 at every `B` (`B=4`: `1.18×`, `B=16`: `1.08×`, `B=64`: `1.04×`, `B=256`: `93.4%` BW).

### Exp 2 LongBench-v2 (`kv_decode_longbench_g1.csv` — 322 run + 28 skipped, `MaxErr <= 1.21e-4`) & Python `.plan()`
* **`InKern_MergePath` beat *both* C++ `FlashInfer_Cxx` Dynamic and honestly-calibrated `Tangram_AOT` on 22/23 points** (sole exception: tiny `LBv2_Twilight B=4`: `38.9 vs. 35.7 µs`):
  * **`LBv2_AdaKV (B=4)`:** `InKern` `216.6 µs` (`86.0%` BW) vs. `Tangram` `251.9 µs` (`73.9%`, **`1.163×`**) and `FlashInfer` `222.2 µs` (`1.026×`).
  * **`LBv2_Twilight (B=16)`:** `InKern` `119.8 µs` (`79.1%` BW) vs. `Tangram` `138.9 µs` (`68.3%`, **`1.159×`**) and C++ `FlashInfer` `146.8 µs` (`64.6%`, **`1.225×`**).
  * **`LBv2_All503_131K (B=16)`:** `InKern` hit **`425.7 GB/s` (`95.02%` of peak)** (`B=32, 64` skipped: `B=64` requires `~21.2 GiB > 15.48 GiB`).
  * **`Sort_LPT`:** Collapsed to **`0.06×–0.54×` (`2×–16×` slower)** at `B=4, 8, 16`.
* **Honest Tangram Takeaway:** At `g=1` on 36 SMs, Tangram's static AOT idea IS solid on balanced/large-$B$ regimes (within `1–4%` of `InKern`, `86–94%` BW) and beats CPU-planned FlashInfer on `LBv2_Twilight`. `InKern_MergePath` matches/beats Tangram **with zero offline calibration and zero pilot tuning**, while pulling `1.16×–1.30×` ahead on skew/mismatch.
* **Stock Python `flashinfer.plan()` (`bench_flashinfer_python_plan.py`):**
  * `g=1 (SIMT)`: `plan_only = 42.2–48.0 µs/layer` (`1.52–1.73 ms/36L`), **`D2H+plan = 50.1–57.9 µs/layer` (`1.80–2.08 ms/36L`)**
  * `g=4 (TC)`: `plan_only = 43.6–54.5 µs/layer` (`1.57–1.96 ms/36L`), **`D2H+plan = 51.2–67.5 µs/layer` (`1.84–2.43 ms/36L`)**
  * *(Bridges our pure C++ `~8 µs/layer` timing directly to Tangram Table 1's `15–20%` Python serving-stack cost!)*

---

## 9. Problems Faced & Exact Solutions (Debugging Log)

1. **`HF_HOME` permission denied (`/run/media/ojayer/...`):** Overrode with `HF_HOME=/home/ojayer/cuda_work/.hf_cache HF_HUB_OFFLINE=1`.
2. **`device_map="cuda"` required `accelerate` + `torch_dtype` deprecated:** Replaced with `dtype=torch.bfloat16` and `.to("cuda")`.
3. **`extract_longbench_traces.py` OOM #1 (`1.16 GiB` in `lm_head`):** `Qwen3ForCausalLM.forward` projected vocab logits for all chunk tokens (`4096 × 151,936`). Fixed by calling `model.model(...)` + `model.lm_head(last_hidden_state[:, -1:, :])` on only 1 token (`~300 KB`).
4. **`DynamicCache(offloading=True)` crashed VS Code (`14 GiB` system RAM):** CPU offload (`~4.4 GiB`) + weight load (`~8 GiB`) + VS Code (`~4 GiB`) triggered Linux OOM killer. Fixed by keeping `offloading=False`, adding `gc.collect()`, `chunk_size=1024`, and capping untruncated prompts at `<= 24,576` tokens (`74` prompts).
5. **`extract_longbench_traces.py` OOM #2 (`~3 GiB` dense causal mask fallback):** Registering custom `attn_implementation="longbench_capture"` stopped `create_causal_mask` from recognizing SDPA, forcing naive math attention. Fixed by keeping `attn_implementation="sdpa"`, wrapping `ALL_ATTENTION_FUNCTIONS["sdpa"]`, and broadcasting `Q` instead of calling `repeat_kv(key)`.
6. **`extract_longbench_traces.py` OOM #3 (`14.21 GiB` cross-prompt Python reference leak):** Pinpointed via `scripts/debug_vram.py` (showed clean `11.23 GiB` peak). Line `_ = model.model(..., cache=past_kv)` never deleted `_`, so `_.cache` held the **entire previous prompt's ~3 GiB KV cache** while allocating the next prompt's KV cache. Fixed with `dec_out = ...; del dec_out` → peak dropped to **`11.41 GiB`** across all 74 prompts.
7. **`Qwen3-4B` prompt formatting & `transformers 5.27` deprecation:** Inspected `Qwen3Model.forward` directly (`cache=` replaces `past_key_values=`, `DynamicCache(config=model.config)`, `max_position_embeddings=40960` native). Formatted `LongBench-v2` with `choice_A..D` + `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` matching SparseEngine C.1.
8. **`visualize_real_bench.py` `BWUtil` scaling bug:** NVBench CSV stores `BWUtil` as decimal (`0.859` instead of `85.9%`). Fixed parser (`v * 100.0 if v <= 1.5 else v`) and raised `ylim(0, 1.68)`.
9. **`visualize_longbench_bench.py` empty ticks:** `LBv2_All503_131K` writes skipped `B=32,64` rows as `NaN` in CSV; filter `.notna()` if hiding empty ticks, or label `OOM (>16 GB)`.

---

## 10. Immediate Next Steps (Next Session Start Here)

1. **Milestone 3A — SIMT GQA Saturation Diagnostic (`decode.cuh`, `g ∈ {1, 4, 8}`) [H3a]:**
   * Inspect `src/kv_verify.cu` first to confirm `PrefillPlan` / `prefill.cuh` wiring.
   * Benchmark SIMT `decode.cuh` schedulers across `g ∈ {1, 4, 8}` and run `ncu` (`regs/thread`, local spills, SFU `exp2f` / math-pipe stalls, issue-slot utilization, `dram__throughput`, `Q_FP32` true/false ablation).
   * Check FlashInfer’s occupancy jump (`tile_size_per_bdx: 4→1`, `max_grid_size: 72→~288`) and use real kernel occupancy (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`) for `Tangram_AOT`.
2. **Milestone 3B — Production Tensor-Core Scheduling (`prefill.cuh`, `CTA_TILE_Q = 16`, `g ∈ {1, 4, 8}`) [H3b]:**
   * Wire `PrefillPlanInfo`-compatible schedules driving unmodified `BatchPrefillWithPagedKVCacheDispatched<..., CTA_TILE_Q=16, ...>` + `VariableLengthMergeStates` for `FlashInfer_PrefillPlan`, `Tangram_AOT`, unsplit `Sort_LPT`, `Host_MergePath`, `Host_MergePath_Snap`, and `Dev_MergePath` (via parallel `OnDeviceMergePathPlanKernel`).
   * Evaluate on synthetic skew **plus** our real `g = 4` traces (`traces/twilight_g4_qwen3_4b.trace`, `traces/longbench_v2_twilight_g4_qwen3_4b.trace`, `traces/adakv_qwen3_4b.trace`, `traces/longbench_v2_adakv_qwen3_4b.trace`)!
   * Directly test whether **`8×` Split-K contraction traffic (`2,080 B/slot` at `g = 8`)** makes `Host_MergePath_Snap` / thresholded `Dev_MergePath` beat blind Merge-Path.
3. **Milestone 4 — Paper Draft & Optional Real-Model E2E Plugin:**
   * Compile the SpMV-to-PagedAttention transfer matrix, SIMT & Tensor-Core scheduler selection guide, and full manuscript (remembering to label Panel 6 batch sizes explicitly and report wave-cap sweep accurately).
   * Optional capstone: wrap `InKern_MergePath` / `Dev_MergePath` TC16 into a pip-installable PyTorch CUDA extension (or `SparseEngine` `DecodeAttentionProvider`) and benchmark end-to-end `Qwen/Qwen3-4B` decode `tok/s` on RTX 5060 Ti.