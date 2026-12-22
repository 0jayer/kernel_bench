# From SpMV to PagedAttention: Load-Balanced Scheduling for Dynamic GPU KV-Cache Decode

> **Project Documentation, Reproducible Quickstart & Full Session Handoff** (Updated: Dec 22, 2026)

Dynamic KV-cache pruning (`Ada-KV`, `Twilight`) and mixed-length continuous batching create wildly uneven `(request, kv_head)` lengths over scattered physical pages—structurally identical to **Sparse Matrix-Vector Multiplication (SpMV)**. This repository adapts classical SpMV load-balancing schedulers (`Sort+LPT`, `Paged ELL`, and CPU/GPU `2D Merge-Path`) over **zero-copy `HND`/`NHD` paged KV storage** while holding **FlashInfer `0.7.6`'s inner loops completely fixed** (`decode.cuh` SIMT and `prefill.cuh` Tensor-Core `CTA_TILE_Q = 16`).

It includes:
1. Full controlled **C++ / NVBench / Nsight Compute (`ncu`)** studies across Phase 1 (FP64 SpMV + CG), Exp 1–2 (`g = 1` SIMT + real `ShareGPT` / `Qwen3-4B` / `LongBench-v2` traces), Exp 3A (GQA SIMT `decode.cuh`), Exp 3B (GQA Tensor-Core `prefill.cuh`), and a **36-layer `Qwen3-4B` replay**.
2. A **pip-installable PyTorch CUDA extension (`kv_sched`)** with a drop-in FlashInfer-compatible wrapper (`MergePathDecodeWrapper`) that supports `FP16`/`BF16`, `HND`/`NHD`, dynamic SM scaling, and **full-step `torch.cuda.CUDAGraph`**.
3. A **live `Qwen/Qwen3-4B` paged-KV decode engine (`examples/live_qwen3_engine.py`)** proving **`+18.1%` real end-to-end `tok/s`** (`+15.5%` even vs. FlashInfer's CUDA Graph mode) with **`cos = 0.999998`** logit parity and **`100.0%` top-1 agreement** at `32K` context.

---

## Quickstart: Install & Test `kv_sched` in 3 Commands

Requires an NVIDIA GPU (`sm_80+` Ampere/Ada/Hopper/Blackwell), CUDA Toolkit, PyTorch, `flashinfer-python`, `transformers`, and `ninja`.

```bash
# 1) Build & install the PyTorch CUDA extension (auto-discovers FlashInfer headers in your active env)
uv pip install -e . --no-build-isolation --python .venv/bin/python
# (or with pip: pip install -e . --no-build-isolation)

# 2) Verify numerical parity (FP16/BF16, HND/NHD, page_size 1/16, g=1/4/8, CUDAGraph replay)
.venv/bin/python tests/test_kv_sched.py

# 3) Run live Qwen/Qwen3-4B quality & throughput comparison (sdpa vs flashinfer vs kv_sched)
HF_HUB_OFFLINE=1 HF_HOME=/home/ojayer/cuda_work/.hf_cache \
  .venv/bin/python examples/live_qwen3_engine.py --mode verify

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
HF_HUB_OFFLINE=1 HF_HOME=/home/ojayer/cuda_work/.hf_cache \
  .venv/bin/python examples/live_qwen3_engine.py --mode bench --long-len 32768 --batch-size 16 --max-new-tokens 64
```

### Python API (`kv_sched`)
```python
import kv_sched

# Direct CUDAGraph-safe paged decode (supports FP16/BF16, HND/NHD, head_dim in {64, 128})
out = kv_sched.paged_decode(
    q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len,
    kv_layout="NHD",  # or "HND"
)

# Drop-in replacement for flashinfer.BatchDecodeWithPagedKVCacheWrapper (zero CPU planning!)
wrapper = kv_sched.MergePathDecodeWrapper(
    float_workspace, kv_layout="NHD", use_cuda_graph=True,
    paged_kv_indptr_buffer=indptr_buf,
    paged_kv_indices_buffer=indices_buf,
    paged_kv_last_page_len_buffer=last_len_buf,
)
wrapper.plan(indptr, indices, last_len, num_qo_heads=32, num_kv_heads=8, head_dim=128, page_size=16,
             q_data_type=q.dtype, kv_data_type=k_cache.dtype)
out = wrapper.run(q, (k_cache, v_cache))
```

---

## 1. Research Design & Layer Isolation

```text
[1] LLM Model (Qwen3-4B / Llama-3 weights & math)      ← Unchanged
[2] Pruning / Eviction Policy (Ada-KV, Twilight)       ← Unchanged (inputs/traces)
[3] Inference Engine (vLLM, SGLang, SparseEngine)      ← Unchanged (optional adapter)
[4] Attention Kernel  ├─ Memory layout & math loop     ← HELD FIXED (FlashInfer 0.7.6 exact code)
                      └─ CTA WORK SCHEDULER            ← ★ THIS PROJECT ★
```

* **Baselines compared:**
  * **FlashInfer `0.7.6`** (`DecodePlanImpl` / `PrefillPlan` CPU dynamic planner, and `BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True)`)
  * **Tangram** (`Tangram_AOT` offline static split map calibrated honestly on Layer-0 pilot half)
  * **SparseEngine / SGLang** (`FixedGrid_SplitK` 3D grid)
  * **Classic SpMV schedulers** (`Warp-per-Row`, `CTA-per-Row`, `Paged_ELL`, `Sort_LPT`)
* **Our adapted schedulers:**
  * `Host_MergePath` / `Host_MP_TC` (CPU 2D Merge-Path, blind & page-snapped)
  * `Dev_MergePath` / `Dev_MP_TC` (512-thread CUB `BlockScan` GPU planner, `CUDAGraph_OK = 1`)
  * `InKern_MergePath` (fused persistent SIMT single-launch kernel with `O(1)` boundary fixup, `CUDAGraph_OK = 1`)

---

## 2. Progress Snapshot

| Phase / Milestone | Status | Key Artifact / Result |
|---|---|---|
| **Phase 1:** 5 FP64 SpMV kernels + CG solver (`10` SuiteSparse matrices) | ✅ Done | Verified vs. `cuSPARSE` (`3.1e-16`–`1.23e-15` bwd err) |
| **Step 0:** Python `sm_120` FlashInfer gate (`g ∈ {1,4,8}`, `Bc ∈ {1..64}`) | ✅ Done | `30/30` PASS (`max_err <= 0.00195`) |
| **M2.1:** C++ `kv_verify` & `sched_verify` parity gates | ✅ Done | `45/45` PASS (`max_err <= 0.00049`) |
| **M2.2:** Tier 1 `g=1` synthetic sweep + `ncu` | ✅ Done | `336/336` PASS (`kv_decode_tier1_g1.csv`, `ncu_m22_summary.csv`) |
| **M2.3:** Tier 2 baselines (`ELL`, `Warp`, `CTA`, `FixedGrid_SplitK`), `Bc`, pruning, wave-cap | ✅ Done | `318/318` PASS (`kv_decode_tier2_g1.csv`) |
| **Exp 2 Real (4K):** Full `ShareGPT` (93.5K) + `Qwen3-4B` (`<=4K`) | ✅ Done | `168/168` PASS (`kv_decode_real_traces_g1.csv`) |
| **Exp 2 Real (LongBench-v2):** `74` untruncated `10K–24.5K` + `All503_131K` + honest L0 Tangram | ✅ Done | `322` run + `28` VRAM-skipped (`kv_decode_longbench_g1.csv`) |
| **Exp 2 Python `.plan()` Bridge:** Stock Python `flashinfer.plan()` timing | ✅ Done | `50.1–57.9 µs/L` (`g=1`), `51.2–67.5 µs/L` (`g=4`, `1.84–2.43 ms/36L`) |
| **M3A (Exp 3A):** SIMT GQA (`decode.cuh`, `g ∈ {1,4,8}`): sweep + `ncu` + `Q_FP32` + `Snap` | ✅ Done | `270/270` PASS (`kv_decode_m3a_simt_gqa.csv`, `ncu_m3a_summary.csv`, `m3a_simt_gqa_summary.png`) |
| **M3B (Exp 3B):** Tensor-Core `prefill.cuh` (`CTA_TILE_Q=16`, `g ∈ {1,4,8}`) + `ncu` | ✅ Done | `540/540` PASS (`kv_decode_m3b_tc_gqa.csv`, `ncu_m3b_summary.csv`, `m3b_tc_gqa_summary.png`, `FLASHINFER_AUDIT.md`) |
| **Plan A (36L Replay):** Real `Qwen3-4B` non-attn + 36L (`L0..L35`) attn+plan replay | ✅ Done | `qwen3_4b_non_attn.csv`, `qwen3_4b_36layer_attn.csv`, `qwen3_4b_e2e_summary.png` |
| **PyTorch Extension (`kv_sched`):** pip-installable C++20/CUDA op + `MergePathDecodeWrapper` | ✅ Done | `tests/test_kv_sched.py` `6/6` PASS (`FP16`/`BF16`, `HND`/`NHD`, `CUDAGraph`) |
| **Live `Qwen3-4B` Engine:** End-to-end real generation (`16K` & `32K` skewed `B=16`, `BF16`) | ✅ Done | **`+18.1%` `tok/s`** vs. `FI_Eager`, **`+15.5%`** vs. `FI_Graph`, `cos=0.999998`, `100%` top-1 |
| **M4 (Optional / Final):** Paper manuscript draft; optional isolated `SparseEngine` venv run | ⏳ Next | Transfer matrix, selection guide, manuscript |

---

## 3. Hardware & Software Environment

* **GPU:** NVIDIA GeForce RTX 5060 Ti (`sm_120` Blackwell, `36` SMs, `2572 MHz` boost, `~23.7 TFLOP/s` FP32, `47.4–94.9 TFLOP/s` BF16/FP16 TC, `32 MiB` L2, **`448 GB/s` GDDR7 peak**, **`15,847 MiB` VRAM** [`15.48 GiB` usable])
* **System RAM:** **`14 GiB`** (`~10 GiB` available, `15 GiB` swap)
* **Toolchain:**
  * CMake `>= 3.31`, CUDA Toolkit `13.1` (`V13.1.115`), C++17 (CMake benchmarks) / **C++20** (PyTorch `2.14` extension)
  * `.venv` (`uv`): `torch 2.14.1+cu130`, `flashinfer 0.7.6`, `ninja`, `transformers 5.27.1`, `datasets 5.2.0`, `huggingface-hub 2.7.0`, `tokenizers 0.23.3`, `pyarrow 26.0.1`
  * HuggingFace cache (local override, **NOT** committed): `HF_HOME=/home/ojayer/cuda_work/.hf_cache HF_HUB_OFFLINE=1`
  * Cached HF assets: `Qwen/Qwen3-4B` (BF16, `8.04 GB`, `36` layers, `H_qo=32`, `H_kv=8`, `D=128`, `g=4`), `ShareGPT_V3_unfiltered_cleaned_split.json`, `THUDM/LongBench-v2/data.json`
  * Local reference clone: `~/Experiment/SparseEngine` (separate from this repo)

---

## 4. Repository Structure

```text
/home/ojayer/cuda_work/
├── CMakeLists.txt                              # Phase 1 + Phase 2 + M3A + M3B + Plan A targets
├── setup.py                                    # Auto-discovers FlashInfer headers; builds kv_sched._C (C++20)
├── FLASHINFER_AUDIT.md                         # Verified source audit of FlashInfer 0.7.6 scheduler/decode/prefill
├── csrc/
│   └── kv_sched_torch.cu                       # PyTorch CUDA op (FP16/BF16, HND/NHD, D={64,128}, dynamic SMs)
├── python/kv_sched/
│   └── __init__.py                             # MergePathWorkspace, paged_decode, MergePathDecodeWrapper
├── tests/
│   └── test_kv_sched.py                        # 6/6 PyTorch SDPA parity + CUDAGraph replay tests
├── examples/
│   └── live_qwen3_engine.py                    # Real Qwen3-4B paged-KV engine (--mode verify / --mode bench)
├── include/
│   ├── check.cuh / csr_loader.hpp / spmv_kernels.cuh / kernels/
│   └── decode/
│       ├── unified_simt_inner.cuh              # UnifiedSimtSliceDevice, MergeSplitSlotsKernel, MergePathBoundaryFixupKernel
│       ├── unified_tc_inner.cuh                # UnifiedTcSliceDevice, UnifiedTcTaskKernel, UnifiedTcTaskDispatched (M3B)
│       ├── schedulers.cuh                      # Tangram, Host_MP, Host_MP_Snap, Dev_MP BlockScan, InKern_MP, Tier 2
│       └── trace_loader.hpp                    # Plain-text .trace loader (36 layers)
├── src/
│   ├── cusparse_bench.cu / cg_bench.cu         # Phase 1 SpMV + CG
│   ├── kv_verify.cu / sched_verify.cu          # M2.1 parity gates
│   ├── kv_decode_bench.cu                      # M2.2 Tier 1 g=1 synthetic NVBench
│   ├── kv_decode_tier2_bench.cu                # M2.3 Tier 2 baselines, Bc, pruning, wave-cap
│   ├── kv_decode_real_bench.cu                 # Exp 2 ShareGPT + Qwen3-4B (<=4K)
│   ├── kv_decode_longbench_bench.cu            # Exp 2 LongBench-v2 (10K-24.5K + All503_131K)
│   ├── kv_decode_gqa_simt_bench.cu             # M3A SIMT GQA g={1,4,8}
│   ├── kv_m3a_qfp32_check.cu                   # M3A Q_FP32 ablation
│   ├── kv_m3a_snap_check.cu                    # M3A Snap ablation
│   ├── kv_m3b_prefill_probe.cu                 # M3B Step 1: unmodified PrefillPlan + TC16 probe
│   ├── kv_m3b_tc_verify.cu                     # M3B Step 2: 45/45 parity gate for TC16 2D Merge-Path
│   ├── kv_decode_gqa_tc_bench.cu               # M3B Step 3: 540-point Steady+Dynamic TC16 NVBench sweep
│   └── kv_decode_36layer_bench.cu              # Plan A Step A2: 36-layer (L0..L35) Qwen3-4B attn+plan replay
├── scripts/
│   ├── run_ncu_m22.sh / parse_ncu_m22.py       # M2.2 NCU runner & parser
│   ├── run_ncu_m3a.sh / parse_ncu_m3a.py       # M3A NCU runner & parser
│   ├── run_ncu_m3b.sh / parse_ncu_m3b.py       # M3B NCU runner & parser
│   ├── visualize_real_bench.py / visualize_longbench_bench.py / visualize_m3a_simt.py
│   ├── visualize_m3b_tc.py                     # 6-panel M3B + SIMT-vs-TC16 summary figure
│   ├── bench_flashinfer_python_plan.py         # Stock Python flashinfer.plan() overhead
│   ├── bench_qwen3_4b_non_attn.py              # Plan A Step A1: real 36L Qwen3-4B non-attn (Eager vs CUDAGraph)
│   └── visualize_e2e_qwen3_4b.py               # Plan A Step A3: 4-panel TPOT & tok/s summary
├── traces/                                     # Plain-text integer length traces + PNG overviews
└── results/                                    # Verified CSVs, NCU logs & summary PNGs
```

---

## 5. Key Verified Results

### A. Phase 1 & Exp 2 (`g = 1` SIMT)
* **Phase 1 (FP64 SpMV):** `SELL_C_Sigma` hit `112.77 GFLOP/s` (`1.866×` vs. cuSPARSE) on `rma10`, collapsed to `2–4%` on `webbase-1M` (fixed by `Merge_CSR` at `29.71 GFLOP/s`). Wrong-format CG penalty: `2.2×–3.6×`.
* **M2.2/M2.3 (`g = 1`):** `InKern_MergePath` reached **`420.89 GB/s` (`93.94%`)** in NVBench (`96.01%` in `ncu`, `Imbal = 1.003`). `FlashInfer` forced `split_kv = 0` for `B >= 16`, stalling at `Imbal = 3.802` (`1.29×–1.33×` slower on `Extreme_Outlier`, `1.37×–1.48×` slower at `Bc = 4/1`). `Sort_LPT` collapsed to `6.4%` BW; `Paged_ELL` suffered `4.14×–51.36×` metadata bloat.
* **Real Traces (`ShareGPT`, `Qwen3-4B <=4K`, `LongBench-v2 10K–24.5K`):** `InKern_MergePath` beat both C++ `FlashInfer_Cxx` Dynamic and honestly-calibrated `Tangram_AOT` on **`22/23` LongBench-v2 points** (`LBv2_Twilight B=16`: `1.225×` vs. FI, `1.159×` vs. Tangram; `All503_131K B=16`: **`425.7 GB/s` = `95.02%` peak**).
* **Python `flashinfer.plan()` overhead:** `50.1–57.9 µs/layer` (`g=1`) and **`51.2–67.5 µs/layer` (`g=4`, `1.84–2.43 ms/36L`)**.

### B. M3A — SIMT GQA (`decode.cuh`, `g ∈ {1, 4, 8}`, `270/270` PASS)
* **`Extreme_Outlier (B = 64)`:** `FlashInfer`/`Tangram` collapsed (`530 → 1,423 → 2,195 µs`, `17.2%` BW at `g=8`); `InKern_MergePath` stayed flat (`427 → 441 → 439 µs`, **`3.23×` at `g=4`**, **`5.01×` at `g=8`**).
* **`ncu` (`B = 64`):** Zero spills (`61–72` regs); `Uniform_2048` stayed `92–96%` DRAM-bound (`issue_active 8.6% → 30.2% → 53.5%`). Fixup DRAM bytes: `0.009% → 0.411%`.
* **`Q_FP32` check:** Setting `Q_FP32 = false` regressed `g = 8` by **`+6.3%`** (`64 → 71` regs, `8 → 7` blk/SM).
* **`Snap(128, 64)` check:** Fully recovered `Uniform_2048` blind over-splitting penalty (`-8.1 → -23.7 → -47.6 µs`).

### C. M3B — Tensor-Core GQA (`prefill.cuh`, `CTA_TILE_Q = 16`, `g ∈ {1, 4, 8}`, `540/540` PASS)
* **Source audit (`FLASHINFER_AUDIT.md`):** `PrefillPlanImpl` hardcodes `num_blocks_per_sm = 2` (`max_grid_size = 72` on 36 SMs → `max_batch_size_if_split = 72/8 = 9` for `H_kv = 8`, `72` for Group-Varlen) and uses a single scalar `*kv_chunk_size_ptr`.
* **Compute invariance:** On `Uniform_2048 (B = 64)`, TC16 stays flat at **`1335.7 → 1340.0 → 1339.9 µs` (`89.6–89.8%` BW)** across `g = 1 → 4 → 8`.
* **Split cliff remains on `Extreme_Outlier` (`Steady`):**
  * **`B = 16` (`g = 1/4/8`):** `FlashInfer_Prefill` `549.3 / 550.2 / 550.3 µs` (`57.8%` BW) vs. **`Host_MP_TC` `364.9 / 366.0 / 367.0 µs` (`1.50×`)** and **`Dev_MP_TC` `369.4 / 370.3 / 371.4 µs` (`1.48–1.49×`, `CUDAGraph_OK=1`)**.
  * **`B = 64` (`g = 1/4/8`):** `FlashInfer_Prefill` `613.3 / 617.6 / 621.0 µs` (`~61%` BW) vs. **`Host_MP_Snap_TC` `434.4 / 439.0 / 445.5 µs` (`1.39–1.41×`)** and **`Dev_MP_TC` `438.9 / 442.6 / 449.9 µs` (`1.38–1.40×`)**.
* **Two-regime tradeoff on real `Qwen3-4B` traces (`g = 4`):**
  * **`LBv2_Twilight B = 16` (`R = 128 > 72`):** `Host_MP_TC` / `Dev_MP_TC` beat `FlashInfer_Prefill` by **`1.06–1.07×` (`Steady`)** and **`1.11–1.12×` (`Dynamic`)** (at `g=1`: **`1.27×` / `1.34×`**).
  * **`B = 64` (`R = 512`, ~7 waves) in `Steady`:** `Sort_LPT_TC` (now running the full TC16 `cp.async` CTA kernel, not M3A's slow warp loop!) hits **`87.5%–89.6%` BW** (`487.2 / 357.4 / 760.0 µs`), beating `FlashInfer_Prefill` (`3–6%`) — **but** fails on `Extreme_Outlier` (`1.50×` slower) and `LBv2_Twilight B = 4` (`1.60×` slower), and breaks CUDA Graphs (`CUDAGraph_OK = 0`).
  * **`Dynamic` mode:** At `B = 64`, `FlashInfer_Prefill` pays `24.1–28.1 µs` CPU plan + `5.3–5.8 µs` D2H (`CUDAGraph_OK = 0`). `Dev_MP_TC` pays `0 µs` CPU plan / `0 µs` D2H (`CUDAGraph_OK = 1`).
* **M3B `ncu` (`results/ncu_m3b_summary.csv`, `g = 4`, zero spills):**
  * Stock `FlashInfer_Prefill`: `127` regs, `37,888 B` SMEM; `UnifiedTcTaskKernel`: `128` regs, `37,888 B` SMEM, **`SpLD=0, SpST=0`**, `Occ% = 15.2–16.6%` (`2 CTAs/SM`).
  * **`Extreme_Outlier B=16`:** `FI Imbal=5.142 (49.8% DRAM)` vs. **`Dev_MP_TC Imbal=1.036 (93.1% DRAM)`**.
  * **`Extreme_Outlier B=64`:** `FI Imbal=2.928 (67.0% DRAM)` / `Sort_LPT Imbal=3.652 (56.6% DRAM)` vs. **`Dev_MP_TC Imbal=1.091 (92.7% DRAM)`**.
  * **`LBv2_Twilight B=64`:** `Sort_LPT Imbal=1.002 (93.7% DRAM)` vs. `Dev_MP_TC Imbal=1.060 (92.6% DRAM)` vs. `FI Imbal=1.076 (91.3% DRAM)`.
  * **`MergeSplitSlotsKernel`:** `81.2–237.5 KB` (`0.051%–0.230%` of DRAM, `4.4–5.4 µs`).
  * **`OnDeviceMergePathPlanKernel`:** `17.0–18.0 KB` (`0.006%–0.023%` of DRAM, `5.6–7.8 µs`).

### D. Plan A — Real 36-Layer `Qwen/Qwen3-4B` Replay (`g = 4`, `FP16`)
* **Non-attention 36-layer compute (`qwen3_4b_non_attn.csv`, `8.04 GB` weight floor `17.95 ms`):**
  `B=4`: `23.09 ms` (Eager) / `22.67 ms` (CUDAGraph) | `B=16`: `23.61` / `23.23 ms` | `B=64`: `25.79` / `25.43 ms`.
* **Combined 36-layer `TPOT` & `tok/s` (`qwen3_4b_e2e_metrics.csv`, pure-C++ FlashInfer baseline — conservative, excludes Python `.plan()` tax):**
  * `Extreme_Outlier B=16`: Attn **`1.472×`** (`18.69 → 12.70 ms`), E2E **`42.30 → 35.93 ms/tok`** (`378.2 → 445.3 tok/s`, **`+17.7%`**).
  * `Extreme_Outlier B=64`: Attn **`1.410×`** (`21.33 → 15.12 ms`), E2E **`47.12 → 40.55 ms/tok`** (`1358.2 → 1578.1 tok/s`, **`+16.2%`**).
  * `LBv2_Twilight B=16/64`: Attn **`1.205× / 1.077×`**, E2E **`+4.6% / +3.8%`** (`+8–11%` when including Python `.plan()`).
  * `AdaKV_Real / Twilight_Real`: Attn **`1.057×–1.302×`**, E2E **`+2.8%–+3.9%`** (GEMMs are `80–90%` of short pruned steps).

### E. Live `Qwen/Qwen3-4B` Paged-KV Engine (`BF16`, 36 Layers, Scattered `NHD` Pages, `B = 16`)
* **Quality Gate (`--mode verify`, 4 prompts, 64 greedy tokens):**
  * Step-0 logits: `kv_sched vs flashinfer` **`cos = 0.999973, top1 = 100.0%, mean_diff = 0.03318`** | `kv_sched vs sdpa` **`cos = 0.999963`** (matches `flashinfer vs sdpa` **`0.999962`**).
  * 64-token greedy match: `kv_sched vs flashinfer` **`98.4%` (`252/256`)**, `kv_sched vs sdpa` **`98.8%` (`253/256`)**, `flashinfer vs sdpa` **`99.6%` (`255/256`)**.
* **Live Throughput (`--mode bench`, `64` generated tokens, real growing KV cache):**

| Context (`req0`) | `flashinfer_eager` | `flashinfer_graph` | `kv_sched_eager` | **`kv_sched_graph`** | vs. `FI_Eager` | vs. `FI_Graph` | VRAM | Logit `cos` / Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`16,383` tok** | `34.24 ms` (`467.3 tok/s`) | `33.36 ms` (`479.6 tok/s`) | `31.52 ms` (`507.6 tok/s`) | **`30.78 ms` (`519.8 tok/s`)** | **`1.112×` (`+11.2%`)** | **`1.084×` (`+8.4%`)** | `10.53 GB` (`+0.02`) | `0.999998` / `100.0%` |
| **`32,767` tok** | `43.15 ms` (`370.8 tok/s`) | `42.23 ms` (`378.9 tok/s`) | `37.27 ms` (`429.3 tok/s`) | **`36.55 ms` (`437.8 tok/s`)** | **`1.181×` (`+18.1%`)** | **`1.155×` (`+15.5%`)** | `12.72 GB` (`+0.01`) | `0.999998` / `100.0%` |

---

## 6. Scheduler Selection Guide & Honest Limitations

| Workload Regime | Recommended Scheduler | Why |
|---|---|---|
| `g = 1` SIMT (dynamic or steady) | **`InKern_MergePath`** | `94–96%` DRAM peak, zero D2H, zero task buffer, `CUDAGraph_OK = 1` |
| GQA `g >= 4` TC16 — Dynamic / skewed / continuous batching / `Ada-KV` / `Twilight` | **`Dev_MP_TC`** (`kv_sched`) | Zero CPU `.plan()`, `CUDAGraph_OK = 1`, `1.40×–1.50×` faster on skew cliffs, `1.12×–1.34×` on `LBv2_Twilight B=16` |
| GQA `g >= 4` TC16 — Steady, large `B` (`>=64`), low outlier skew | **`Sort_LPT_TC`** | Zero splits & zero merge traffic (`Imbal = 1.002`, `89.6%` BW); **avoid** if single rows exceed `total_work / (2*SM)` |

* **Honest methodology caveats:**
  * **TTFT vs. TPOT:** This scheduler optimizes **decode (`TPOT`, `tok/s`)**, not prefill (`TTFT`).
  * **Model weights vs. KV VRAM:** The scheduler does not compress weights; it enables aggressive zero-copy per-head KV pruning (`~20.6 GB → ~1.3 GB` on `LBv2_Twilight B=16`) without padding bloat, freeing KV headroom for larger models/quants/batches.
  * **Early `kv_decode_real_bench.cu` Tangram note:** `kv_decode_real_bench.cu` accidentally calibrated Tangram from the test layer; `kv_decode_longbench_bench.cu`, `kv_decode_gqa_simt_bench.cu`, and `kv_decode_gqa_tc_bench.cu` all fix this with held-out Layer-0 pilot calibration.
  * **Wave-cap sweep (`kv_decode_tier2_bench.cu`):** `max_persistent_ctas = 36 vs. 72` keeps all 36 SMs and 448 GB/s DRAM active (persistent wave cap, not an 18-SM partition).
  * **Known minor script quirks:** `parse_ncu_m3a.py` checks `"MergePath"` (mislabeling `InKern` as `Fixup`, fixed in `parse_ncu_m3b.py`); `run_ncu_m3b.sh` printed `TC%/Iss% = 0.00` because `ncu --query-metrics` lacked `--chip sm_120`; `kv_decode_gqa_tc_bench.cu` `Dynamic` host planners D2H into pinned buffers then pass `wl.kv_indptr`/`wl.seq_lens` (identical values; `FlashInfer_Prefill` lumps H2D enqueue inside `Plan_us`).

---

## 7. Problems Faced & Exact Solutions (Full Debugging Log)

1. **`HF_HOME` permission denied (`/run/media/ojayer/...`):** Override with `HF_HOME=/home/ojayer/cuda_work/.hf_cache HF_HUB_OFFLINE=1`.
2. **`device_map="cuda"` required `accelerate` + `torch_dtype` deprecated:** Replaced with `dtype=torch.bfloat16` / `float16` and `.to("cuda")`.
3. **`extract_longbench_traces.py` OOM #1 (`1.16 GiB` `lm_head`):** Call `model.model(...)` + `model.lm_head(last_hidden_state[:, -1:, :])` on only the last token.
4. **`DynamicCache(offloading=True)` crashed VS Code (`14 GiB` RAM):** Kept `offloading=False`, `chunk_size=1024`, `gc.collect()`, capped untruncated `LongBench-v2` at `<=24,576` tokens (`74` prompts).
5. **`extract_longbench_traces.py` OOM #2 (dense causal mask fallback):** Kept `attn_implementation="sdpa"`, wrapped `ALL_ATTENTION_FUNCTIONS["sdpa"]`, broadcast `Q` instead of `repeat_kv`.
6. **`extract_longbench_traces.py` OOM #3 (`14.21 GiB` Python reference leak):** Pinpointed via `debug_vram.py`; `_ = model.model(...)` kept previous `_.cache`. Fixed with `del dec_out` → `11.41 GiB` peak.
7. **`transformers 5.27` API:** Use `cache=` instead of `past_key_values=`, `DynamicCache(config=model.config)`, `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`.
8. **`visualize_real_bench.py` `BWUtil` scaling:** NVBench stores decimals (`0.859` → `85.9%`); normalized `v * 100.0 if v <= 1.5 else v`.
9. **`run_ncu_m3a.sh` silent exit:** Pass `--profile` only to the NVBench binary, not `ncu`.
10. **M3B `prefill.cuh` scalar-chunk catch:** Replaced uniform `*kv_chunk_size_ptr` with `UnifiedTcSliceDevice` (`unified_tc_inner.cuh`) so true 2D Merge-Path runs on Tensor Cores.
11. **`kv_decode_36layer_bench.cu` OOM on `LBv2_Twilight B=64`:** Average `per_layer` underestimated `L0..L15` (12.8× cross-layer drift) and shared banks lacked max-page sizing. Fixed by allocating `Q/O/meta` first, checking `cudaMemGetInfo`, and sizing each bank to `max_{l % banks == b} geoms[l].total_pages`.
12. **`setup.py` `torch 2.14` C++20 error:** Changed `-std=c++17` → `-std=c++20` for both `cxx` and `nvcc`.
13. **`setup.py` `prefill.cuh(2176)` `half2 * half2` error:** Added `-U__CUDA_NO_HALF2_OPERATORS__` and `-U__CUDA_NO_BFLOAT162_OPERATORS__` to `nvcc` flags (PyTorch injects `-D__CUDA_NO_HALF2_OPERATORS__`).
14. **`uv` virtualenv missing `.venv/bin/pip`:** Installed with `uv pip install -e . --no-build-isolation --python .venv/bin/python`.
15. **`python/kv_sched/init.py` typo:** Renamed to `python/kv_sched/__init__.py` (fixed namespace package `AttributeError`).
16. **`tests/test_kv_sched.py` SDPA shape mismatch:** Fixed `q[r:r+1].transpose(1, 2)` → `q[r:r+1].unsqueeze(2)` / `.squeeze(2)`.
17. **`MergePathDecodeWrapper.plan()` self-copy / non-head-slot CUDA Graph:** Added `_copy_if_needed()` checking `data_ptr()` so aliased GPU buffers skip self-copy while CPU pinned tensors still update bound GPU buffers.
18. **`live_qwen3_engine.py` `--mode bench` page overflow (`1208` vs `1223`):** Reserved `req_max_pages` for `warmup + new_toks` instead of `new_toks` only.
19. **`live_qwen3_engine.py` `--long-len 32768` OOM #1 (`608 MiB` SwiGLU MLP):** Chunked `layer.mlp` over `chunk_size=1024`.
20. **`live_qwen3_engine.py` `--long-len 32768` OOM #2 (`512 MiB` FP32 `q_norm`):** Converted `prefill_prompts_sdpa` to **true chunked prefill** (`q_proj`, `q_norm`, `k_norm`, `RoPE`, `SDPA` with `enable_gqa=True`, `o_proj`, `mlp` all per 1024-token chunk) → `~120 MiB` peak activation memory.
21. **`live_qwen3_engine.py` `--long-len 32768` OOM #3 (`17.5 GiB` double-buffered KV):** Staged `pk_long`/`pv_long` (`4.5 GiB`) to CPU and called `torch.cuda.empty_cache()` before allocating `k_pages`/`v_pages` (`5.0 GiB`) → `12.72 GiB` peak VRAM.
22. **`SparseEngine` compatibility (`~/Experiment/SparseEngine`):** `flashinfer 0.7.6` satisfies `support.py` (`>=0.6.18.post1,<0.8`), and `SparseEngine`'s `head_slots` uses the exact same Virtual-MQA pattern as our Group-Varlen abstraction, **but** `SparseEngine`'s `pyproject.toml` hard-requires `sglang-kernel==0.4.5` (pinned to `torch==2.11.0` ABI). Do **not** install into `/home/ojayer/cuda_work/.venv`; use a separate venv if running full `SparseEngine`.

---

## 8. C++ Build & Analysis Commands

```bash
# Build all CMake targets
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j

# M3B verification, NVBench sweep, plot & NCU
./build/kv_m3b_prefill_probe
./build/kv_m3b_tc_verify
./build/kv_decode_gqa_tc_bench --csv results/kv_decode_m3b_tc_gqa.csv
.venv/bin/python scripts/visualize_m3b_tc.py
sudo NCU_BIN="$(which ncu)" bash scripts/run_ncu_m3b.sh
python3 scripts/parse_ncu_m3b.py

# Plan A: 36-layer Qwen3-4B non-attention + attention+plan replay + TPOT/tok/s plot
HF_HUB_OFFLINE=1 HF_HOME=/home/ojayer/cuda_work/.hf_cache \
  .venv/bin/python scripts/bench_qwen3_4b_non_attn.py
./build/kv_decode_36layer_bench
.venv/bin/python scripts/visualize_e2e_qwen3_4b.py
```

---

## 9. Next Steps (Milestone 4)
1. **Paper draft / synthesis:** Compile the SpMV → PagedAttention Transfer Matrix, SIMT & TC16 Scheduler Selection Guide, and manuscript using the verified CSVs & figures.
2. **Optional `SparseEngine` integration run:** Create an isolated `~/Experiment/SparseEngine/.venv` (`torch==2.11.0`, `flashinfer<0.7`, `sglang-kernel==0.4.5`), install `kv_sched` into that venv, and swap in `kv_sched.MergePathDecodeWrapper` inside `operators/flashinfer_decode_state.py`.
3. **Optional `kv_sched` extensions:** Support `return_lse=True` (for H2O probability scoring), `head_dim = 256`, and `InKern_MergePath` SIMT backend exposure inside `kv_sched`.