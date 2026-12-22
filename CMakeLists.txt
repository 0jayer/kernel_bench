cmake_minimum_required(VERSION 3.31)

# Default to the local GPU if present; pass -DCMAKE_CUDA_ARCHITECTURES=120 for RTX 5060 Ti (requires CUDA >= 12.8)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(spmv_kv_bench LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)120(-real|-virtual)?($|;)"
   AND CUDAToolkit_VERSION VERSION_LESS "12.8")
  message(FATAL_ERROR
    "CMAKE_CUDA_ARCHITECTURES=120 (Blackwell sm_120) requires CUDA Toolkit >= 12.8, "
    "but found ${CUDAToolkit_VERSION}.")
endif()

include(FetchContent)

# 1) Header-only Matrix Market (.mtx) parser
FetchContent_Declare(
  fast_matrix_market
  GIT_REPOSITORY https://github.com/alugowski/fast_matrix_market.git
  GIT_TAG        v1.7.6
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(fast_matrix_market)

# 2) NVIDIA NVBench (keep examples/tests off so builds stay fast)
set(NVBench_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(NVBench_ENABLE_TESTING  OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  nvbench
  GIT_REPOSITORY https://github.com/NVIDIA/nvbench.git
  GIT_TAG        main
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(nvbench)

# 3) Smoke test target (Phase 1)
add_executable(cusparse_bench src/cusparse_bench.cu)

target_include_directories(cusparse_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Link nvbench::nvbench (not nvbench::main) so NVBENCH_MAIN_CUSTOM_ARGS_HANDLER handles --mtx
target_link_libraries(cusparse_bench PRIVATE
  CUDA::cudart
  CUDA::cusparse
  CUDA::cublas
  fast_matrix_market::fast_matrix_market
  nvbench::nvbench
)

target_compile_options(cusparse_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

# 4) Task 3: Conjugate Gradient solver benchmark (Phase 1)
add_executable(cg_bench src/cg_bench.cu)

target_include_directories(cg_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(cg_bench PRIVATE
  CUDA::cudart
  CUDA::cusparse
  CUDA::cublas
  fast_matrix_market::fast_matrix_market
)

target_compile_options(cg_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

# 5) Phase 2/3: FlashInfer header-only substrate
set(FLASHINFER_DATA_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/.venv/lib/python3.12/site-packages/flashinfer/data"
  CACHE PATH "Path to flashinfer/data inside .venv"
)

if(NOT EXISTS "${FLASHINFER_DATA_DIR}/include/flashinfer/attention/decode.cuh")
  message(FATAL_ERROR "Could not find FlashInfer headers under ${FLASHINFER_DATA_DIR}")
endif()

add_library(flashinfer_headers INTERFACE)
target_include_directories(flashinfer_headers SYSTEM INTERFACE
  "${FLASHINFER_DATA_DIR}/include"
  "${FLASHINFER_DATA_DIR}/cutlass/include"
  "${FLASHINFER_DATA_DIR}/spdlog/include"
)

# 6) Milestone 2.1: C++ FlashInfer DecodePlan + kernel parity gate
add_executable(kv_verify src/kv_verify.cu)

target_include_directories(kv_verify PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(kv_verify PRIVATE
  CUDA::cudart
  flashinfer_headers
)

target_compile_options(kv_verify PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 7) Milestone 2.1c: Custom Tier 1 schedulers parity verification
add_executable(sched_verify src/sched_verify.cu)

target_include_directories(sched_verify PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(sched_verify PRIVATE
  CUDA::cudart
  flashinfer_headers
)

target_compile_options(sched_verify PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 8) Milestone 2.2: Tier 1 SIMT KV-decode NVBench benchmark (g = 1)
add_executable(kv_decode_bench src/kv_decode_bench.cu)

target_include_directories(kv_decode_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(kv_decode_bench PRIVATE
  CUDA::cudart
  flashinfer_headers
  nvbench::nvbench
)

target_compile_options(kv_decode_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 9) Milestone 2.3: Tier 2 baselines, Bc, pruning & SM-cap sweeps (g = 1)
add_executable(kv_decode_tier2_bench src/kv_decode_tier2_bench.cu)

target_include_directories(kv_decode_tier2_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(kv_decode_tier2_bench PRIVATE
  CUDA::cudart
  flashinfer_headers
  nvbench::nvbench
)

target_compile_options(kv_decode_tier2_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 10) Real-trace SIMT KV-decode NVBench benchmark (g = 1, ShareGPT + Qwen3-4B)
add_executable(kv_decode_real_bench src/kv_decode_real_bench.cu)

target_include_directories(kv_decode_real_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(kv_decode_real_bench PRIVATE
  CUDA::cudart
  flashinfer_headers
  nvbench::nvbench
)

target_compile_options(kv_decode_real_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)
# 11) LongBench-v2 real long-context KV-decode NVBench benchmark (g = 1, Qwen3-4B)
add_executable(kv_decode_longbench_bench src/kv_decode_longbench_bench.cu)

target_include_directories(kv_decode_longbench_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(kv_decode_longbench_bench PRIVATE
  CUDA::cudart
  flashinfer_headers
  nvbench::nvbench
)

target_compile_options(kv_decode_longbench_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 12) Milestone 3A: SIMT GQA saturation diagnostic (decode.cuh, g in {1, 4, 8})
add_executable(kv_decode_gqa_simt_bench src/kv_decode_gqa_simt_bench.cu)

target_include_directories(kv_decode_gqa_simt_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(kv_decode_gqa_simt_bench PRIVATE
  CUDA::cudart
  flashinfer_headers
  nvbench::nvbench
)

target_compile_options(kv_decode_gqa_simt_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 12b) Milestone 3A Step 2: Q_FP32 (true vs false) register/occupancy/latency check
add_executable(kv_m3a_qfp32_check src/kv_m3a_qfp32_check.cu)
target_include_directories(kv_m3a_qfp32_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kv_m3a_qfp32_check PRIVATE CUDA::cudart flashinfer_headers)
target_compile_options(kv_m3a_qfp32_check PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 12c) Milestone 3A Step 3: Host_MP_Blind vs Snap threshold check (g in {1,4,8})
add_executable(kv_m3a_snap_check src/kv_m3a_snap_check.cu)
target_include_directories(kv_m3a_snap_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kv_m3a_snap_check PRIVATE CUDA::cudart flashinfer_headers)
target_compile_options(kv_m3a_snap_check PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 13a) Milestone 3B Step 1: Probe unmodified FlashInfer PrefillPlan + TC16 behavior
add_executable(kv_m3b_prefill_probe src/kv_m3b_prefill_probe.cu)
target_include_directories(kv_m3b_prefill_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kv_m3b_prefill_probe PRIVATE CUDA::cudart flashinfer_headers)
target_compile_options(kv_m3b_prefill_probe PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 13b) Milestone 3B Step 2: Parity gate for true 2D Merge-Path on Tensor-Core prefill.cuh
add_executable(kv_m3b_tc_verify src/kv_m3b_tc_verify.cu)
target_include_directories(kv_m3b_tc_verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kv_m3b_tc_verify PRIVATE CUDA::cudart flashinfer_headers)
target_compile_options(kv_m3b_tc_verify PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 13c) Milestone 3B Step 3: Fair Steady+Dynamic Tensor-Core 2D Merge-Path benchmark
add_executable(kv_decode_gqa_tc_bench src/kv_decode_gqa_tc_bench.cu)
target_include_directories(kv_decode_gqa_tc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kv_decode_gqa_tc_bench PRIVATE CUDA::cudart flashinfer_headers nvbench::nvbench)
target_compile_options(kv_decode_gqa_tc_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)

# 14) Plan A Step A2: 36-layer Qwen3-4B (g=4) dynamic attention + CUDAGraph replay
add_executable(kv_decode_36layer_bench src/kv_decode_36layer_bench.cu)
target_include_directories(kv_decode_36layer_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kv_decode_36layer_bench PRIVATE CUDA::cudart flashinfer_headers)
target_compile_options(kv_decode_36layer_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
)