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

# 3) Smoke test target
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

# 4) Task 3: Conjugate Gradient solver benchmark (cuBLAS + cuSPARSE/custom SpMV)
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