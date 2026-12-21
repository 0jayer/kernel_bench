#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#include "decode/schedulers.cuh"

#define CUDA_CHECK(...)                                                      \
  do {                                                                       \
    cudaError_t err__ = (__VA_ARGS__);                                       \
    if (err__ != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(err__));                               \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

namespace {

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kKvHeads = 8;
constexpr uint32_t kPageSize = 16;
constexpr uint32_t kBatch = 64;
constexpr size_t kFlushBytes = 64ULL * 1024 * 1024;

__global__ void FlushL2(uint4* buf, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    buf[i] = make_uint4(seed, seed + 1, seed + 2, seed + 3);
  }
}

template <uint32_t G>
void RunForG(bool outlier) {
  constexpr uint32_t VEC = 8, BDX = kHeadDim / VEC, BDY = G, BDZ = 128U / (BDX * BDY);
  constexpr uint32_t TILE = (G == 1) ? 4U : 1U;
  constexpr uint32_t H_qo = kKvHeads * G;

  std::vector<int32_t> lens(kBatch, outlier ? 128 : 2048);
  if (outlier) lens[0] = 32768;

  std::vector<int32_t> indptr(kBatch + 1, 0), last_len(kBatch, kPageSize);
  for (uint32_t r = 0; r < kBatch; ++r) {
    indptr[r + 1] = indptr[r] + (lens[r] + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize);
  }
  const uint32_t total_pages = static_cast<uint32_t>(indptr.back());
  std::vector<int32_t> indices(total_pages);
  std::iota(indices.begin(), indices.end(), 0);
  std::mt19937 rng(123 + G);
  std::shuffle(indices.begin(), indices.end(), rng);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<half> q_h(kBatch * H_qo * kHeadDim), k_h(total_pages * kKvHeads * kPageSize * kHeadDim), v_h(k_h.size());
  for (auto& x : q_h) x = __float2half(nd(rng));
  for (auto& x : k_h) x = __float2half(nd(rng));
  for (auto& x : v_h) x = __float2half(nd(rng));

  half *q_d, *k_d, *v_d, *o_d, *tmp_v_d;
  float* tmp_s_d;
  int32_t *indptr_d, *indices_d, *last_d, *slot_indptr_d;
  kv_sched::SimtTask* tasks_d;
  uint4* flush_d;
  constexpr size_t kMaxTasks = 4096;
  CUDA_CHECK(cudaMalloc(&q_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&k_d, k_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&v_d, v_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&o_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&tmp_v_d, kMaxTasks * H_qo * kHeadDim * 2));
  CUDA_CHECK(cudaMalloc(&tmp_s_d, kMaxTasks * H_qo * 4));
  CUDA_CHECK(cudaMalloc(&tasks_d, kMaxTasks * sizeof(kv_sched::SimtTask)));
  CUDA_CHECK(cudaMalloc(&indptr_d, indptr.size() * 4));
  CUDA_CHECK(cudaMalloc(&indices_d, indices.size() * 4));
  CUDA_CHECK(cudaMalloc(&last_d, last_len.size() * 4));
  CUDA_CHECK(cudaMalloc(&slot_indptr_d, (kBatch + 1) * 4));
  CUDA_CHECK(cudaMalloc(&flush_d, kFlushBytes));
  CUDA_CHECK(cudaMemcpy(q_d, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(k_d, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v_d, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indptr_d, indptr.data(), indptr.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(indices_d, indices.data(), indices.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(last_d, last_len.data(), last_len.size() * 4, cudaMemcpyHostToDevice));

  using Params = flashinfer::BatchDecodeParams<half, half, half, int32_t>;
  using Variant = flashinfer::DefaultAttention<false, false, false, false>;
  flashinfer::paged_kv_t<half, int32_t> pkv(kKvHeads, kPageSize, kHeadDim, kBatch, flashinfer::QKVLayout::kHND, k_d, v_d, indices_d, indptr_d, last_d);
  Params params(q_d, nullptr, pkv, o_d, nullptr, nullptr, H_qo, H_qo * kHeadDim, kHeadDim, -1, 0.f, 1.f / std::sqrt(float(kHeadDim)), 1.f, 1e4f);

  int num_sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
  auto cc = flashinfer::GetCudaComputeCapability();

  DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM(cc, STAGES, {
    const uint32_t smem = flashinfer::ComputeSimtDecodeSmemBytes<kHeadDim, STAGES, TILE, VEC, BDX, BDY, BDZ>(2);
    auto kern = kv_sched::UnifiedSimtTaskKernel<G, kHeadDim, flashinfer::PosEncodingMode::kNone, STAGES, TILE, VEC, BDX, BDY, BDZ, Variant, Params>;
    CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int bpsm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, kern, 128, smem));
    const uint32_t ctas_per_head = std::max(1U, static_cast<uint32_t>(bpsm * num_sms) / kKvHeads);

    struct Cfg { const char* name; uint32_t min_sp, min_pc; };
    const Cfg cfgs[] = {
        {"Blind",        0,  0},
        {"Snap(16,8)",  16,  8},
        {"Snap(64,32)", 64, 32},
        {"Snap(128,64)",128,64},
    };
    for (const auto& c : cfgs) {
      std::vector<kv_sched::SimtTask> tasks_h;
      std::vector<int32_t> slot_indptr_h;
      int32_t total_slots = 0;
      if (c.min_sp == 0) {
        kv_sched::BuildHostMergePathPlan(indptr, lens, kPageSize, ctas_per_head, tasks_h, slot_indptr_h, total_slots);
      } else {
        kv_sched::BuildHostMergePathSnappedPlan(indptr, lens, kPageSize, ctas_per_head, c.min_sp, c.min_pc, tasks_h, slot_indptr_h, total_slots);
      }
      CUDA_CHECK(cudaMemcpy(tasks_d, tasks_h.data(), tasks_h.size() * sizeof(kv_sched::SimtTask), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(slot_indptr_d, slot_indptr_h.data(), slot_indptr_h.size() * 4, cudaMemcpyHostToDevice));

      cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
      double sum_ms = 0.0;
      for (int it = 0; it < 20; ++it) {
        FlushL2<<<256, 256>>>(flush_d, kFlushBytes / 16, it + 1);
        CUDA_CHECK(cudaEventRecord(e0));
        kern<<<dim3(static_cast<uint32_t>(tasks_h.size()), kKvHeads), dim3(BDX, BDY, BDZ), smem>>>(
            params, tasks_d, static_cast<uint32_t>(tasks_h.size()), tmp_v_d, tmp_s_d);
        if (total_slots > 0) {
          flashinfer::MergeSplitSlotsKernel<VEC, BDX, half, half>
              <<<kBatch * H_qo, BDX>>>(tmp_v_d, tmp_s_d, slot_indptr_d, o_d, kBatch, H_qo);
        }
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (it >= 5) sum_ms += ms;
      }
      CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
      const uint64_t m_bytes = static_cast<uint64_t>(total_slots) * kKvHeads * G * (kHeadDim * 2 + 4) * 2ULL;
      std::printf("%-15s g=%u %-12s | tasks=%3zu slots=%4d merge_KB=%6.1f | dur=%7.1f us\n",
                  outlier ? "Extreme_Outlier" : "Uniform_2048",
                  G, c.name, tasks_h.size(), total_slots * static_cast<int32_t>(kKvHeads),
                  double(m_bytes) / 1024.0, (sum_ms / 15.0) * 1000.0);
    }
  });

  CUDA_CHECK(cudaFree(q_d)); CUDA_CHECK(cudaFree(k_d)); CUDA_CHECK(cudaFree(v_d)); CUDA_CHECK(cudaFree(o_d));
  CUDA_CHECK(cudaFree(tmp_v_d)); CUDA_CHECK(cudaFree(tmp_s_d)); CUDA_CHECK(cudaFree(tasks_d));
  CUDA_CHECK(cudaFree(indptr_d)); CUDA_CHECK(cudaFree(indices_d)); CUDA_CHECK(cudaFree(last_d));
  CUDA_CHECK(cudaFree(slot_indptr_d)); CUDA_CHECK(cudaFree(flush_d));
}

}  // namespace

int main() {
  std::printf("=== M3A Step 3: Host_MP_Blind vs Host_MP_Snap (B=64, H_kv=8, D=128, Bc=16) ===\n");
  for (bool out : {false, true}) {
    RunForG<1>(out);
    RunForG<4>(out);
    RunForG<8>(out);
  }
  return 0;
}
