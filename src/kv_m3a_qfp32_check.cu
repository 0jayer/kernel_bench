#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
constexpr uint32_t kSeqLen = 2048;
constexpr size_t kFlushBytes = 64ULL * 1024 * 1024;

__global__ void FlushL2(uint4* buf, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    buf[i] = make_uint4(seed, seed + 1, seed + 2, seed + 3);
  }
}

template <uint32_t vec_size, uint32_t bdx, uint32_t tile_size,
          typename Variant, typename Params, typename T>
__device__ __forceinline__ void compute_qk_fp16q(
    const Params& params, Variant variant, uint32_t batch_idx, const T* smem,
    const flashinfer::vec_t<half, vec_size>& q_h, uint32_t kv_idx_base,
    uint32_t iter_base, uint32_t iter_bound, uint32_t qo_h, uint32_t kv_h,
    float* s, flashinfer::state_t<vec_size>& st, uint32_t tx, uint32_t tz) {
  float m_prev = st.m;
#pragma unroll
  for (uint32_t j = 0; j < tile_size; ++j) {
    flashinfer::vec_t<float, vec_size> k_v;
    k_v.cast_load(smem + (j * bdx + tx) * vec_size);
    s[j] = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) s[j] += __half2float(q_h[i]) * k_v[i];
#pragma unroll
    for (uint32_t off = bdx / 2; off > 0; off /= 2) s[j] += flashinfer::math::shfl_xor_sync(s[j], off);
    uint32_t pos = kv_idx_base + tz * tile_size + j;
    s[j] = variant.LogitsTransform(params, s[j], batch_idx, 0, pos, qo_h, kv_h);
    s[j] *= variant.sm_scale_log2;
    s[j] = (iter_base + tz * tile_size + j < iter_bound) ? s[j] : -flashinfer::math::inf;
    st.m = max(st.m, s[j]);
  }
  const float m_s = max(st.m, -cuda::std::numeric_limits<float>::max());
  float o_scale = flashinfer::math::ptx_exp2(m_prev - m_s);
  st.d *= o_scale;
#pragma unroll
  for (uint32_t j = 0; j < tile_size; ++j) { s[j] = flashinfer::math::ptx_exp2(s[j] - m_s); st.d += s[j]; }
#pragma unroll
  for (uint32_t i = 0; i < vec_size; ++i) st.o[i] *= o_scale;
}

template <uint32_t G, uint32_t STAGES, uint32_t TILE, uint32_t VEC,
          uint32_t BDX, uint32_t BDY, uint32_t BDZ, bool Q_FP32,
          typename Variant, typename Params>
__global__ void Qfp32TestKernel(const __grid_constant__ Params params) {
  extern __shared__ uint8_t smem[];
  const uint32_t r = blockIdx.x, kv_h = blockIdx.y;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
  const uint32_t kv_len = params.paged_kv.get_length(r);
  if constexpr (Q_FP32) {
    flashinfer::UnifiedSimtSliceDevice<
        flashinfer::PosEncodingMode::kNone, STAGES, TILE, VEC, BDX, BDY, BDZ, Variant, Params>(
        params, smem, r, kv_h, 0U, kv_len, params.o, nullptr, r, tx, ty, tz);
    return;
  }
  constexpr uint32_t HD = BDX * VEC;
  const uint32_t qo_h = kv_h * BDY + ty;
  Variant variant(params, r, smem);
  half* k_smem = reinterpret_cast<half*>(smem);
  half* v_smem = k_smem + STAGES * TILE * BDY * BDZ * HD;
  constexpr uint32_t kv_reg = std::max(2 * STAGES * TILE * BDY * BDZ * HD * 2U, BDZ * BDY * HD * 4U);
  size_t* off_smem = reinterpret_cast<size_t*>(smem + kv_reg);
  float* md_smem = reinterpret_cast<float*>(smem + kv_reg);

  flashinfer::vec_t<half, VEC> q_h;
  q_h.load(params.q + r * params.q_stride_n + qo_h * params.q_stride_h + tx * VEC);

  auto block = flashinfer::cg::this_thread_block();
  const auto last_indptr = params.paged_kv.indptr[params.paged_kv.batch_size];
  const uint32_t base = params.paged_kv.indptr[r] * params.paged_kv.page_size;
  for (uint32_t j = 0; j < TILE; ++j) {
    uint32_t qp, ro;
    params.paged_kv.page_size.divmod(base + ((j * BDZ + tz) * BDY + ty) * BDX + tx, qp, ro);
    off_smem[((j * BDZ + tz) * BDY + ty) * BDX + tx] = params.paged_kv.protective_get_kv_offset(qp, kv_h, ro, 0, last_indptr);
  }
  block.sync();

  uint32_t stg = 0;
  constexpr uint32_t vb = sizeof(half) * VEC * 8;
  size_t kvo[TILE];
  for (uint32_t it = 0; it < STAGES; ++it) {
    for (uint32_t j = 0; j < TILE; ++j) kvo[j] = off_smem[((it * BDZ + tz) * BDY + ty) * TILE + j] + tx * VEC;
    for (uint32_t j = 0; j < TILE; ++j)
      flashinfer::cp_async::pred_load<vb, flashinfer::PrefetchMode::kPrefetch, flashinfer::SharedMemFillMode::kNoFill>(
          k_smem + (((stg * BDZ + tz) * BDY + ty) * TILE + j) * HD + tx * VEC,
          params.paged_kv.k_data + kvo[j], ((it * BDZ + tz) * BDY + ty) * TILE + j < kv_len);
    flashinfer::cp_async::commit_group();
    for (uint32_t j = 0; j < TILE; ++j)
      flashinfer::cp_async::pred_load<vb, flashinfer::PrefetchMode::kPrefetch, flashinfer::SharedMemFillMode::kFillZero>(
          v_smem + (((stg * BDZ + tz) * BDY + ty) * TILE + j) * HD + tx * VEC,
          params.paged_kv.v_data + kvo[j], ((it * BDZ + tz) * BDY + ty) * TILE + j < kv_len);
    flashinfer::cp_async::commit_group();
    stg = (stg + 1) % STAGES;
  }

  flashinfer::state_t<VEC> st;
  float s[BDY * TILE];
  for (uint32_t it = 0; it < flashinfer::ceil_div(kv_len, TILE * BDY * BDZ); ++it) {
    if ((it + STAGES) % BDX == 0) {
      for (uint32_t j = 0; j < TILE; ++j) {
        uint32_t qp, ro;
        params.paged_kv.page_size.divmod(base + ((it + STAGES) * TILE * BDY * BDZ + ((j * BDZ + tz) * BDY + ty) * BDX + tx), qp, ro);
        off_smem[((j * BDZ + tz) * BDY + ty) * BDX + tx] = params.paged_kv.protective_get_kv_offset(qp, kv_h, ro, 0, last_indptr);
      }
    }
    flashinfer::cp_async::wait_group<2 * STAGES - 1>();
    block.sync();
    compute_qk_fp16q<VEC, BDX, BDY * TILE>(
        params, variant, r, k_smem + (stg * BDZ + tz) * BDY * TILE * HD, q_h,
        it * TILE * BDY * BDZ, it * TILE * BDY * BDZ, kv_len, qo_h, kv_h, s, st, tx, tz);
    block.sync();
    for (uint32_t j = 0; j < TILE; ++j) kvo[j] = off_smem[((((it + STAGES) % BDX) * BDZ + tz) * BDY + ty) * TILE + j] + tx * VEC;
    for (uint32_t j = 0; j < TILE; ++j)
      flashinfer::cp_async::pred_load<vb, flashinfer::PrefetchMode::kPrefetch, flashinfer::SharedMemFillMode::kNoFill>(
          k_smem + (((stg * BDZ + tz) * BDY + ty) * TILE + j) * HD + tx * VEC,
          params.paged_kv.k_data + kvo[j], (((it + STAGES) * BDZ + tz) * BDY + ty) * TILE + j < kv_len);
    flashinfer::cp_async::commit_group();
    flashinfer::cp_async::wait_group<2 * STAGES - 1>();
    block.sync();
    flashinfer::update_local_state<VEC, BDX, BDY * TILE>(v_smem + (stg * BDZ + tz) * BDY * TILE * HD, s, stg, st, tx);
    block.sync();
    for (uint32_t j = 0; j < TILE; ++j)
      flashinfer::cp_async::pred_load<vb, flashinfer::PrefetchMode::kPrefetch, flashinfer::SharedMemFillMode::kFillZero>(
          v_smem + (((stg * BDZ + tz) * BDY + ty) * TILE + j) * HD + tx * VEC,
          params.paged_kv.v_data + kvo[j], (((it + STAGES) * BDZ + tz) * BDY + ty) * TILE + j < kv_len);
    flashinfer::cp_async::commit_group();
    stg = (stg + 1) % STAGES;
  }
  flashinfer::cp_async::wait_group<0>();
  block.sync();
  flashinfer::sync_state<VEC, BDX, BDY, BDZ>(variant, st, reinterpret_cast<float*>(smem), md_smem, tx, ty, tz);
  for (size_t i = 0; i < VEC; ++i) st.o[i] = variant.OutputTransform(params, st.o[i], r, 0, qo_h, st.m, st.d, 1.0f);
  if (tz == 0) st.o.cast_store(params.o + (static_cast<size_t>(r) * params.num_qo_heads + qo_h) * HD + tx * VEC);
}

template <uint32_t G>
void RunForG() {
  constexpr uint32_t VEC = 8, BDX = kHeadDim / VEC, BDY = G, BDZ = 128U / (BDX * BDY);
  constexpr uint32_t TILE = (G == 1) ? 4U : 1U;
  constexpr uint32_t H_qo = kKvHeads * G;
  const uint32_t pages_per_req = kSeqLen / kPageSize;
  const uint32_t total_pages = kBatch * pages_per_req;

  std::vector<int32_t> indptr(kBatch + 1), indices(total_pages), last_len(kBatch, kPageSize);
  for (uint32_t i = 0; i <= kBatch; ++i) indptr[i] = i * pages_per_req;
  std::iota(indices.begin(), indices.end(), 0);
  std::mt19937 rng(42 + G);
  std::shuffle(indices.begin(), indices.end(), rng);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<half> q_h(kBatch * H_qo * kHeadDim), k_h(total_pages * kKvHeads * kPageSize * kHeadDim), v_h(k_h.size());
  for (auto& x : q_h) x = __float2half(nd(rng));
  for (auto& x : k_h) x = __float2half(nd(rng));
  for (auto& x : v_h) x = __float2half(nd(rng));

  half *q_d, *k_d, *v_d, *o_fp32_d, *o_fp16_d;
  int32_t *indptr_d, *indices_d, *last_d;
  uint4* flush_d;
  CUDA_CHECK(cudaMalloc(&q_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&k_d, k_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&v_d, v_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&o_fp32_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&o_fp16_d, q_h.size() * 2));
  CUDA_CHECK(cudaMalloc(&indptr_d, indptr.size() * 4));
  CUDA_CHECK(cudaMalloc(&indices_d, indices.size() * 4));
  CUDA_CHECK(cudaMalloc(&last_d, last_len.size() * 4));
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
  Params p32(q_d, nullptr, pkv, o_fp32_d, nullptr, nullptr, H_qo, H_qo * kHeadDim, kHeadDim, -1, 0.f, 1.f / std::sqrt(float(kHeadDim)), 1.f, 1e4f);
  Params p16 = p32; p16.o = o_fp16_d;

  auto cc = flashinfer::GetCudaComputeCapability();
  DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM(cc, STAGES, {
    const uint32_t smem = flashinfer::ComputeSimtDecodeSmemBytes<kHeadDim, STAGES, TILE, VEC, BDX, BDY, BDZ>(2);
    auto k32 = Qfp32TestKernel<G, STAGES, TILE, VEC, BDX, BDY, BDZ, true, Variant, Params>;
    auto k16 = Qfp32TestKernel<G, STAGES, TILE, VEC, BDX, BDY, BDZ, false, Variant, Params>;
    CUDA_CHECK(cudaFuncSetAttribute(k32, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CUDA_CHECK(cudaFuncSetAttribute(k16, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaFuncAttributes a32{}, a16{};
    CUDA_CHECK(cudaFuncGetAttributes(&a32, k32));
    CUDA_CHECK(cudaFuncGetAttributes(&a16, k16));
    int occ32 = 0, occ16 = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ32, k32, 128, smem));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ16, k16, 128, smem));

    auto time_k = [&](auto kern, const Params& p) {
      cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
      double sum_ms = 0.0;
      for (int it = 0; it < 20; ++it) {
        FlushL2<<<256, 256>>>(flush_d, kFlushBytes / 16, it + 1);
        CUDA_CHECK(cudaEventRecord(e0));
        kern<<<dim3(kBatch, kKvHeads), dim3(BDX, BDY, BDZ), smem>>>(p);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (it >= 5) sum_ms += ms;
      }
      CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
      return (sum_ms / 15.0) * 1000.0;
    };
    double us32 = time_k(k32, p32);
    double us16 = time_k(k16, p16);

    std::vector<half> h32(q_h.size()), h16(q_h.size());
    CUDA_CHECK(cudaMemcpy(h32.data(), o_fp32_d, h32.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h16.data(), o_fp16_d, h16.size() * 2, cudaMemcpyDeviceToHost));
    float max_diff = 0.f;
    for (size_t i = 0; i < h32.size(); ++i) max_diff = std::max(max_diff, std::fabs(__half2float(h32[i]) - __half2float(h16[i])));

    std::printf("g=%u | Q_FP32=true : regs=%2d occ=%2d blk/SM dur=%7.1f us | Q_FP32=false: regs=%2d occ=%2d blk/SM dur=%7.1f us | diff=%.6f\n",
                G, a32.numRegs, occ32, us32, a16.numRegs, occ16, us16, max_diff);
  });

  CUDA_CHECK(cudaFree(q_d)); CUDA_CHECK(cudaFree(k_d)); CUDA_CHECK(cudaFree(v_d));
  CUDA_CHECK(cudaFree(o_fp32_d)); CUDA_CHECK(cudaFree(o_fp16_d));
  CUDA_CHECK(cudaFree(indptr_d)); CUDA_CHECK(cudaFree(indices_d)); CUDA_CHECK(cudaFree(last_d)); CUDA_CHECK(cudaFree(flush_d));
}

}  // namespace

int main() {
  std::printf("=== M3A Q_FP32 Ablation (Uniform_2048, B=64, H_kv=8, D=128, Bc=16, sm_120) ===\n");
  RunForG<1>();
  RunForG<4>();
  RunForG<8>();
  return 0;
}
