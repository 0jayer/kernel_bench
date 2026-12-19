import time
import torch
import flashinfer


def bench_plan(B: int, H_kv: int, g: int, mean_len: int, page_size: int = 16, iters: int = 200):
    H_qo = H_kv * g
    D = 128
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws, "HND", use_tensor_cores=(g > 1)
    )
    pages_per_req = (mean_len + page_size - 1) // page_size
    indptr = torch.arange(0, (B + 1) * pages_per_req, pages_per_req, dtype=torch.int32, device="cuda")
    total_pages = int(indptr[-1].item())
    indices = torch.arange(total_pages, dtype=torch.int32, device="cuda")
    last_len = torch.full((B,), page_size, dtype=torch.int32, device="cuda")

    # Warmup
    for _ in range(20):
        indptr_h = indptr.cpu()
        wrapper.plan(indptr_h, indices, last_len, H_qo, H_kv, D, page_size, q_data_type=torch.float16, kv_data_type=torch.float16)
    torch.cuda.synchronize()

    # Measure plan()-only (host tensor already on CPU)
    indptr_h = indptr.cpu()
    t0 = time.perf_counter()
    for _ in range(iters):
        wrapper.plan(indptr_h, indices, last_len, H_qo, H_kv, D, page_size, q_data_type=torch.float16, kv_data_type=torch.float16)
    t1 = time.perf_counter()
    plan_only_us = (t1 - t0) * 1e6 / iters

    # Measure dynamic D2H sync + plan() (when lengths change on GPU every layer)
    t2 = time.perf_counter()
    for _ in range(iters):
        ih = indptr.cpu()
        wrapper.plan(ih, indices, last_len, H_qo, H_kv, D, page_size, q_data_type=torch.float16, kv_data_type=torch.float16)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    dyn_us = (t3 - t2) * 1e6 / iters

    print(
        f"g={g} (TC={str(g>1):5s}) B={B:3d} len={mean_len:5d} | "
        f"plan_only={plan_only_us:6.1f} us/layer ({plan_only_us*36/1000:5.2f} ms/36L) | "
        f"D2H+plan={dyn_us:6.1f} us/layer ({dyn_us*36/1000:5.2f} ms/36L)"
    )


def main():
    print("=== Stock Python FlashInfer .plan() Latency (RTX 5060 Ti, 36-Layer Qwen3-4B Projection) ===")
    for g in [1, 4]:
        for B in [4, 8, 16, 32, 64, 256]:
            bench_plan(B, H_kv=8, g=g, mean_len=4096 if B <= 64 else 2048)


if __name__ == "__main__":
    main()
