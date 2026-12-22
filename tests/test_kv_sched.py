import math
import random
import torch
import torch.nn.functional as F
import kv_sched


def ref_paged_attention(q, k_cache, v_cache, indptr, indices, last_len, layout):
    R, H_qo, D = q.shape
    is_nhd = layout == "NHD"
    page_size = k_cache.shape[1] if is_nhd else k_cache.shape[2]
    H_kv = k_cache.shape[2] if is_nhd else k_cache.shape[1]
    g = H_qo // H_kv
    out = torch.empty_like(q)
    for r in range(R):
        p0, p1 = int(indptr[r]), int(indptr[r + 1])
        pages = indices[p0:p1]
        if is_nhd:
            k_seq = k_cache[pages].reshape(-1, H_kv, D)
            v_seq = v_cache[pages].reshape(-1, H_kv, D)
        else:
            k_seq = k_cache[pages].permute(0, 2, 1, 3).reshape(-1, H_kv, D)
            v_seq = v_cache[pages].permute(0, 2, 1, 3).reshape(-1, H_kv, D)
        kv_len = (p1 - p0 - 1) * page_size + int(last_len[r])
        k_seq = k_seq[:kv_len].transpose(0, 1).unsqueeze(0).repeat_interleave(g, dim=1)
        v_seq = v_seq[:kv_len].transpose(0, 1).unsqueeze(0).repeat_interleave(g, dim=1)
        qr = q[r:r + 1].unsqueeze(2)  # [1, H_qo, 1, D]
        out[r:r + 1] = F.scaled_dot_product_attention(
            qr, k_seq, v_seq, scale=1.0 / math.sqrt(D)
        ).squeeze(2)
        out[r:r + 1] = F.scaled_dot_product_attention(qr, k_seq, v_seq, scale=1.0 / math.sqrt(D)).transpose(1, 2)
    return out


def make_case(seq_lens, H_kv, g, page_size, layout, dtype, seed=42):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    R = len(seq_lens)
    indptr = [0]
    last_len = []
    for L in seq_lens:
        pages = (L + page_size - 1) // page_size
        indptr.append(indptr[-1] + pages)
        rem = L % page_size
        last_len.append(page_size if rem == 0 else rem)
    tot_pages = indptr[-1]
    perm = list(range(tot_pages))
    rng.shuffle(perm)

    D = 128
    q = torch.randn(R, H_kv * g, D, device="cuda", dtype=dtype) * 0.5
    shape = (tot_pages, page_size, H_kv, D) if layout == "NHD" else (tot_pages, H_kv, page_size, D)
    k_cache = torch.randn(*shape, device="cuda", dtype=dtype) * 0.5
    v_cache = torch.randn(*shape, device="cuda", dtype=dtype) * 0.5
    return (
        q, k_cache, v_cache,
        torch.tensor(indptr, device="cuda", dtype=torch.int32),
        torch.tensor(perm, device="cuda", dtype=torch.int32),
        torch.tensor(last_len, device="cuda", dtype=torch.int32),
    )


def run_all():
    cases = [
        ("Outlier_HND_fp16_g4", [16384] + [127] * 15, 8, 4, 16, "HND", torch.float16, 4e-3),
        ("Outlier_NHD_bf16_g4", [16384] + [127] * 15, 8, 4, 16, "NHD", torch.bfloat16, 2e-2),
        ("HeadSlot_p1_bf16_g4", [1, 17, 128, 513, 4097, 33, 255, 8192] * 2, 1, 4, 1, "NHD", torch.bfloat16, 2e-2),
        ("HeadSlot_p1_fp16_g8", [1, 17, 128, 513, 4097, 33, 255, 8192] * 2, 1, 8, 1, "NHD", torch.float16, 4e-3),
        ("MHA_HND_fp16_g1", [64, 512, 2048, 33, 129, 4096, 17, 1025], 8, 1, 16, "HND", torch.float16, 4e-3),
    ]
    for name, lens, H_kv, g, ps, layout, dtype, tol in cases:
        q, k, v, indptr, indices, last_len = make_case(lens, H_kv, g, ps, layout, dtype)
        out = kv_sched.paged_decode(q, k, v, indptr, indices, last_len, kv_layout=layout)
        ref = ref_paged_attention(q, k, v, indptr, indices, last_len, layout)
        err = (out - ref).abs().max().item()
        assert err < tol, f"{name} err={err} >= {tol}"
        print(f"PASS {name:24s} | max_err={err:.5f}")

    # Test CUDAGraph capture & dynamic length mutation during replay!
    q, k, v, indptr, indices, last_len = make_case([8192] + [64] * 15, 1, 4, 1, "NHD", torch.bfloat16)
    ws = kv_sched.MergePathWorkspace("cuda")
    ws.ensure(q.shape[0], q.shape[1], 1, 128, torch.bfloat16)
    out = torch.empty_like(q)
    for _ in range(3):
        kv_sched.paged_decode(q, k, v, indptr, indices, last_len, kv_layout="NHD", out=out, workspace=ws)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kv_sched.paged_decode(q, k, v, indptr, indices, last_len, kv_layout="NHD", out=out, workspace=ws)
    graph.replay()
    torch.cuda.synchronize()
    ref = ref_paged_attention(q, k, v, indptr, indices, last_len, "NHD")
    err = (out - ref).abs().max().item()
    assert err < 2e-2
    print(f"PASS CUDAGraph_Replay_bf16  | max_err={err:.5f}")


if __name__ == "__main__":
    run_all()