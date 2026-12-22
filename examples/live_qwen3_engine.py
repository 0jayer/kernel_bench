#!/usr/bin/env python3
"""Live Qwen/Qwen3-4B paged-KV decode engine: quality (--mode verify) & speed (--mode bench)."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

import flashinfer
import kv_sched


@dataclass
class PagedKVState:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    max_pages_per_req: int
    batch_size: int
    k_pages: list[torch.Tensor]       # [num_layers] each [total_pages, page_size, H_kv, D]
    v_pages: list[torch.Tensor]       # [num_layers] each [total_pages, page_size, H_kv, D]
    page_table: torch.Tensor          # [B, max_pages_per_req] int32 (physical page IDs)
    cur_lens: torch.Tensor            # [B] int32 (active KV length per request)
    kv_indptr: torch.Tensor           # [B + 1] int32
    kv_indices: torch.Tensor          # [nnz_active_pages] int32 (static max buffer for graph mode)
    kv_last_page_len: torch.Tensor    # [B] int32
    active_pages: int = 0

    def rebuild_csr(self, static_buffers: bool = False) -> None:
        """Build active CSR (indptr, indices, last_page_len) from page_table & cur_lens."""
        page_counts = (self.cur_lens + self.page_size - 1) // self.page_size
        self.kv_indptr[0] = 0
        torch.cumsum(page_counts, dim=0, out=self.kv_indptr[1:])
        self.kv_last_page_len.copy_(self.cur_lens - (page_counts - 1) * self.page_size)
        cols = torch.arange(self.max_pages_per_req, device=self.cur_lens.device, dtype=torch.int32)
        mask = cols.unsqueeze(0) < page_counts.unsqueeze(1)
        packed = self.page_table[mask].contiguous()
        self.active_pages = int(packed.numel())
        if static_buffers:
            self.kv_indices[:self.active_pages].copy_(packed)
        else:
            self.kv_indices = packed


def build_scattered_paged_kv(
    prefill_k: list[list[torch.Tensor]],
    prefill_v: list[list[torch.Tensor]],
    prompt_lens: list[int],
    max_new_tokens: int,
    page_size: int,
    dtype: torch.dtype,
    device: str = "cuda",
    seed: int = 42,
) -> PagedKVState:
    num_layers = len(prefill_k)
    B = len(prompt_lens)
    H_kv = prefill_k[0][0].shape[1]
    D = prefill_k[0][0].shape[2]

    max_pages_per_req = max((L + max_new_tokens + page_size - 1) // page_size for L in prompt_lens)
    # Tight pool: only allocate the pages each request actually needs (+ decode headroom)
    req_max_pages = [(L + max_new_tokens + page_size - 1) // page_size for L in prompt_lens]
    total_pages = sum(req_max_pages)

    perm = list(range(total_pages))
    random.Random(seed).shuffle(perm)
    page_table = torch.zeros((B, max_pages_per_req), dtype=torch.int32, device=device)
    cursor = 0
    for r, npg in enumerate(req_max_pages):
        page_table[r, :npg] = torch.tensor(perm[cursor:cursor + npg], dtype=torch.int32, device=device)
        cursor += npg

    k_pages = [torch.zeros((total_pages, page_size, H_kv, D), dtype=dtype, device=device) for _ in range(num_layers)]
    v_pages = [torch.zeros((total_pages, page_size, H_kv, D), dtype=dtype, device=device) for _ in range(num_layers)]

    for r, L in enumerate(prompt_lens):
        n_pages = (L + page_size - 1) // page_size
        phys_ids = page_table[r, :n_pages].tolist()
        for l in range(num_layers):
            kr = prefill_k[l][r]
            vr = prefill_v[l][r]
            for p_rel, phys_id in enumerate(phys_ids):
                t0 = p_rel * page_size
                t1 = min(L, t0 + page_size)
                k_pages[l][phys_id, :t1 - t0].copy_(kr[t0:t1])
                v_pages[l][phys_id, :t1 - t0].copy_(vr[t0:t1])

    cur_lens = torch.tensor(prompt_lens, dtype=torch.int32, device=device)
    state = PagedKVState(
        num_layers=num_layers,
        num_kv_heads=H_kv,
        head_dim=D,
        page_size=page_size,
        max_pages_per_req=max_pages_per_req,
        batch_size=B,
        k_pages=k_pages,
        v_pages=v_pages,
        page_table=page_table,
        cur_lens=cur_lens,
        kv_indptr=torch.zeros(B + 1, dtype=torch.int32, device=device),
        kv_indices=torch.zeros(total_pages, dtype=torch.int32, device=device),
        kv_last_page_len=torch.ones(B, dtype=torch.int32, device=device),
    )
    state.rebuild_csr(static_buffers=True)
    return state


@torch.inference_mode()
def prefill_prompts_sdpa(
    model,
    prompt_ids_list: list[list[int]],
    chunk_size: int = 1024,
) -> tuple[list[list[torch.Tensor]], list[list[torch.Tensor]], torch.Tensor]:
    """True chunked causal prefill (low activation VRAM, zero repeat_interleave copy)."""
    num_layers = len(model.model.layers)
    H_qo = model.config.num_attention_heads
    H_kv = model.config.num_key_value_heads
    D = getattr(model.config, "head_dim", model.config.hidden_size // H_qo)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    all_k: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    all_v: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    first_logits = []

    for ids in prompt_ids_list:
        L = len(ids)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        pos_ids = torch.arange(L, dtype=torch.long, device=device).unsqueeze(0)
        hidden = model.model.embed_tokens(input_ids)
        cos, sin = model.model.rotary_emb(hidden, pos_ids)

        for l, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            k_layer = torch.empty((L, H_kv, D), dtype=dtype, device=device)
            v_layer = torch.empty((L, H_kv, D), dtype=dtype, device=device)

            for s0 in range(0, L, chunk_size):
                s1 = min(L, s0 + chunk_size)
                clen = s1 - s0
                h_c = hidden[:, s0:s1, :]
                normed_c = layer.input_layernorm(h_c)

                qc = attn.q_proj(normed_c).view(1, clen, H_qo, D)
                kc = attn.k_proj(normed_c).view(1, clen, H_kv, D)
                vc = attn.v_proj(normed_c).view(1, clen, H_kv, D)
                if hasattr(attn, "q_norm"):
                    qc = attn.q_norm(qc)
                if hasattr(attn, "k_norm"):
                    kc = attn.k_norm(kc)
                qc = qc.transpose(1, 2)  # [1, H_qo, clen, D]
                kc = kc.transpose(1, 2)  # [1, H_kv, clen, D]
                vc = vc.transpose(1, 2)  # [1, H_kv, clen, D]
                qc, kc = apply_rotary_pos_emb(qc, kc, cos[:, s0:s1, :], sin[:, s0:s1, :])

                k_layer[s0:s1].copy_(kc[0].transpose(0, 1))
                v_layer[s0:s1].copy_(vc[0].transpose(0, 1))

                k_view = k_layer[:s1].transpose(0, 1).unsqueeze(0)  # [1, H_kv, s1, D]
                v_view = v_layer[:s1].transpose(0, 1).unsqueeze(0)
                if s0 == 0:
                    attn_c = F.scaled_dot_product_attention(
                        qc, k_view, v_view, is_causal=True, enable_gqa=True
                    )
                else:
                    q_pos = torch.arange(s0, s1, device=device)[:, None]
                    k_pos = torch.arange(0, s1, device=device)[None, :]
                    cmask = k_pos <= q_pos
                    attn_c = F.scaled_dot_product_attention(
                        qc, k_view, v_view, attn_mask=cmask, enable_gqa=True
                    )

                attn_c = attn_c.transpose(1, 2).contiguous().view(1, clen, H_qo * D)
                h_mid = h_c + attn.o_proj(attn_c)
                hidden[:, s0:s1, :] = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))

            all_k[l].append(k_layer)
            all_v[l].append(v_layer)

        last_hidden = model.model.norm(hidden[:, -1:, :])
        first_logits.append(model.lm_head(last_hidden)[0, 0].float())

    return all_k, all_v, torch.stack(first_logits, dim=0)


def sdpa_paged_decode(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    kv_state: PagedKVState,
    sm_scale: float,
) -> torch.Tensor:
    B, H_qo, D = q.shape
    H_kv = kv_state.num_kv_heads
    g = H_qo // H_kv
    out = torch.empty_like(q)
    for r in range(B):
        L = int(kv_state.cur_lens[r])
        n_pages = (L + kv_state.page_size - 1) // kv_state.page_size
        phys = kv_state.page_table[r, :n_pages]
        kr = k_pages[phys].reshape(-1, H_kv, D)[:L].transpose(0, 1).unsqueeze(0).repeat_interleave(g, dim=1)
        vr = v_pages[phys].reshape(-1, H_kv, D)[:L].transpose(0, 1).unsqueeze(0).repeat_interleave(g, dim=1)
        qr = q[r:r + 1].unsqueeze(2)
        out[r:r + 1] = F.scaled_dot_product_attention(qr, kr, vr, scale=sm_scale).squeeze(2)
    return out


def decode_body_static(
    model,
    token_ids: torch.Tensor,    # [B] int64
    kv_state: PagedKVState,
    phys_page: torch.Tensor,    # [B] int32 (precomputed target page slot for append)
    tok_in_page: torch.Tensor,  # [B] int32 (precomputed offset inside page)
    attn_fn,
) -> torch.Tensor:
    """Pure GPU 36-layer decode step with static tensor addresses (100% CUDAGraph-safe)."""
    B = token_ids.shape[0]
    H_qo = model.config.num_attention_heads
    H_kv = kv_state.num_kv_heads
    D = kv_state.head_dim

    pos_ids = (kv_state.cur_lens - 1).to(torch.long).unsqueeze(1)
    hidden = model.model.embed_tokens(token_ids.unsqueeze(1))
    cos, sin = model.model.rotary_emb(hidden, pos_ids)

    for l, layer in enumerate(model.model.layers):
        residual = hidden
        normed = layer.input_layernorm(hidden)
        attn = layer.self_attn
        q = attn.q_proj(normed).view(B, 1, H_qo, D)
        k = attn.k_proj(normed).view(B, 1, H_kv, D)
        v = attn.v_proj(normed).view(B, 1, H_kv, D)
        if hasattr(attn, "q_norm"):
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm"):
            k = attn.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        kv_state.k_pages[l][phys_page, tok_in_page] = k.squeeze(2)
        kv_state.v_pages[l][phys_page, tok_in_page] = v.squeeze(2)

        q_dec = q.squeeze(2).contiguous()
        attn_out = attn_fn(l, q_dec)
        hidden = residual + attn.o_proj(attn_out.view(B, 1, H_qo * D))
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    return model.lm_head(model.model.norm(hidden))[:, 0, :]


@torch.inference_mode()
def decode_one_step(
    model,
    token_ids: torch.Tensor,
    kv_state: PagedKVState,
    backend: str,
    fi_wrapper=None,
    kv_ws: kv_sched.MergePathWorkspace | None = None,
) -> torch.Tensor:
    B = token_ids.shape[0]
    H_qo = model.config.num_attention_heads
    H_kv = kv_state.num_kv_heads
    D = kv_state.head_dim
    sm_scale = 1.0 / math.sqrt(D)
    device = token_ids.device

    page_rel = kv_state.cur_lens // kv_state.page_size
    tok_in_page = kv_state.cur_lens % kv_state.page_size
    phys_page = kv_state.page_table[torch.arange(B, device=device), page_rel]

    kv_state.cur_lens.add_(1)
    kv_state.rebuild_csr(static_buffers=True)

    if backend == "flashinfer":
        fi_wrapper.plan(
            kv_state.kv_indptr,
            kv_state.kv_indices[:kv_state.active_pages],
            kv_state.kv_last_page_len,
            num_qo_heads=H_qo,
            num_kv_heads=H_kv,
            head_dim=D,
            page_size=kv_state.page_size,
            sm_scale=sm_scale,
            q_data_type=model.dtype,
            kv_data_type=model.dtype,
            non_blocking=True,
        )

    def attn_fn(l: int, q_dec: torch.Tensor) -> torch.Tensor:
        if backend == "sdpa":
            return sdpa_paged_decode(q_dec, kv_state.k_pages[l], kv_state.v_pages[l], kv_state, sm_scale)
        if backend == "flashinfer":
            return fi_wrapper.run(q_dec, (kv_state.k_pages[l], kv_state.v_pages[l]))
        return kv_sched.paged_decode(
            q_dec, kv_state.k_pages[l], kv_state.v_pages[l],
            kv_state.kv_indptr, kv_state.kv_indices[:kv_state.active_pages], kv_state.kv_last_page_len,
            kv_layout="NHD", sm_scale=sm_scale, workspace=kv_ws,
        )

    return decode_body_static(model, token_ids, kv_state, phys_page, tok_in_page, attn_fn).float()


def compare_logits(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
    diff = (a - b).abs()
    cos = F.cosine_similarity(a, b, dim=-1).mean().item()
    top1 = (a.argmax(dim=-1) == b.argmax(dim=-1)).float().mean().item() * 100.0
    print(
        f"  {name:24s} | max_diff={diff.max().item():7.4f} | "
        f"mean_diff={diff.mean().item():7.5f} | cos={cos:.6f} | top1_match={top1:5.1f}%"
    )


def run_verify(args) -> None:
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    print(f"Loading {args.model} ({args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch_dtype, low_cpu_mem_usage=True
    ).to("cuda").eval()

    prompts_raw = [
        "Explain what Sparse Matrix-Vector Multiplication (SpMV) is in two sentences.",
        "Write a short Python function that computes the Fibonacci sequence iteratively.",
        "If a train travels 120 km in 1.5 hours and then 90 km in 1 hour, what is its average speed?",
        (
            "Summarize the key trade-off in GPU KV-cache scheduling during autoregressive LLM decode. "
            "When serving multiple requests simultaneously, dynamic pruning methods such as Ada-KV and "
            "Twilight retain different numbers of tokens for each request and each KV head. This creates "
            "severe load imbalance across GPU Streaming Multiprocessors if the scheduler only assigns one "
            "threadblock per request. Splitting long KV caches evenly across threadblocks fixes SM "
            "underutilization, while computing the split plan directly on the GPU avoids CPU synchronization "
            "and preserves CUDA Graph compatibility."
        ),
    ]
    prompt_ids_list = [
        tokenizer.encode(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
            add_special_tokens=False,
        )
        for p in prompts_raw
    ]
    prompt_lens = [len(x) for x in prompt_ids_list]
    print(f"Prefilling {len(prompts_raw)} prompts (lens={prompt_lens}, page_size={args.page_size})...")

    prefill_k, prefill_v, first_logits = prefill_prompts_sdpa(model, prompt_ids_list)
    first_tokens = first_logits.argmax(dim=-1)

    fi_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    fi_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        fi_ws, kv_layout="NHD", use_tensor_cores=True
    )
    kv_ws = kv_sched.MergePathWorkspace("cuda")

    step0_logits: dict[str, torch.Tensor] = {}
    gen_ids: dict[str, list[list[int]]] = {}

    for backend in ("sdpa", "flashinfer", "kv_sched"):
        kv_state = build_scattered_paged_kv(
            prefill_k, prefill_v, prompt_lens, args.max_new_tokens,
            args.page_size, torch_dtype, device="cuda", seed=42,
        )
        cur_tok = first_tokens.clone()
        seqs = [[int(t)] for t in cur_tok.tolist()]
        for step in range(args.max_new_tokens - 1):
            logits = decode_one_step(model, cur_tok, kv_state, backend, fi_wrapper=fi_wrapper, kv_ws=kv_ws)
            if step == 0:
                step0_logits[backend] = logits.clone()
            cur_tok = logits.argmax(dim=-1)
            for r, t in enumerate(cur_tok.tolist()):
                seqs[r].append(int(t))
        gen_ids[backend] = seqs
        del kv_state
        torch.cuda.empty_cache()

    print("\n=== [1] First Decode-Step Logit Parity (36 Layers, Scattered NHD Pages) ===")
    compare_logits("kv_sched vs flashinfer", step0_logits["kv_sched"], step0_logits["flashinfer"])
    compare_logits("kv_sched vs sdpa", step0_logits["kv_sched"], step0_logits["sdpa"])
    compare_logits("flashinfer vs sdpa", step0_logits["flashinfer"], step0_logits["sdpa"])

    print(f"\n=== [2] {args.max_new_tokens}-Token Greedy Decode Agreement ===")
    for name, a, b in [
        ("kv_sched vs flashinfer", gen_ids["kv_sched"], gen_ids["flashinfer"]),
        ("kv_sched vs sdpa", gen_ids["kv_sched"], gen_ids["sdpa"]),
        ("flashinfer vs sdpa", gen_ids["flashinfer"], gen_ids["sdpa"]),
    ]:
        total = sum(len(x) for x in a)
        exact = sum(int(ta == tb) for sa, sb in zip(a, b) for ta, tb in zip(sa, sb))
        first_divs = [
            next((i for i, (ta, tb) in enumerate(zip(sa, sb)) if ta != tb), None)
            for sa, sb in zip(a, b)
        ]
        print(f"  {name:24s} | token_match={100.0 * exact / total:5.1f}% ({exact}/{total}) | first_div={first_divs}")

    print("\n=== [3] Sample Generated Output (Prompt 0 & Prompt 2) ===")
    for idx in (0, 2):
        print(f"\n--- Prompt {idx} ---")
        for backend in ("sdpa", "flashinfer", "kv_sched"):
            txt = tokenizer.decode(gen_ids[backend][idx], skip_special_tokens=True).replace("\n", " ")
            print(f"  [{backend:10s}] {txt[:220]}")


@torch.inference_mode()
def run_bench(args) -> None:
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    B = args.batch_size
    long_len = args.long_len
    short_len = args.short_len
    ps = args.page_size
    new_toks = args.max_new_tokens
    warmup = 8
    total_steps = warmup + new_toks

    print(f"Loading {args.model} ({args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch_dtype, low_cpu_mem_usage=True
    ).to("cuda").eval()

    H_qo = model.config.num_attention_heads
    H_kv = model.config.num_key_value_heads
    D = getattr(model.config, "head_dim", model.config.hidden_size // H_qo)
    sm_scale = 1.0 / math.sqrt(D)
    num_layers = len(model.model.layers)

    # Real readable context for request 0 (skewed long request) + short requests
    base_para = (
        "Dynamic KV-cache pruning and continuous batching create uneven request lengths across "
        "scattered GPU memory pages. Load-balanced 2D Merge-Path scheduling partitions total KV "
        "work evenly across Streaming Multiprocessors without CPU planning or breaking CUDA Graphs. "
    )
    long_ids = tokenizer.encode(base_para * 800, add_special_tokens=False)[:long_len - 24]
    long_q = tokenizer.encode(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": tokenizer.decode(long_ids) + "\nSummarize the main idea in one sentence."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ),
        add_special_tokens=False,
    )
    short_text = "In one sentence, explain why GPU memory bandwidth matters for LLM decoding."
    short_ids = tokenizer.encode(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": short_text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ),
        add_special_tokens=False,
    )
    # Pad/trim short_ids cleanly to short_len while keeping a valid real prompt tail
    if len(short_ids) < short_len:
        pad_prefix = tokenizer.encode("Background context. " * 40, add_special_tokens=False)[:short_len - len(short_ids)]
        short_ids = pad_prefix + short_ids
    else:
        short_ids = short_ids[-short_len:]

    prompt_lens = [len(long_q)] + [len(short_ids)] * (B - 1)
    print(f"Building mixed_skew batch: B={B} | req0={prompt_lens[0]} toks | req1..{B-1}={prompt_lens[1]} toks | page_size={ps}")

    # Prefill request 0 (long) and 1 copy of short prompt (cloning saves prefill time)
    pk_long, pv_long, fl_long = prefill_prompts_sdpa(model, [long_q], chunk_size=1024)
    pk_long = [[t.cpu() for t in layer_list] for layer_list in pk_long]
    pv_long = [[t.cpu() for t in layer_list] for layer_list in pv_long]
    torch.cuda.empty_cache()
    pk_short, pv_short, fl_short = prefill_prompts_sdpa(model, [short_ids], chunk_size=1024)
    first_tokens = torch.cat([fl_long.argmax(dim=-1), fl_short.argmax(dim=-1).repeat(B - 1)], dim=0)

    # Pack into scattered NHD paged KV cache reserving room for all warmup + timed decode steps
    req_max_pages = [(L + total_steps + ps - 1) // ps for L in prompt_lens]
    max_pages_per_req = max(req_max_pages)
    total_pages = sum(req_max_pages)
    perm = list(range(total_pages))
    random.Random(123).shuffle(perm)
    page_table = torch.zeros((B, max_pages_per_req), dtype=torch.int32, device="cuda")
    cursor = 0
    for r, npg in enumerate(req_max_pages):
        page_table[r, :npg] = torch.tensor(perm[cursor:cursor + npg], dtype=torch.int32, device="cuda")
        cursor += npg

    k_pages = [torch.zeros((total_pages, ps, H_kv, D), dtype=torch_dtype, device="cuda") for _ in range(num_layers)]
    v_pages = [torch.zeros((total_pages, ps, H_kv, D), dtype=torch_dtype, device="cuda") for _ in range(num_layers)]
    for r, L in enumerate(prompt_lens):
        n_pages = (L + ps - 1) // ps
        phys_ids = page_table[r, :n_pages].tolist()
        for l in range(num_layers):
            kr = pk_long[l][0] if r == 0 else pk_short[l][0]
            vr = pv_long[l][0] if r == 0 else pv_short[l][0]
            for p_rel, phys_id in enumerate(phys_ids):
                t0, t1 = p_rel * ps, min(L, (p_rel + 1) * ps)
                k_pages[l][phys_id, :t1 - t0].copy_(kr[t0:t1])
                v_pages[l][phys_id, :t1 - t0].copy_(vr[t0:t1])
    del pk_long, pv_long, pk_short, pv_short
    torch.cuda.empty_cache()

    kv_state = PagedKVState(
        num_layers=num_layers, num_kv_heads=H_kv, head_dim=D, page_size=ps,
        max_pages_per_req=max_pages_per_req, batch_size=B,
        k_pages=k_pages, v_pages=v_pages, page_table=page_table,
        cur_lens=torch.tensor(prompt_lens, dtype=torch.int32, device="cuda"),
        kv_indptr=torch.zeros(B + 1, dtype=torch.int32, device="cuda"),
        kv_indices=torch.zeros(total_pages, dtype=torch.int32, device="cuda"),
        kv_last_page_len=torch.ones(B, dtype=torch.int32, device="cuda"),
    )
    init_lens = kv_state.cur_lens.clone()
    kv_state.rebuild_csr(static_buffers=True)

    # Pre-allocated FlashInfer & kv_sched buffers
    fi_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    fi_eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        fi_ws, kv_layout="NHD", use_tensor_cores=True
    )
    fi_graph_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        fi_ws, kv_layout="NHD", use_cuda_graph=True, use_tensor_cores=True,
        paged_kv_indptr_buffer=kv_state.kv_indptr,
        paged_kv_indices_buffer=kv_state.kv_indices,
        paged_kv_last_page_len_buffer=kv_state.kv_last_page_len,
    )
    kv_ws = kv_sched.MergePathWorkspace("cuda")
    kv_ws.ensure(B, H_qo, H_kv, D, torch_dtype)

    # Static buffers for CUDAGraph capture
    static_tok = first_tokens.clone()
    static_phys = torch.zeros(B, dtype=torch.int32, device="cuda")
    static_off = torch.zeros(B, dtype=torch.int32, device="cuda")
    batch_arange = torch.arange(B, device="cuda")

    def reset_state():
        kv_state.cur_lens.copy_(init_lens)
        kv_state.rebuild_csr(static_buffers=True)
        static_tok.copy_(first_tokens)

    def advance_slot_ptrs():
        page_rel = kv_state.cur_lens // ps
        static_off.copy_(kv_state.cur_lens % ps)
        static_phys.copy_(kv_state.page_table[batch_arange, page_rel])
        prev_pages = (kv_state.cur_lens + ps - 1) // ps
        kv_state.cur_lens.add_(1)
        new_pages = (kv_state.cur_lens + ps - 1) // ps
        crossed = bool((new_pages != prev_pages).any().item())
        if crossed:
            kv_state.rebuild_csr(static_buffers=True)
        else:
            kv_state.kv_last_page_len.copy_(kv_state.cur_lens - (new_pages - 1) * ps)
        return crossed

    # 1) Capture reusable CUDAGraph for kv_sched_graph (never needs replanning!)
    reset_state()
    def ks_attn(l, q_dec):
        return kv_sched.paged_decode(
            q_dec, kv_state.k_pages[l], kv_state.v_pages[l],
            kv_state.kv_indptr, kv_state.kv_indices, kv_state.kv_last_page_len,
            kv_layout="NHD", sm_scale=sm_scale, workspace=kv_ws,
        )
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            out_ks = decode_body_static(model, static_tok, kv_state, static_phys, static_off, ks_attn)
    torch.cuda.current_stream().wait_stream(s)
    g_ks = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ks):
        out_ks = decode_body_static(model, static_tok, kv_state, static_phys, static_off, ks_attn)
    torch.cuda.synchronize()

    # 2) Capture reusable CUDAGraph for flashinfer_graph (must re-plan on page crossings!)
    reset_state()
    fi_graph_w.plan(
        kv_state.kv_indptr, kv_state.kv_indices[:kv_state.active_pages], kv_state.kv_last_page_len,
        num_qo_heads=H_qo, num_kv_heads=H_kv, head_dim=D, page_size=ps,
        sm_scale=sm_scale, q_data_type=torch_dtype, kv_data_type=torch_dtype, non_blocking=True,
    )
    def fi_g_attn(l, q_dec):
        return fi_graph_w.run(q_dec, (kv_state.k_pages[l], kv_state.v_pages[l]))
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            out_fi = decode_body_static(model, static_tok, kv_state, static_phys, static_off, fi_g_attn)
    torch.cuda.current_stream().wait_stream(s)
    g_fi = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fi):
        out_fi = decode_body_static(model, static_tok, kv_state, static_phys, static_off, fi_g_attn)
    torch.cuda.synchronize()

    results = []
    gen_samples = {}
    step0_check = {}

    for name in ("flashinfer_eager", "flashinfer_graph", "kv_sched_eager", "kv_sched_graph"):
        torch.cuda.reset_peak_memory_stats()
        reset_state()
        if name == "flashinfer_graph":
            fi_graph_w.plan(
                kv_state.kv_indptr, kv_state.kv_indices[:kv_state.active_pages], kv_state.kv_last_page_len,
                num_qo_heads=H_qo, num_kv_heads=H_kv, head_dim=D, page_size=ps,
                sm_scale=sm_scale, q_data_type=torch_dtype, kv_data_type=torch_dtype, non_blocking=True,
            )
        gen_req0 = []
        t0 = None
        for step in range(total_steps):
            if step == warmup:
                torch.cuda.synchronize()
                t0 = perf_counter()
            crossed = advance_slot_ptrs()

            if name == "flashinfer_eager":
                fi_eager.plan(
                    kv_state.kv_indptr, kv_state.kv_indices[:kv_state.active_pages], kv_state.kv_last_page_len,
                    num_qo_heads=H_qo, num_kv_heads=H_kv, head_dim=D, page_size=ps,
                    sm_scale=sm_scale, q_data_type=torch_dtype, kv_data_type=torch_dtype, non_blocking=True,
                )
                logits = decode_body_static(
                    model, static_tok, kv_state, static_phys, static_off,
                    lambda l, q_dec: fi_eager.run(q_dec, (kv_state.k_pages[l], kv_state.v_pages[l])),
                )
            elif name == "flashinfer_graph":
                if crossed:
                    fi_graph_w.plan(
                        kv_state.kv_indptr, kv_state.kv_indices[:kv_state.active_pages], kv_state.kv_last_page_len,
                        num_qo_heads=H_qo, num_kv_heads=H_kv, head_dim=D, page_size=ps,
                        sm_scale=sm_scale, q_data_type=torch_dtype, kv_data_type=torch_dtype, non_blocking=True,
                    )
                g_fi.replay()
                logits = out_fi
            elif name == "kv_sched_eager":
                logits = decode_body_static(model, static_tok, kv_state, static_phys, static_off, ks_attn)
            else:
                g_ks.replay()
                logits = out_ks

            if step == 0:
                step0_check[name] = logits.float().clone()
            next_tok = logits.argmax(dim=-1)
            static_tok.copy_(next_tok)
            if step >= warmup:
                gen_req0.append(int(next_tok[0].item()))

        torch.cuda.synchronize()
        elapsed_ms = (perf_counter() - t0) * 1000.0
        tpot_ms = elapsed_ms / new_toks
        user_tps = 1000.0 / tpot_ms
        batch_tps = B * user_tps
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        results.append((name, tpot_ms, user_tps, batch_tps, peak_gb))
        gen_samples[name] = tokenizer.decode(gen_req0, skip_special_tokens=True).replace("\n", " ")

    fi_e_tpot = results[0][1]
    fi_g_tpot = results[1][1]

    print(f"\n=== Live Qwen3-4B mixed_skew Benchmark (B={B}, req0={prompt_lens[0]}, req1..{B-1}={prompt_lens[1]}, {new_toks} new toks) ===")
    print(f"{'Backend':18s} | {'TPOT(ms)':>8s} | {'User tok/s':>10s} | {'Batch tok/s':>11s} | {'vs FI_Eag':>9s} | {'vs FI_Grp':>9s} | {'VRAM(GB)':>8s}")
    print("-" * 88)
    for name, tpot, utps, btps, vram in results:
        print(
            f"{name:18s} | {tpot:8.2f} | {utps:10.2f} | {btps:11.1f} | "
            f"{fi_e_tpot / tpot:8.3f}x | {fi_g_tpot / tpot:8.3f}x | {vram:8.2f}"
        )

    print("\n=== Live Step-0 Logit Check ===")
    compare_logits("kv_sched_g vs fi_graph", step0_check["kv_sched_graph"], step0_check["flashinfer_graph"])
    print("\n=== Sample Output from Long Request (req0) ===")
    print(f"  [flashinfer_graph] {gen_samples['flashinfer_graph'][:180]}")
    print(f"  [kv_sched_graph  ] {gen_samples['kv_sched_graph'][:180]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["verify", "bench"], default="verify")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--long-len", type=int, default=16384)
    parser.add_argument("--short-len", type=int, default=128)
    args = parser.parse_args()
    if args.mode == "verify":
        run_verify(args)
    else:
        run_bench(args)


if __name__ == "__main__":
    main()