#!/usr/bin/env python3
"""Measure 36-layer Qwen/Qwen3-4B non-attention decode compute (Eager vs CUDAGraph)."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class Qwen3NonAttnDecodeStep(nn.Module):
    """Runs all real Qwen3-4B weights/ops across 36 layers except the paged attention core."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.layers = model.model.layers
        self.rotary_emb = model.model.rotary_emb
        self.norm = model.model.norm
        self.lm_head = model.lm_head
        cfg = model.config
        self.num_qo_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, 1, hidden_size]
        position_ids: torch.Tensor,   # [B, 1]
        attn_dummy: torch.Tensor,     # [B, 1, num_qo_heads * head_dim]
    ) -> torch.Tensor:
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        B = hidden_states.shape[0]

        for layer in self.layers:
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)
            attn = layer.self_attn

            q = attn.q_proj(normed).view(B, 1, self.num_qo_heads, self.head_dim)
            k = attn.k_proj(normed).view(B, 1, self.num_kv_heads, self.head_dim)
            v = attn.v_proj(normed).view(B, 1, self.num_kv_heads, self.head_dim)

            if hasattr(attn, "q_norm"):
                q = attn.q_norm(q)
            if hasattr(attn, "k_norm"):
                k = attn.k_norm(k)

            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # Simulate writing/consuming the projection tensors without the paged-KV loop
            o_proj_in = attn_dummy + (q[..., :1, :1].sum() * 0.0) + (v[..., :1, :1].sum() * 0.0)
            hidden_states = residual + attn.o_proj(o_proj_in)

            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = residual + layer.mlp(hidden_states)

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits


def bench_callable(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms per 36-layer step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--batches", nargs="+", type=int, default=[4, 16, 64])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("results/qwen3_4b_non_attn.csv"))
    args = parser.parse_args()

    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    print(f"Loading {args.model} ({args.dtype}) onto CUDA...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch_dtype, low_cpu_mem_usage=True
    ).to("cuda").eval()

    step_mod = Qwen3NonAttnDecodeStep(model).eval()
    hidden_size = model.config.hidden_size
    qo_proj_dim = step_mod.num_qo_heads * step_mod.head_dim

    rows = []
    with torch.inference_mode():
        for B in args.batches:
            hidden = torch.randn(B, 1, hidden_size, device="cuda", dtype=torch_dtype)
            pos_ids = torch.full((B, 1), 1024, device="cuda", dtype=torch.long)
            attn_dummy = torch.randn(B, 1, qo_proj_dim, device="cuda", dtype=torch_dtype)

            eager_ms = bench_callable(
                lambda: step_mod(hidden, pos_ids, attn_dummy),
                args.warmup,
                args.iters,
            )

            # Capture full 36-layer non-attention step in a single CUDAGraph
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    out_static = step_mod(hidden, pos_ids, attn_dummy)
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_static = step_mod(hidden, pos_ids, attn_dummy)
            torch.cuda.synchronize()

            graph_ms = bench_callable(lambda: g.replay(), args.warmup, args.iters)
            launch_gap_ms = eager_ms - graph_ms
            del g, out_static, hidden, pos_ids, attn_dummy
            torch.cuda.empty_cache()

            print(
                f"B={B:2d} | Non-Attn 36L: Eager={eager_ms:6.3f} ms | "
                f"CUDAGraph={graph_ms:6.3f} ms | LaunchOverhead={launch_gap_ms:5.3f} ms"
            )
            rows.append({
                "Model": args.model,
                "DType": args.dtype,
                "B": B,
                "Eager_NonAttn_ms": round(eager_ms, 4),
                "CUDAGraph_NonAttn_ms": round(graph_ms, 4),
                "PyTorch_LaunchGap_ms": round(launch_gap_ms, 4),
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()