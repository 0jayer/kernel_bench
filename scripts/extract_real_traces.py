import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


# Global capture state populated during each forward pass
CAPTURE = {
    "enabled": False,
    "mode": "prefill",  # "prefill" or "decode"
    "adakv_budgets": {},  # layer_idx -> list[int] of length 8
    "twilight_g1": {},    # layer_idx -> list[int] of length 8
    "twilight_g4": {},    # layer_idx -> list[int] of length 8
}

ADAKV_KEEP_RATIO = 0.25
ADAKV_OBS_WINDOW = 32
TWILIGHT_TOP_P = 0.90


def trace_capture_attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
):
    n_rep = getattr(module, "num_key_value_groups", 1)
    k_rep = repeat_kv(key, n_rep)
    v_rep = repeat_kv(value, n_rep)
    q_len = query.shape[2]
    kv_len = key.shape[2]
    if scaling is None:
        scaling = query.shape[-1] ** -0.5

    if not CAPTURE["enabled"]:
        out = F.scaled_dot_product_attention(
            query,
            k_rep,
            v_rep,
            attn_mask=attention_mask,
            dropout_p=0.0,
            scale=scaling,
            is_causal=(attention_mask is None and q_len > 1),
        )
        return out.transpose(1, 2).contiguous(), None

    layer_idx = module.layer_idx
    h_kv = key.shape[1]

    if CAPTURE["mode"] == "prefill" and q_len > 1:
        # Run fast SDPA for forward pass
        out = F.scaled_dot_product_attention(
            query,
            k_rep,
            v_rep,
            attn_mask=attention_mask,
            dropout_p=0.0,
            scale=scaling,
            is_causal=(attention_mask is None),
        )
        # Compute Ada-KV / SnapKV observation-window attention scores in FP32
        w_obs = min(ADAKV_OBS_WINDOW, q_len)
        q_obs = query[:, :, -w_obs:, :].float()
        logits = torch.matmul(q_obs, k_rep.float().transpose(-2, -1)) * scaling
        # Causal mask for the last w_obs queries against kv_len keys
        q_pos = torch.arange(kv_len - w_obs, kv_len, device=logits.device)[:, None]
        k_pos = torch.arange(kv_len, device=logits.device)[None, :]
        logits = logits.masked_fill(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        # Sum attention over observation queries, exclude observation window from selection
        obs_scores = probs.sum(dim=2)[0]  # [H_qo, kv_len]
        if kv_len > w_obs:
            hist_scores = obs_scores[:, : kv_len - w_obs]
            pooled = F.max_pool1d(
                hist_scores.unsqueeze(0), kernel_size=7, stride=1, padding=3
            )[0]  # [H_qo, kv_len - w_obs]
            # Aggregate per KV head group (max across g query heads)
            kv_scores = pooled.view(h_kv, n_rep, -1).amax(dim=1)  # [H_kv, hist_len]
            hist_len = kv_scores.shape[1]
            total_budget = max(h_kv, int(round(ADAKV_KEEP_RATIO * h_kv * kv_len)))
            hist_budget = max(0, total_budget - h_kv * w_obs)
            hist_budget = min(hist_budget, h_kv * hist_len)
            if hist_budget > 0:
                _, top_idx = torch.topk(kv_scores.reshape(-1), k=hist_budget, sorted=False)
                head_ids = top_idx // hist_len
                counts = torch.bincount(head_ids, minlength=h_kv) + w_obs
            else:
                counts = torch.full((h_kv,), w_obs, dtype=torch.long, device=logits.device)
            CAPTURE["adakv_budgets"][layer_idx] = [max(16, int(c)) for c in counts.tolist()]
        else:
            CAPTURE["adakv_budgets"][layer_idx] = [max(16, kv_len)] * h_kv

        return out.transpose(1, 2).contiguous(), None

    # Decode step (q_len == 1): compute exact probabilities & extract Twilight top-p counts
    logits = torch.matmul(query.float(), k_rep.float().transpose(-2, -1)) * scaling
    probs = torch.softmax(logits, dim=-1)  # [1, H_qo, 1, kv_len]
    out = torch.matmul(probs.to(v_rep.dtype), v_rep)

    p_flat = probs[0, :, 0, :]  # [H_qo, kv_len]
    sorted_p, sorted_idx = torch.sort(p_flat, dim=-1, descending=True)
    cdf = torch.cumsum(sorted_p, dim=-1)
    # Include the token that crosses TWILIGHT_TOP_P
    keep_sorted = (cdf - sorted_p) < TWILIGHT_TOP_P
    keep_sorted[:, 0] = True  # always keep at least 1 token

    # Scatter back to token-position mask [H_qo, kv_len]
    keep_mask = torch.zeros_like(keep_sorted)
    keep_mask.scatter_(1, sorted_idx, keep_sorted)

    # g=1 per-head counts (take first Q head of each KV group)
    g1_counts = keep_mask.view(h_kv, n_rep, kv_len)[:, 0, :].sum(dim=-1)
    # g=4 Group-Varlen union counts (union across all g Q heads sharing each KV head)
    g4_counts = keep_mask.view(h_kv, n_rep, kv_len).any(dim=1).sum(dim=-1)

    CAPTURE["twilight_g1"][layer_idx] = [max(16, int(c)) for c in g1_counts.tolist()]
    CAPTURE["twilight_g4"][layer_idx] = [max(16, int(c)) for c in g4_counts.tolist()]

    return out.transpose(1, 2).contiguous(), None


def format_sharegpt_text(conv_list) -> str:
    parts = []
    for turn in conv_list:
        role = turn.get("from", "user")
        val = turn.get("value", "")
        if val:
            parts.append(f"{role}: {val}")
    return "\n".join(parts)


def write_trace(path: Path, header_comment: str, mode: str, rows_per_layer: list[list[int]]):
    # rows_per_layer: list of L layers, each containing R integers
    num_layers = len(rows_per_layer)
    num_rows = len(rows_per_layer[0])
    with open(path, "w") as f:
        f.write(f"# {header_comment}\n")
        f.write(f"mode={mode}\n")
        f.write(f"layers={num_layers} rows={num_rows}\n")
        for row_vals in rows_per_layer:
            f.write(" ".join(str(x) for x in row_vals) + "\n")


def summarize(name: str, vals: list[int]):
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    print(
        f"  {name}: count={n}, min={s[0]}, p50={s[n//2]}, p95={s[int(0.95*(n-1))]}, "
        f"max={s[-1]}, mean={mean:.1f}"
    )


def main():
    random.seed(42)
    torch.manual_seed(42)
    trace_dir = Path("traces")
    trace_dir.mkdir(exist_ok=True)

    model_id = "Qwen/Qwen3-4B"
    print(f"Loading tokenizer for {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    print("Downloading ShareGPT_V3_unfiltered_cleaned_split.json...")
    sg_path = hf_hub_download(
        repo_id="anon8231489123/ShareGPT_Vicuna_unfiltered",
        filename="ShareGPT_V3_unfiltered_cleaned_split.json",
        repo_type="dataset",
    )
    with open(sg_path, "r") as f:
        sg_data = json.load(f)

    # Sample 1,000 ShareGPT conversations, tokenize, keep >= 64 and <= 16384 tokens
    sg_indices = random.sample(range(len(sg_data)), min(1500, len(sg_data)))
    sg_lens = []
    sg_long_texts = []
    for idx in sg_indices:
        text = format_sharegpt_text(sg_data[idx].get("conversations", []))
        if len(text) < 100:
            continue
        toks = tokenizer(text, truncation=True, max_length=16384)["input_ids"]
        n_tok = len(toks)
        if n_tok >= 64:
            sg_lens.append(n_tok)
            if 512 <= n_tok <= 4096 and len(sg_long_texts) < 32:
                sg_long_texts.append((toks, text))
        if len(sg_lens) >= 256 and len(sg_long_texts) >= 32:
            break

    sg_lens = sg_lens[:256]
    write_trace(
        trace_dir / "sharegpt_qwen3.trace",
        "source=ShareGPT_V3_unfiltered_cleaned_split tokenizer=Qwen/Qwen3-4B",
        "request",
        [sg_lens],
    )
    summarize("ShareGPT_Real (256 requests)", sg_lens)

    print("Downloading THUDM/LongBench-v2 data.json...")
    lb_path = hf_hub_download(
        repo_id="THUDM/LongBench-v2",
        filename="data.json",
        repo_type="dataset",
    )
    with open(lb_path, "r") as f:
        lb_data = json.load(f)

    lb_indices = random.sample(range(len(lb_data)), min(128, len(lb_data)))
    prompts_toks = []
    # Mix 32 LongBench-v2 prompts (1024..4096 tokens) + 32 ShareGPT prompts (512..4096 tokens)
    for idx in lb_indices:
        ctx = lb_data[idx].get("context", "")
        q = lb_data[idx].get("question", "")
        text = f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer:"
        toks = tokenizer(text, truncation=True, max_length=4096)["input_ids"]
        if len(toks) >= 512:
            prompts_toks.append(toks)
        if len(prompts_toks) >= 32:
            break
    for toks, _ in sg_long_texts[: 64 - len(prompts_toks)]:
        prompts_toks.append(toks)

    print(f"Prepared {len(prompts_toks)} real prompts (lengths {min(len(t) for t in prompts_toks)}..{max(len(t) for t in prompts_toks)}).")

    ALL_ATTENTION_FUNCTIONS.register("trace_capture", trace_capture_attention)
    print(f"Loading {model_id} in bfloat16 onto GPU...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="trace_capture",
    ).to("cuda")
    model.eval()
    num_layers = model.config.num_hidden_layers
    h_kv = model.config.num_key_value_heads

    # Per-layer storage: adakv[layer] = list of 64*8 ints
    adakv_layers = [[] for _ in range(num_layers)]
    tw1_layers = [[] for _ in range(num_layers)]
    tw4_layers = [[] for _ in range(num_layers)]

    with torch.no_grad():
        for p_idx, toks in enumerate(prompts_toks):
            input_ids = torch.tensor([toks], dtype=torch.long, device="cuda")
            CAPTURE["adakv_budgets"].clear()
            CAPTURE["twilight_g1"].clear()
            CAPTURE["twilight_g4"].clear()

            # 1) Prefill pass -> capture Ada-KV budgets
            CAPTURE["enabled"] = True
            CAPTURE["mode"] = "prefill"
            out = model(input_ids=input_ids, use_cache=True)
            past_kv = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1:, :], dim=-1)

            # 2) Decode step 1 -> capture Twilight top-p active counts
            CAPTURE["mode"] = "decode"
            _ = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)

            for l in range(num_layers):
                adakv_layers[l].extend(CAPTURE["adakv_budgets"][l])
                tw1_layers[l].extend(CAPTURE["twilight_g1"][l])
                tw4_layers[l].extend(CAPTURE["twilight_g4"][l])

            del input_ids, out, past_kv, next_tok
            if (p_idx + 1) % 8 == 0:
                torch.cuda.empty_cache()
                print(f"  Processed {p_idx + 1}/{len(prompts_toks)} prompts...")

    write_trace(
        trace_dir / "adakv_qwen3_4b.trace",
        f"source=LongBenchV2+ShareGPT model={model_id} keep_ratio={ADAKV_KEEP_RATIO} prompts={len(prompts_toks)} h_kv={h_kv}",
        "group_varlen",
        adakv_layers,
    )
    write_trace(
        trace_dir / "twilight_g1_qwen3_4b.trace",
        f"source=LongBenchV2+ShareGPT model={model_id} top_p={TWILIGHT_TOP_P} g=1 prompts={len(prompts_toks)} h_kv={h_kv}",
        "group_varlen",
        tw1_layers,
    )
    write_trace(
        trace_dir / "twilight_g4_qwen3_4b.trace",
        f"source=LongBenchV2+ShareGPT model={model_id} top_p={TWILIGHT_TOP_P} g=4_union prompts={len(prompts_toks)} h_kv={h_kv}",
        "group_varlen",
        tw4_layers,
    )

    mid = num_layers // 2
    print(f"\nLayer {mid} summary across {len(prompts_toks)} prompts x {h_kv} KV heads:")
    summarize("AdaKV_Real (L18)", adakv_layers[mid])
    summarize("Twilight_g1_Real (L18)", tw1_layers[mid])
    summarize("Twilight_g4_Real (L18)", tw4_layers[mid])
    print("\nSaved traces to ./traces/!")


if __name__ == "__main__":
    main()