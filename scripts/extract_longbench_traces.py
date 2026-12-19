import gc
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ORIG_SDPA = ALL_ATTENTION_FUNCTIONS["sdpa"]

CAPTURE = {
    "enabled": False,
    "mode": "prefill",
    "adakv_budgets": {},
    "twilight_g1": {},
    "twilight_g4": {},
}

ADAKV_KEEP_RATIO = 0.25
ADAKV_OBS_WINDOW = 32
TWILIGHT_TOP_P = 0.90


def longbench_capture_attention(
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
    attn_output, attn_weights = ORIG_SDPA(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        **kwargs,
    )

    if not CAPTURE["enabled"]:
        return attn_output, attn_weights

    n_rep = getattr(module, "num_key_value_groups", 1)
    q_len = query.shape[2]
    kv_len = key.shape[2]
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    layer_idx = module.layer_idx
    h_kv = key.shape[1]
    head_dim = key.shape[-1]

    if CAPTURE["mode"] == "prefill" and q_len >= ADAKV_OBS_WINDOW:
        w_obs = ADAKV_OBS_WINDOW
        # Broadcast GQA without materializing repeat_kv(key): [h_kv, n_rep, w_obs, D] x [h_kv, 1, D, kv_len]
        q_obs = query[0, :, -w_obs:, :].view(h_kv, n_rep, w_obs, head_dim)
        k_view = key[0].unsqueeze(1).transpose(-2, -1)
        logits = torch.matmul(q_obs, k_view).float() * scaling
        logits = logits.view(h_kv * n_rep, w_obs, kv_len)

        q_pos = torch.arange(kv_len - w_obs, kv_len, device=logits.device)[:, None]
        k_pos = torch.arange(kv_len, device=logits.device)[None, :]
        logits = logits.masked_fill(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        obs_scores = probs.sum(dim=1)  # [H_qo, kv_len]
        hist_scores = obs_scores[:, : kv_len - w_obs]
        pooled = F.max_pool1d(
            hist_scores.unsqueeze(0), kernel_size=7, stride=1, padding=3
        )[0]
        kv_scores = pooled.view(h_kv, n_rep, -1).amax(dim=1)
        hist_len = kv_scores.shape[1]
        total_budget = max(h_kv, int(round(ADAKV_KEEP_RATIO * h_kv * kv_len)))
        hist_budget = min(max(0, total_budget - h_kv * w_obs), h_kv * hist_len)
        if hist_budget > 0:
            _, top_idx = torch.topk(kv_scores.reshape(-1), k=hist_budget, sorted=False)
            counts = torch.bincount(top_idx // hist_len, minlength=h_kv) + w_obs
        else:
            counts = torch.full((h_kv,), w_obs, dtype=torch.long, device=logits.device)
        CAPTURE["adakv_budgets"][layer_idx] = [max(16, int(c)) for c in counts.tolist()]
    elif CAPTURE["mode"] == "decode" and q_len == 1:
        q_dec = query[0, :, 0, :].view(h_kv, n_rep, 1, head_dim)
        k_view = key[0].unsqueeze(1).transpose(-2, -1)
        logits = torch.matmul(q_dec, k_view).float() * scaling
        p_flat = torch.softmax(logits.view(h_kv * n_rep, kv_len), dim=-1)

        sorted_p, sorted_idx = torch.sort(p_flat, dim=-1, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep_sorted = (cdf - sorted_p) < TWILIGHT_TOP_P
        keep_sorted[:, 0] = True
        keep_mask = torch.zeros_like(keep_sorted)
        keep_mask.scatter_(1, sorted_idx, keep_sorted)

        g1_counts = keep_mask.view(h_kv, n_rep, kv_len)[:, 0, :].sum(dim=-1)
        g4_counts = keep_mask.view(h_kv, n_rep, kv_len).any(dim=1).sum(dim=-1)
        CAPTURE["twilight_g1"][layer_idx] = [max(16, int(c)) for c in g1_counts.tolist()]
        CAPTURE["twilight_g4"][layer_idx] = [max(16, int(c)) for c in g4_counts.tolist()]

    return attn_output, attn_weights


def format_longbench_prompt(tokenizer, row: dict) -> list[int]:
    user_content = (
        "Please read the following text and answer the question below.\n\n"
        f"<text>\n{row.get('context', '')}\n</text>\n\n"
        "What is the correct answer to this question: "
        f"{row.get('question', '')}\n\n"
        "Choices:\n"
        f"(A) {row.get('choice_A', '')}\n"
        f"(B) {row.get('choice_B', '')}\n"
        f"(C) {row.get('choice_C', '')}\n"
        f"(D) {row.get('choice_D', '')}\n\n"
        "Format your response as follows: \"The correct answer is (insert answer here)\"."
    )
    messages = [{"role": "user", "content": user_content}]
    try:
        toks = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        toks = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    if hasattr(toks, "input_ids"):
        toks = toks["input_ids"]
    if toks and isinstance(toks[0], list):
        toks = toks[0]
    return list(toks)


def write_trace(path: Path, comment: str, mode: str, rows_per_layer: list[list[int]]):
    with open(path, "w") as f:
        f.write(f"# {comment}\n")
        f.write(f"mode={mode}\n")
        f.write(f"layers={len(rows_per_layer)} rows={len(rows_per_layer[0])}\n")
        for row_vals in rows_per_layer:
            f.write(" ".join(str(x) for x in row_vals) + "\n")


def summarize(name: str, vals: list[int]):
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    print(
        f"  {name:34s}: n={n:4d} min={s[0]:6d} p50={s[n//2]:6d} "
        f"p95={s[int(0.95*(n-1))]:6d} max={s[-1]:6d} mean={mean:8.1f}"
    )


def main():
    random.seed(42)
    torch.manual_seed(42)
    trace_dir = Path("traces")
    trace_dir.mkdir(exist_ok=True)

    model_id = "Qwen/Qwen3-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    lb_path = hf_hub_download(
        repo_id="THUDM/LongBench-v2",
        filename="data.json",
        repo_type="dataset",
    )
    with open(lb_path, "r") as f:
        lb_data = json.load(f)

    all503_capped = []
    eligible_24k = []
    for idx, row in enumerate(lb_data):
        toks = format_longbench_prompt(tokenizer, row)
        all503_capped.append(min(130944, len(toks)))
        if len(toks) <= 24576:
            eligible_24k.append((idx, toks))

    rng_503 = random.Random(42)
    rng_503.shuffle(all503_capped)
    summarize("LongBenchV2_All503 (<=131K cap)", all503_capped)
    write_trace(
        trace_dir / "longbench_v2_all503_131k.trace",
        "source=THUDM/LongBench-v2 all_503 chat_template capped_130944 tokenizer=Qwen/Qwen3-4B",
        "request",
        [all503_capped],
    )

    random.shuffle(eligible_24k)
    prompts_toks = [x[1] for x in eligible_24k]
    req_lens = [len(t) for t in prompts_toks]
    summarize(f"LongBenchV2_{len(prompts_toks)} (untrunc <=24K)", req_lens)
    write_trace(
        trace_dir / "longbench_v2_req_qwen3.trace",
        f"source=THUDM/LongBench-v2 all_{len(prompts_toks)}_untruncated <=24576 chat_template tokenizer=Qwen/Qwen3-4B",
        "request",
        [req_lens],
    )

    ALL_ATTENTION_FUNCTIONS["sdpa"] = longbench_capture_attention

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()
    gc.collect()
    num_layers = model.config.num_hidden_layers

    adakv_layers = [[] for _ in range(num_layers)]
    tw1_layers = [[] for _ in range(num_layers)]
    tw4_layers = [[] for _ in range(num_layers)]

    chunk_size = 1024
    with torch.no_grad():
        for p_idx, toks in enumerate(prompts_toks):
            CAPTURE["adakv_budgets"].clear()
            CAPTURE["twilight_g1"].clear()
            CAPTURE["twilight_g4"].clear()

            n = len(toks)
            cuts = list(range(0, n, chunk_size))
            if len(cuts) >= 2 and (n - cuts[-1]) < 512:
                cuts.pop()
            cuts.append(n)

            past_kv = DynamicCache(config=model.config, offloading=False)
            last_hidden = None
            for ci in range(len(cuts) - 1):
                c0, c1 = cuts[ci], cuts[ci + 1]
                is_last = (ci == len(cuts) - 2)
                CAPTURE["enabled"] = is_last
                CAPTURE["mode"] = "prefill"
                chunk_ids = torch.tensor([toks[c0:c1]], dtype=torch.long, device="cuda")
                out = model.model(
                    input_ids=chunk_ids,
                    cache=past_kv,
                    use_cache=True,
                )
                past_kv = out.cache
                if is_last:
                    last_hidden = out.last_hidden_state[:, -1:, :]
                del chunk_ids, out

            last_logits = model.lm_head(last_hidden)
            next_tok = torch.argmax(last_logits, dim=-1)
            CAPTURE["enabled"] = True
            CAPTURE["mode"] = "decode"
            dec_out = model.model(input_ids=next_tok, cache=past_kv, use_cache=True)
            del dec_out

            for l in range(num_layers):
                adakv_layers[l].extend(CAPTURE["adakv_budgets"][l])
                tw1_layers[l].extend(CAPTURE["twilight_g1"][l])
                tw4_layers[l].extend(CAPTURE["twilight_g4"][l])

            del past_kv, last_hidden, last_logits, next_tok
            gc.collect()
            torch.cuda.empty_cache()
            if p_idx == 0 or (p_idx + 1) % 10 == 0 or (p_idx + 1) == len(prompts_toks):
                print(
                    f"  Processed {p_idx + 1}/{len(prompts_toks)} prompts "
                    f"(len={n}, max_vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GiB)..."
                )

    write_trace(
        trace_dir / "longbench_v2_adakv_qwen3_4b.trace",
        f"source=LongBench-v2({len(prompts_toks)}_untruncated<=24K) model={model_id} keep={ADAKV_KEEP_RATIO}",
        "group_varlen",
        adakv_layers,
    )
    write_trace(
        trace_dir / "longbench_v2_twilight_g1_qwen3_4b.trace",
        f"source=LongBench-v2({len(prompts_toks)}_untruncated<=24K) model={model_id} top_p={TWILIGHT_TOP_P} g=1",
        "group_varlen",
        tw1_layers,
    )
    write_trace(
        trace_dir / "longbench_v2_twilight_g4_qwen3_4b.trace",
        f"source=LongBench-v2({len(prompts_toks)}_untruncated<=24K) model={model_id} top_p={TWILIGHT_TOP_P} g=4_union",
        "group_varlen",
        tw4_layers,
    )

    print(f"\nLayer 06 & Layer 18 summary ({len(prompts_toks)} untruncated LongBench-v2 prompts):")
    summarize("LBv2_AdaKV L12", adakv_layers[12])
    summarize("LBv2_Twilight_g1 L06", tw1_layers[6])
    summarize("LBv2_Twilight_g1 L18", tw1_layers[18])
    summarize("LBv2_Twilight_g4 L06", tw4_layers[6])
    summarize("LBv2_Twilight_g4 L18", tw4_layers[18])


if __name__ == "__main__":
    main()
