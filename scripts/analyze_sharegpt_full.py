import json
import math
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


def format_sharegpt_text(conv_list) -> str:
    parts = []
    for turn in conv_list:
        role = turn.get("from", "user")
        val = turn.get("value", "")
        if val:
            parts.append(f"{role}: {val}")
    return "\n".join(parts)


def summarize(name: str, vals: list[int]) -> dict:
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    cv = math.sqrt(var) / mean if mean > 0 else 0.0
    q = lambda p: s[min(n - 1, int(p * (n - 1)))]
    print(
        f"{name:28s} | n={n:6d} | min={s[0]:4d} p50={q(0.50):4d} "
        f"p90={q(0.90):4d} p95={q(0.95):4d} p99={q(0.99):5d} max={s[-1]:5d} "
        f"| mean={mean:6.1f} CV={cv:.2f}"
    )
    return {"sorted": s, "mean": mean, "cv": cv}


def main():
    model_id = "Qwen/Qwen3-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    sg_path = hf_hub_download(
        repo_id="anon8231489123/ShareGPT_Vicuna_unfiltered",
        filename="ShareGPT_V3_unfiltered_cleaned_split.json",
        repo_type="dataset",
    )
    with open(sg_path, "r") as f:
        sg_data = json.load(f)

    print(f"Loaded {len(sg_data)} conversations. Tokenizing all non-empty entries...")
    texts = []
    for entry in sg_data:
        t = format_sharegpt_text(entry.get("conversations", []))
        if len(t) >= 20:
            texts.append(t)

    all_lens = []
    batch_size = 512
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, truncation=True, max_length=32768, add_special_tokens=False)
        for ids in enc["input_ids"]:
            if len(ids) >= 16:
                all_lens.append(len(ids))
        if (i // batch_size + 1) % 40 == 0:
            print(f"  Tokenized {min(i + batch_size, len(texts))}/{len(texts)}...")

    print("\n=== FULL SHAREGPT DATASET STATS (tokens, max_length=32768) ===")
    summarize("ShareGPT_Full (all >=16)", all_lens)
    ge64 = [x for x in all_lens if x >= 64]
    summarize("ShareGPT_Full (>=64)", ge64)

    ge4k = sum(1 for x in all_lens if x >= 4096)
    ge8k = sum(1 for x in all_lens if x >= 8192)
    ge16k = sum(1 for x in all_lens if x >= 16384)
    print(f"  >= 4096 tokens: {ge4k} ({100.0 * ge4k / len(all_lens):.2f}%)")
    print(f"  >= 8192 tokens: {ge8k} ({100.0 * ge8k / len(all_lens):.2f}%)")
    print(f"  >=16384 tokens: {ge16k} ({100.0 * ge16k / len(all_lens):.2f}%)")

    # Compare against our existing 256-sample trace
    sample_256 = []
    with open("traces/sharegpt_qwen3.trace") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith(("#", "mode=", "layers=")):
                sample_256 = [int(x) for x in s.split()]
    if sample_256:
        summarize("ShareGPT_Sample256", sample_256)

    # Save full stats + quantile-stratified 256 trace (preserves exact tail & median!)
    s_sorted = sorted(ge64)
    strat_256 = [
        min(16384, s_sorted[int((i + 0.5) * len(s_sorted) / 256)])
        for i in range(256)
    ]
    # Deterministic shuffle so B=16 and B=64 slices match full distribution too
    import random
    rng = random.Random(42)
    rng.shuffle(strat_256)

    out_trace = Path("traces/sharegpt_full_stratified256.trace")
    with open(out_trace, "w") as f:
        f.write(f"# source=ShareGPT_V3_full_stratified(n={len(ge64)}) tokenizer={model_id}\n")
        f.write("mode=request\n")
        f.write("layers=1 rows=256\n")
        f.write(" ".join(str(x) for x in strat_256) + "\n")
    summarize("ShareGPT_Stratified256", strat_256)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        ax = axes[0]
        ax.hist(all_lens, bins=80, range=(0, 8192), density=True, alpha=0.65,
                color="#2b6cb0", label=f"Full ShareGPT (n={len(all_lens):,})")
        if sample_256:
            ax.hist(sample_256, bins=40, range=(0, 8192), density=True,
                    histtype="step", lw=2, color="#c53030", label="Sample 256")
        ax.set_title("ShareGPT Length Distribution (0–8K tokens)")
        ax.set_xlabel("Conversation Length (Tokens)")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.25)

        ax = axes[1]
        # Log-scale rank plot to highlight the heavy tail
        n_full = len(all_lens)
        ranks_pct = [100.0 * i / n_full for i in range(0, n_full, max(1, n_full // 1000))]
        vals_sub = sorted(all_lens, reverse=True)[:: max(1, n_full // 1000)]
        ax.plot(ranks_pct, vals_sub, color="#2b6cb0", lw=2, label="Full ShareGPT")
        ax.set_yscale("log")
        ax.set_title("Full ShareGPT Tail (Log Scale)")
        ax.set_xlabel("Top % Longest Conversations")
        ax.set_ylabel("Tokens (log scale)")
        ax.grid(alpha=0.25, which="both")

        plt.tight_layout()
        out_png = Path("traces/sharegpt_full_dist.png")
        plt.savefig(out_png, dpi=160)
        print(f"\nSaved plot to {out_png}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()