import json
import math
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


def summarize(label: str, vals: list[int]):
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    cv = math.sqrt(sum((x - mean) ** 2 for x in s) / n) / mean
    q = lambda p: s[min(n - 1, int(p * (n - 1)))]
    print(
        f"{label:32s} | n={n:3d} | min={s[0]:6d} p50={q(0.50):7d} "
        f"p90={q(0.90):7d} max={s[-1]:7d} | mean={mean:8.1f} CV={cv:.2f}"
    )


def main():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    lb_path = hf_hub_download(
        repo_id="THUDM/LongBench-v2",
        filename="data.json",
        repo_type="dataset",
    )
    with open(lb_path, "r") as f:
        lb_data = json.load(f)

    texts = [
        f"Context:\n{row.get('context', '')}\n\nQuestion: {row.get('question', '')}\nAnswer:"
        for row in lb_data
    ]

    all_lens = []
    for i in range(0, len(texts), 32):
        enc = tokenizer(texts[i : i + 32], truncation=False, add_special_tokens=False)
        all_lens.extend(len(ids) for ids in enc["input_ids"])

    print(f"=== ALL {len(lb_data)} LONGBENCH-V2 PROMPTS ===")
    summarize("All LongBench-v2", all_lens)

    print("\n-- By Domain --")
    by_dom = {}
    for row, n_tok in zip(lb_data, all_lens):
        by_dom.setdefault(row.get("domain", "unknown"), []).append(n_tok)
    for dom in sorted(by_dom):
        summarize(f"  {dom}", by_dom[dom])

    print("\n-- By Length Tag --")
    by_len = {}
    for row, n_tok in zip(lb_data, all_lens):
        by_len.setdefault(row.get("length", "unknown"), []).append(n_tok)
    for tag in sorted(by_len):
        summarize(f"  {tag}", by_len[tag])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: sorted token lengths across all 503 prompts (log scale)
    ax = axes[0]
    s_desc = sorted(all_lens, reverse=True)
    ax.plot(range(len(s_desc)), s_desc, color="#2b6cb0", lw=2)
    ax.axhline(32768, color="#c53030", ls="--", lw=1.5, label="32K tokens (116 prompts fit untruncated on 16GB GPU)")
    ax.axhline(16384, color="#d69e2e", ls=":", lw=1.5, label="16K tokens (28 prompts)")
    ax.set_yscale("log")
    ax.set_title("All 503 LongBench-v2 Prompts (Sorted, Log Scale)")
    ax.set_xlabel("Prompt Rank")
    ax.set_ylabel("Tokens (log scale)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, which="both")

    # Right: per-domain boxplots (log scale)
    ax = axes[1]
    doms = sorted(by_dom.keys())
    ax.boxplot([by_dom[d] for d in doms], tick_labels=doms, showfliers=True)
    ax.axhline(32768, color="#c53030", ls="--", lw=1.2)
    ax.set_yscale("log")
    ax.set_title("Token Length by Domain (All 503 Prompts)")
    ax.set_ylabel("Tokens (log scale)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25, which="both")

    plt.tight_layout()
    out_png = Path("traces/longbench_v2_all503.png")
    out_png.parent.mkdir(exist_ok=True)
    plt.savefig(out_png, dpi=160)
    print(f"\nSaved plot to {out_png}")


if __name__ == "__main__":
    main()