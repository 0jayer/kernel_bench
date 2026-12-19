import json
import math
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


def summarize(name: str, vals: list[int]):
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    cv = math.sqrt(var) / mean if mean > 0 else 0.0
    q = lambda p: s[min(n - 1, int(p * (n - 1)))]
    print(
        f"{name:30s} | n={n:4d} | min={s[0]:5d} p25={q(0.25):5d} p50={q(0.50):5d} "
        f"p75={q(0.75):5d} p90={q(0.90):6d} max={s[-1]:6d} | mean={mean:8.1f} CV={cv:.2f}"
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

    print("\n=== FULL LONGBENCH-V2 TOKEN LENGTHS (Qwen3-4B Tokenizer) ===")
    summarize("LongBench-v2 (untruncated)", all_lens)
    le16k = sum(1 for x in all_lens if x <= 16384)
    le24k = sum(1 for x in all_lens if x <= 24576)
    le32k = sum(1 for x in all_lens if x <= 32768)
    print(f"  <= 16,384 tokens: {le16k}/{len(all_lens)} ({100.0*le16k/len(all_lens):.1f}%)")
    print(f"  <= 24,576 tokens: {le24k}/{len(all_lens)} ({100.0*le24k/len(all_lens):.1f}%)")
    print(f"  <= 32,768 tokens: {le32k}/{len(all_lens)} ({100.0*le32k/len(all_lens):.1f}%)")

    # Also show breakdown by LongBench-v2 'length' tag ('short', 'medium', 'long')
    by_tag = {}
    for row, n_tok in zip(lb_data, all_lens):
        tag = row.get("length", "unknown")
        by_tag.setdefault(tag, []).append(n_tok)
    for tag in sorted(by_tag):
        summarize(f"  tag={tag}", by_tag[tag])


if __name__ == "__main__":
    main()