import gc, json
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import scripts.extract_longbench_traces as ext  # noqa

def mb(x): return x / (1024 ** 2)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
lb_path = hf_hub_download("THUDM/LongBench-v2", "data.json", repo_type="dataset")
rows = [r for r in json.load(open(lb_path)) if 18000 <= len(tok(r["context"])["input_ids"]) <= 24000][:3]

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
ALL_ATTENTION_FUNCTIONS["sdpa"] = ext.longbench_capture_attention

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
model.eval()
gc.collect()
torch.cuda.empty_cache()
print(f"Baseline: alloc={mb(torch.cuda.memory_allocated()):.1f} MiB")

for idx, row in enumerate(rows):
    ids = tok(row["context"], truncation=True, max_length=24576, add_special_tokens=False)["input_ids"]
    torch.cuda.reset_peak_memory_stats()
    past_kv = DynamicCache(config=model.config)
    with torch.no_grad():
        cuts = list(range(0, len(ids), 1024))
        if len(cuts) >= 2 and (len(ids) - cuts[-1]) < 512: cuts.pop()
        cuts.append(len(ids))
        last_hidden = None
        for ci in range(len(cuts) - 1):
            is_last = (ci == len(cuts) - 2)
            ext.CAPTURE["enabled"] = is_last
            ext.CAPTURE["mode"] = "prefill"
            inp = torch.tensor([ids[cuts[ci]:cuts[ci+1]]], dtype=torch.long, device="cuda")
            out = model.model(input_ids=inp, cache=past_kv, use_cache=True)
            past_kv = out.cache
            if is_last: last_hidden = out.last_hidden_state[:, -1:, :]
            del inp, out
        print(f"P{idx} after prefill (len={len(ids)}): alloc={mb(torch.cuda.memory_allocated()):.1f}, peak={mb(torch.cuda.max_memory_allocated()):.1f}")
        last_logits = model.lm_head(last_hidden)
        next_tok = torch.argmax(last_logits, dim=-1)
        ext.CAPTURE["enabled"] = True
        ext.CAPTURE["mode"] = "decode"
        _ = model.model(input_ids=next_tok, cache=past_kv, use_cache=True)
        print(f"P{idx} after decode : alloc={mb(torch.cuda.memory_allocated()):.1f}, peak={mb(torch.cuda.max_memory_allocated()):.1f}")
        del past_kv, last_hidden, last_logits, next_tok, _
    gc.collect()
    torch.cuda.empty_cache()
    print(f"P{idx} after cleanup: alloc={mb(torch.cuda.memory_allocated()):.1f} MiB")
