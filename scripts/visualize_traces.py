import math
from pathlib import Path


def load_trace(path: Path) -> list[list[int]]:
    lines = []
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("#", "mode=", "layers=")):
                continue
            lines.append([int(x) for x in s.split()])
    return lines


def stats(vals: list[int]) -> dict:
    n = len(vals)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n
    std = math.sqrt(var)
    cv = std / mean if mean > 0 else 0.0
    s = sorted(vals)
    return {
        "n": n,
        "min": s[0],
        "p25": s[n // 4],
        "p50": s[n // 2],
        "p95": s[int(0.95 * (n - 1))],
        "max": s[-1],
        "mean": mean,
        "cv": cv,
        "max_over_mean": s[-1] / mean if mean > 0 else 0.0,
    }


def main():
    trace_dir = Path("traces")
    sg = load_trace(trace_dir / "sharegpt_qwen3.trace")[0]
    ada = load_trace(trace_dir / "adakv_qwen3_4b.trace")
    tw1 = load_trace(trace_dir / "twilight_g1_qwen3_4b.trace")
    tw4 = load_trace(trace_dir / "twilight_g4_qwen3_4b.trace")

    print("=== SUMMARY STATISTICS ===")
    for name, vals in [
        ("ShareGPT_Real (256 reqs)", sg),
        ("AdaKV_Real L12 (64x8=512)", ada[12]),
        ("AdaKV_Real L18 (64x8=512)", ada[18]),
        ("Twilight_g1_Real L06 (64x8=512)", tw1[6]),
        ("Twilight_g1_Real L18 (64x8=512)", tw1[18]),
        ("Twilight_g4_Real L06 (64x8=512)", tw4[6]),
        ("Twilight_g4_Real L18 (64x8=512)", tw4[18]),
    ]:
        st = stats(vals)
        print(
            f"{name:34s} | min={st['min']:4d} p50={st['p50']:4d} "
            f"p95={st['p95']:4d} max={st['max']:4d} | mean={st['mean']:6.1f} "
            f"CV={st['cv']:.2f} max/mean={st['max_over_mean']:.2f}x"
        )

    print("\n=== ACTUAL B=16 x 8-HEAD GRID (First 16 prompts, Layer 18) ===")
    for title, layer_vals in [
        ("AdaKV_Real (L18)", ada[18]),
        ("Twilight_g1_Real (L18)", tw1[18]),
        ("Twilight_g4_Real (L18)", tw4[18]),
    ]:
        print(f"\n-- {title} [rows=prompt 0..15, cols=kv_head 0..7] --")
        print("prompt | " + " ".join(f"   H{h}" for h in range(8)) + " | row_min..row_max")
        for b in range(16):
            row = layer_vals[b * 8 : (b + 1) * 8]
            print(
                f"  P{b:02d}  | "
                + " ".join(f"{v:5d}" for v in row)
                + f" | {min(row):4d}..{max(row):4d}"
            )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))

        # Panel 1: ShareGPT sorted request lengths
        ax = axes[0, 0]
        sg_sorted = sorted(sg, reverse=True)
        ax.bar(range(len(sg_sorted)), sg_sorted, width=1.0, color="#2b6cb0")
        ax.set_title("ShareGPT_Real: 256 Request Lengths (Sorted)")
        ax.set_xlabel("Request rank")
        ax.set_ylabel("Tokens")
        ax.grid(alpha=0.25)

        # Panel 2: AdaKV B=16 x 8 heads heatmap (L18)
        ax = axes[0, 1]
        mat_ada = np.array(ada[18][:128]).reshape(16, 8)
        im1 = ax.imshow(mat_ada, aspect="auto", cmap="viridis")
        ax.set_title("AdaKV_Real (L18, B=16 x 8 KV Heads)")
        ax.set_xlabel("KV Head")
        ax.set_ylabel("Prompt Index")
        fig.colorbar(im1, ax=ax, label="Retained Tokens")

        # Panel 3: Twilight g=1 B=16 x 8 heads heatmap (L18)
        ax = axes[1, 0]
        mat_tw1 = np.array(tw1[18][:128]).reshape(16, 8)
        im2 = ax.imshow(mat_tw1, aspect="auto", cmap="magma")
        ax.set_title("Twilight_g1_Real (L18, B=16 x 8 KV Heads)")
        ax.set_xlabel("KV Head")
        ax.set_ylabel("Prompt Index")
        fig.colorbar(im2, ax=ax, label="Active Tokens (top-p=0.90)")

        # Panel 4: Cross-layer means & max (L0..L35)
        ax = axes[1, 1]
        layers = list(range(len(tw1)))
        tw1_mean = [sum(l) / len(l) for l in tw1]
        tw4_mean = [sum(l) / len(l) for l in tw4]
        ada_mean = [sum(l) / len(l) for l in ada]
        tw1_max = [max(l) for l in tw1]
        tw4_max = [max(l) for l in tw4]
        ax.plot(layers, ada_mean, label="AdaKV (mean)", color="#2f855a", lw=2)
        ax.plot(layers, tw4_mean, label="Twilight g=4 union (mean)", color="#c53030", lw=2)
        ax.plot(layers, tw1_mean, label="Twilight g=1 (mean)", color="#2b6cb0", lw=2)
        ax.plot(layers, tw4_max, "--", label="Twilight g=4 (max)", color="#c53030", alpha=0.5)
        ax.plot(layers, tw1_max, "--", label="Twilight g=1 (max)", color="#2b6cb0", alpha=0.5)
        ax.set_title("Qwen3-4B Real Traces Across All 36 Layers")
        ax.set_xlabel("Transformer Layer")
        ax.set_ylabel("Tokens")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        plt.tight_layout()
        out_png = trace_dir / "real_trace_overview.png"
        plt.savefig(out_png, dpi=160)
        print(f"\nSaved visual overview to {out_png}")
    except ImportError:
        print(
            "\n(matplotlib not installed in .venv — run "
            "'uv pip install --python .venv/bin/python matplotlib' if you want PNG plots)"
        )


if __name__ == "__main__":
    main()