from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_pct(val) -> float:
    s = str(val).strip()
    if s.endswith("%"):
        return float(s[:-1].strip())
    v = float(s)
    return v * 100.0 if v <= 1.5 else v


def main():
    df = pd.read_csv("results/kv_decode_m3a_simt_gqa.csv")
    df["GPU_us"] = df["GPU Time (sec)"] * 1e6
    df["BW_Pct"] = df["BWUtil"].apply(parse_pct)
    print(f"Loaded {len(df)} M3A rows | MaxErr max: {df['MaxErr'].max():.2e}")

    for b in [16, 64]:
        print(f"\n=== M3A LATENCY (us) at B={b} across g=1,4,8 ===")
        piv = df[df["B"] == b].pivot_table(index=["Workload", "g"], columns="Alg", values="GPU_us")
        order = ["FlashInfer_Cxx", "Tangram_AOT", "Sort_LPT", "Host_MergePath", "Dev_MergePath", "InKern_MergePath"]
        piv = piv[[c for c in order if c in piv.columns]]
        print(piv.round(1).to_string())

    workloads = ["Uniform_2048", "Extreme_Outlier", "AdaKV_Real", "Twilight_Real", "LBv2_Twilight"]
    algs = [
        ("FlashInfer_Cxx", "FlashInfer", "#718096"),
        ("Tangram_AOT", "Tangram", "#d69e2e"),
        ("Host_MergePath", "Host MP", "#3182ce"),
        ("Dev_MergePath", "Dev MP", "#805ad5"),
        ("InKern_MergePath", "InKern MP", "#c53030"),
    ]
    gs = [1, 4, 8]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))
    # Panels 0..4: Bandwidth Utilization (%) at B=64 across g=1,4,8
    sub64 = df[df["B"] == 64]
    for idx, wl in enumerate(workloads):
        ax = axes[idx // 3, idx % 3]
        x = np.arange(len(gs))
        width = 0.15
        for i, (alg, lbl, col) in enumerate(algs):
            vals = [
                float(sub64[(sub64["Workload"] == wl) & (sub64["g"] == g) & (sub64["Alg"] == alg)]["BW_Pct"].iloc[0])
                for g in gs
            ]
            off = (i - (len(algs) - 1) / 2.0) * width
            ax.bar(x + off, vals, width=width, label=lbl, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels([f"g={g}" for g in gs])
        ax.set_ylabel("DRAM BW Util (% of 448 GB/s)")
        ax.set_title(f"{wl} (B=64, SIMT decode.cuh)")
        ax.set_ylim(0, 102)
        ax.grid(axis="y", alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8)

    # Panel 5: Speedup of InKern_MergePath vs FlashInfer & Tangram at B=64, g=1,4,8
    ax = axes[1, 2]
    x = np.arange(len(workloads))
    width = 0.25
    for i, (g, col) in enumerate([(1, "#63b3ed"), (4, "#ed8936"), (8, "#c53030")]):
        sp = []
        for wl in workloads:
            fi = float(sub64[(sub64["Workload"] == wl) & (sub64["g"] == g) & (sub64["Alg"] == "FlashInfer_Cxx")]["GPU_us"].iloc[0])
            ik = float(sub64[(sub64["Workload"] == wl) & (sub64["g"] == g) & (sub64["Alg"] == "InKern_MergePath")]["GPU_us"].iloc[0])
            sp.append(fi / ik)
        off = (i - 1) * width
        bars = ax.bar(x + off, sp, width=width, label=f"g={g}", color=col)
        for bar, v in zip(bars, sp):
            if v >= 1.5:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.1f}x", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["Unif", "Outlier", "AdaKV", "Twil", "LBv2Twil"], fontsize=8.5)
    ax.set_ylabel("Speedup (InKern vs. FlashInfer)")
    ax.set_title("InKern Speedup Explodes w/ GQA (B=64, SIMT)")
    ax.set_ylim(0, 5.7)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_png = Path("results/m3a_simt_gqa_summary.png")
    plt.savefig(out_png, dpi=160)
    print(f"\nSaved plot to {out_png}")


if __name__ == "__main__":
    main()
