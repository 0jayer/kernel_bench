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
    csv_path = Path("results/kv_decode_longbench_g1.csv")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows | MaxErr max: {df['MaxErr'].max():.2e}")

    df["GPU_us"] = df["GPU Time (sec)"] * 1e6
    df["BW_Pct"] = df["BWUtil"].apply(parse_pct)

    dyn = df[df["Mode"] == "Dynamic"].copy()
    order = [
        "FlashInfer_Cxx",
        "Tangram_AOT",
        "Sort_LPT",
        "Host_MergePath",
        "Host_MergePath_Snap",
        "Dev_MergePath",
        "InKern_MergePath",
    ]

    print("\n=== LONGBENCH-V2 DYNAMIC LATENCY (us) ===")
    piv_us = dyn.pivot_table(index=["Workload", "B"], columns="Alg", values="GPU_us")
    piv_us = piv_us[[c for c in order if c in piv_us.columns]]
    print(piv_us.round(1).to_string())

    print("\n=== DYNAMIC SPEEDUP vs FlashInfer_Cxx (Dynamic) ===")
    sp_fi = piv_us.rdiv(piv_us["FlashInfer_Cxx"], axis=0)
    print(sp_fi.round(3).to_string())

    print("\n=== DYNAMIC SPEEDUP vs Tangram_AOT (Dynamic) ===")
    sp_tg = piv_us.rdiv(piv_us["Tangram_AOT"], axis=0)
    print(sp_tg.round(3).to_string())

    print("\n=== DYNAMIC BANDWIDTH UTILIZATION (% of 448 GB/s) ===")
    piv_bw = dyn.pivot_table(index=["Workload", "B"], columns="Alg", values="BW_Pct")
    piv_bw = piv_bw[[c for c in order if c in piv_bw.columns]]
    print(piv_bw.round(1).to_string())

    # 2x3 figure focusing on the real LongBench-v2 story
    workloads = ["LBv2_Full", "LBv2_ShareGPT_Mix", "LBv2_AdaKV", "LBv2_Twilight", "LBv2_All503_131K"]
    algs_plot = [
        ("FlashInfer_Cxx", "FlashInfer (C++ Plan)", "#718096"),
        ("Tangram_AOT", "Tangram (Offline L0)", "#d69e2e"),
        ("Host_MergePath", "Host Merge-Path", "#3182ce"),
        ("Dev_MergePath", "Dev Merge-Path (GPU)", "#805ad5"),
        ("InKern_MergePath", "InKern Merge-Path (GPU)", "#c53030"),
        ("Sort_LPT", "Sort+LPT", "#2f855a"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))
    for idx, wl in enumerate(workloads):
        ax = axes[idx // 3, idx % 3]
        sub = dyn[dyn["Workload"] == wl]
        batches = sorted(sub["B"].unique())
        x = np.arange(len(batches))
        width = 0.13
        tg_map = {
            b: float(sub[(sub["B"] == b) & (sub["Alg"] == "Tangram_AOT")]["GPU_us"].iloc[0])
            for b in batches
        }
        for i, (alg, label, color) in enumerate(algs_plot):
            vals = [
                tg_map[b] / float(sub[(sub["B"] == b) & (sub["Alg"] == alg)]["GPU_us"].iloc[0])
                for b in batches
            ]
            offset = (i - (len(algs_plot) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=label, color=color)

        ax.axhline(1.0, color="black", lw=1.0, ls="--", alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"B={b}" for b in batches])
        ax.set_ylabel("Speedup vs. Tangram (AOT)")
        ax.set_title(f"{wl} (Dynamic vs. Tangram)")
        ax.set_ylim(0.0, 1.32)
        ax.grid(axis="y", alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7.2, loc="lower right")

    # Panel 6: Python FlashInfer .plan() vs C++ DecodePlan vs GPU Dev_MergePath
    ax = axes[1, 2]
    cats = ["Python FI\n(D2H+plan)", "C++ Host MP\n(B=256 D2H+plan)", "C++ FI\n(D2H+plan)", "GPU Dev MP\n(on-device)", "GPU InKern MP\n(fused)"]
    vals_us = [53.4, 103.9, 8.2, 6.2, 0.0]
    colors_p = ["#718096", "#3182ce", "#a0aec0", "#805ad5", "#c53030"]
    bars = ax.bar(np.arange(len(cats)), vals_us, width=0.58, color=colors_p)
    for bar, v in zip(bars, vals_us):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f} us", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Per-Layer Planning + Sync Overhead (us)")
    ax.set_title("Dynamic Planning Cost per Layer (g=1)")
    ax.set_ylim(0, 122)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_png = Path("results/longbench_v2_g1_summary.png")
    plt.savefig(out_png, dpi=160)
    print(f"\nSaved plot to {out_png}")


if __name__ == "__main__":
    main()