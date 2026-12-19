from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_bw_gbps(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s.endswith("GB/s"):
        return float(s[:-4].strip())
    v = float(s)
    return v * 100.0 if v <= 1.5 else v


def parse_pct(val) -> float:
    s = str(val).strip()
    if s.endswith("%"):
        return float(s[:-1].strip())
    v = float(s)
    return v * 100.0 if v <= 1.5 else v


def main():
    csv_path = Path("results/kv_decode_real_traces_g1.csv")
    df = pd.read_csv(csv_path)
    df["GPU_us"] = df["GPU Time (sec)"] * 1e6
    df["BW_Pct"] = df["BWUtil"].apply(parse_pct)
    df["Plan_us"] = pd.to_numeric(df["Plan (us)"], errors="coerce").fillna(0.0)
    df["Copy_us"] = pd.to_numeric(df["D2H+H2D (us)"], errors="coerce").fillna(0.0)
    df["Kern_us"] = pd.to_numeric(df["Kernel (us)"], errors="coerce").fillna(0.0)

    print("=== DYNAMIC MODE LATENCY (us) ON REAL TRACES ===")
    dyn = df[df["Mode"] == "Dynamic"].copy()
    piv_us = dyn.pivot_table(index=["Workload", "B"], columns="Alg", values="GPU_us")
    order = [
        "FlashInfer_Cxx",
        "Tangram_AOT",
        "Sort_LPT",
        "Host_MergePath",
        "Host_MergePath_Snap",
        "Dev_MergePath",
        "InKern_MergePath",
    ]
    piv_us = piv_us[[c for c in order if c in piv_us.columns]]
    print(piv_us.round(1).to_string())

    print("\n=== DYNAMIC MODE SPEEDUP vs FlashInfer_Cxx (Dynamic) ===")
    sp = piv_us.rdiv(piv_us["FlashInfer_Cxx"], axis=0)
    print(sp.round(3).to_string())

    print("\n=== DYNAMIC MODE BANDWIDTH UTILIZATION (% of 448 GB/s) ===")
    piv_bw = dyn.pivot_table(index=["Workload", "B"], columns="Alg", values="BW_Pct")
    piv_bw = piv_bw[[c for c in order if c in piv_bw.columns]]
    print(piv_bw.round(1).to_string())

    # Plot 2x3 overview figure
    workloads = ["ShareGPT_Real", "AdaKV_Real", "Twilight_Real"]
    algs_plot = [
        ("FlashInfer_Cxx", "FlashInfer (CPU Plan)", "#718096"),
        ("Tangram_AOT", "Tangram (Static AOT)", "#d69e2e"),
        ("Host_MergePath", "Host Merge-Path", "#3182ce"),
        ("Dev_MergePath", "Dev Merge-Path (2-kern GPU)", "#805ad5"),
        ("InKern_MergePath", "InKern Merge-Path (GPU)", "#c53030"),
        ("Sort_LPT", "Sort+LPT", "#2f855a"),
    ]
    batches = [4, 16, 64, 256]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))

    # Row 0: Speedup vs FlashInfer_Cxx (Dynamic) across B
    for col, wl in enumerate(workloads):
        ax = axes[0, col]
        x = np.arange(len(batches))
        width = 0.13
        sub = dyn[dyn["Workload"] == wl]
        fi_map = {
            b: float(sub[(sub["B"] == b) & (sub["Alg"] == "FlashInfer_Cxx")]["GPU_us"].iloc[0])
            for b in batches
        }
        for i, (alg, label, color) in enumerate(algs_plot):
            vals = []
            for b in batches:
                t = float(sub[(sub["B"] == b) & (sub["Alg"] == alg)]["GPU_us"].iloc[0])
                vals.append(fi_map[b] / t)
            offset = (i - (len(algs_plot) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=label, color=color)

        ax.axhline(1.0, color="black", lw=1.0, ls="--", alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"B={b}" for b in batches])
        ax.set_ylabel("Speedup vs. FlashInfer (Dynamic)")
        ax.set_title(f"{wl} — Dynamic Speedup")
        ax.set_ylim(0.0, 1.68)
        ax.grid(axis="y", alpha=0.25)
        if col == 0:
            ax.legend(fontsize=7.5, loc="lower right")

    # Row 1, Col 0..1: Bandwidth Utilization (%) at B=16 and B=256
    for col, target_b in enumerate([16, 256]):
        ax = axes[1, col]
        x = np.arange(len(workloads))
        width = 0.13
        sub = dyn[dyn["B"] == target_b]
        for i, (alg, label, color) in enumerate(algs_plot):
            vals = [
                float(sub[(sub["Workload"] == wl) & (sub["Alg"] == alg)]["BW_Pct"].iloc[0])
                for wl in workloads
            ]
            offset = (i - (len(algs_plot) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=label, color=color)

        ax.set_xticks(x)
        ax.set_xticklabels(workloads)
        ax.set_ylabel("DRAM Bandwidth Utilization (% of 448 GB/s)")
        ax.set_title(f"Dynamic Bandwidth Utilization (B={target_b})")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)

    # Row 1, Col 2: Planning + D2H/H2D Overhead Breakdown at B=256 (Twilight_Real)
    ax = axes[1, 2]
    sub_br = dyn[(dyn["Workload"] == "Twilight_Real") & (dyn["B"] == 256)]
    br_algs = [
        ("FlashInfer_Cxx", "FlashInfer"),
        ("Tangram_AOT", "Tangram"),
        ("Host_MergePath", "Host MP"),
        ("Dev_MergePath", "Dev MP"),
        ("InKern_MergePath", "InKern MP"),
    ]
    x = np.arange(len(br_algs))
    kern_vals, plan_vals, copy_vals = [], [], []
    for alg, _ in br_algs:
        row = sub_br[sub_br["Alg"] == alg].iloc[0]
        p = float(row["Plan_us"])
        c = float(row["Copy_us"])
        tot = float(row["GPU_us"])
        # Use measured GPU_us minus host overhead as effective GPU portion
        gpu_part = max(0.0, tot - p - c)
        kern_vals.append(gpu_part)
        plan_vals.append(p)
        copy_vals.append(c)

    ax.bar(x, kern_vals, width=0.55, label="GPU Kernel(s)", color="#2b6cb0")
    ax.bar(x, plan_vals, width=0.55, bottom=kern_vals, label="CPU Plan()", color="#ed8936")
    bot2 = [k + p for k, p in zip(kern_vals, plan_vals)]
    ax.bar(x, copy_vals, width=0.55, bottom=bot2, label="D2H+H2D Sync/Copy", color="#c53030")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in br_algs], rotation=15)
    ax.set_ylabel("Latency (us)")
    ax.set_title("Twilight_Real (B=256, Dynamic) Breakdown")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_png = Path("results/real_traces_g1_summary.png")
    plt.savefig(out_png, dpi=160)
    print(f"\nSaved plot to {out_png}")


if __name__ == "__main__":
    main()