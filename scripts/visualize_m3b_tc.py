#!/usr/bin/env python3
"""Visualize and summarize Milestone 3B Tensor-Core GQA benchmark results."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ALG_ORDER = [
    "FlashInfer_Prefill",
    "Tangram_AOT_TC",
    "Sort_LPT_TC",
    "Host_MP_TC",
    "Host_MP_Snap_TC",
    "Dev_MP_TC",
]

ALG_LABELS = {
    "FlashInfer_Prefill": "FlashInfer TC16",
    "Tangram_AOT_TC": "Tangram AOT",
    "Sort_LPT_TC": "Sort-LPT TC16",
    "Host_MP_TC": "Host MP (Blind)",
    "Host_MP_Snap_TC": "Host MP (Snap)",
    "Dev_MP_TC": "Dev MP (GPU)",
}

ALG_COLORS = {
    "FlashInfer_Prefill": "#4C72B0",
    "Tangram_AOT_TC": "#DD8452",
    "Sort_LPT_TC": "#937860",
    "Host_MP_TC": "#55A868",
    "Host_MP_Snap_TC": "#8172B3",
    "Dev_MP_TC": "#C44E52",
}


def load_nvbench_csv(path: Path):
    """Parse NVBench CSV safely (handles duplicate 'Noise' column names)."""
    rows = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        # Disambiguate duplicate column names (e.g. Noise -> Noise, Noise_2)
        seen = {}
        cols = []
        for col in header:
            if col in seen:
                seen[col] += 1
                cols.append(f"{col}_{seen[col]}")
            else:
                seen[col] = 1
                cols.append(col)

        for raw in reader:
            if not raw:
                continue
            rec = dict(zip(cols, raw))
            if rec.get("Skipped", "No") != "No":
                continue
            bw_raw = float(rec["BWUtil"])
            bw_pct = bw_raw * 100.0 if bw_raw <= 1.5 else bw_raw
            rows.append({
                "Alg": rec["Alg"],
                "Mode": rec.get("Mode", "Steady"),
                "Workload": rec["Workload"],
                "g": int(rec["g"]),
                "B": int(rec["B"]),
                "KV_Tokens": int(rec["KV_Tokens"]),
                "Plan_us": float(rec.get("Plan (us)", 0.0)),
                "D2H_H2D_us": float(rec.get("D2H+H2D (us)", 0.0)),
                "Kernel_us": float(rec.get("Kernel (us)", float(rec["GPU Time (sec)"]) * 1e6)),
                "Split_Slots": int(rec.get("Split Slots", 0)),
                "Merge_Bytes": int(rec.get("Merge Bytes", 0)),
                "CUDAGraph_OK": int(rec.get("CUDAGraph OK", 1)),
                "MaxErr": float(rec.get("MaxErr", 0.0)),
                "GPU_us": float(rec["GPU Time (sec)"]) * 1e6,
                "BWUtil_pct": bw_pct,
            })
    return rows


def index_rows(rows):
    return {(r["Alg"], r["Mode"], r["Workload"], r["g"], r["B"]): r for r in rows}


def print_summary(m3b_idx, m3a_idx):
    print("\n=== M3B Tensor-Core GQA Summary (RTX 5060 Ti, 448 GB/s Peak) ===")
    max_err = max(r["MaxErr"] for r in m3b_idx.values())
    print(f"Total valid rows: {len(m3b_idx)} | Global MaxErr: {max_err:.6f}")

    print("\n[1] Extreme_Outlier Split Cliff (B=16 & B=64, Steady GPU Time us):")
    for B in (4, 16, 64):
        for g in (1, 4, 8):
            fi = m3b_idx[("FlashInfer_Prefill", "Steady", "Extreme_Outlier", g, B)]
            hm = m3b_idx[("Host_MP_TC", "Steady", "Extreme_Outlier", g, B)]
            dm = m3b_idx[("Dev_MP_TC", "Steady", "Extreme_Outlier", g, B)]
            print(
                f"  B={B:2d} g={g}: FI={fi['GPU_us']:6.1f} us ({fi['BWUtil_pct']:4.1f}% BW, slots={fi['Split_Slots']:2d}) | "
                f"Host_MP={hm['GPU_us']:6.1f} us ({hm['BWUtil_pct']:4.1f}%, {fi['GPU_us']/hm['GPU_us']:.2f}x) | "
                f"Dev_MP={dm['GPU_us']:6.1f} us ({dm['BWUtil_pct']:4.1f}%, {fi['GPU_us']/dm['GPU_us']:.2f}x)"
            )

    print("\n[2] Real Qwen3-4B Traces at g=4 (Steady & Dynamic Speedup vs FlashInfer_Prefill):")
    for wl in ("AdaKV_Real", "Twilight_Real", "LBv2_Twilight"):
        for B in (4, 16, 64):
            fi_s = m3b_idx[("FlashInfer_Prefill", "Steady", wl, 4, B)]
            hm_s = m3b_idx[("Host_MP_TC", "Steady", wl, 4, B)]
            sl_s = m3b_idx[("Sort_LPT_TC", "Steady", wl, 4, B)]
            fi_d = m3b_idx[("FlashInfer_Prefill", "Dynamic", wl, 4, B)]
            dm_d = m3b_idx[("Dev_MP_TC", "Dynamic", wl, 4, B)]
            print(
                f"  {wl:14s} B={B:2d}: "
                f"Steady[FI={fi_s['GPU_us']:5.1f} HostMP={hm_s['GPU_us']:5.1f}({fi_s['GPU_us']/hm_s['GPU_us']:.2f}x) "
                f"SortLPT={sl_s['GPU_us']:5.1f}({fi_s['GPU_us']/sl_s['GPU_us']:.2f}x)] | "
                f"Dyn[FI={fi_d['GPU_us']:5.1f} DevMP={dm_d['GPU_us']:5.1f}({fi_d['GPU_us']/dm_d['GPU_us']:.2f}x)]"
            )

    if m3a_idx:
        print("\n[3] M3A (SIMT decode.cuh) vs M3B (TC16 prefill.cuh) on Extreme_Outlier B=64:")
        for g in (1, 4, 8):
            simt_fi = m3a_idx.get(("FlashInfer_Cxx", "Steady", "Extreme_Outlier", g, 64))
            simt_ik = m3a_idx.get(("InKern_MergePath", "Steady", "Extreme_Outlier", g, 64))
            tc_fi = m3b_idx[("FlashInfer_Prefill", "Steady", "Extreme_Outlier", g, 64)]
            tc_hm = m3b_idx[("Host_MP_TC", "Steady", "Extreme_Outlier", g, 64)]
            if simt_fi and simt_ik:
                print(
                    f"  g={g}: SIMT[FI={simt_fi['GPU_us']:6.1f} InKern={simt_ik['GPU_us']:5.1f}] | "
                    f"TC16[FI={tc_fi['GPU_us']:5.1f} HostMP={tc_hm['GPU_us']:5.1f}]"
                )


def make_figure(m3b_idx, m3a_idx, out_path: Path):
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "figure.titlesize": 12.5,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=220)
    fig.suptitle(
        "Milestone 3B: Tensor-Core prefill.cuh (CTA_TILE_Q=16) GQA Scheduling on RTX 5060 Ti (sm_120, 448 GB/s)",
        fontweight="bold",
        y=0.98,
    )

    # ------------------------------------------------------------------
    # Panel 1: Extreme_Outlier B=16 across g in {1, 4, 8} (Steady GPU us)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    gs = [1, 4, 8]
    x = np.arange(len(gs))
    algs_p1 = ["FlashInfer_Prefill", "Tangram_AOT_TC", "Sort_LPT_TC", "Host_MP_TC", "Dev_MP_TC"]
    w = 0.15
    for i, alg in enumerate(algs_p1):
        vals = [m3b_idx[(alg, "Steady", "Extreme_Outlier", g, 16)]["GPU_us"] for g in gs]
        bars = ax.bar(x + (i - 2) * w, vals, w, label=ALG_LABELS[alg], color=ALG_COLORS[alg])
        if alg == "Host_MP_TC":
            for j, b in enumerate(bars):
                fi_v = m3b_idx[("FlashInfer_Prefill", "Steady", "Extreme_Outlier", gs[j], 16)]["GPU_us"]
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 10,
                    f"{fi_v / vals[j]:.2f}x",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#2e6b3e",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([f"g={g}" for g in gs])
    ax.set_ylabel("GPU Time (us)")
    ax.set_title("1. Extreme_Outlier (B=16): Split Cliff Across GQA g")
    ax.set_ylim(0, 650)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(ncol=2, loc="upper right", frameon=True)

    # ------------------------------------------------------------------
    # Panel 2: Extreme_Outlier BWUtil (%) across B in {4, 16, 64} at g=4
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    bs = [4, 16, 64]
    xb = np.arange(len(bs))
    for alg in ["FlashInfer_Prefill", "Tangram_AOT_TC", "Sort_LPT_TC", "Host_MP_TC", "Dev_MP_TC"]:
        vals = [m3b_idx[(alg, "Steady", "Extreme_Outlier", 4, B)]["BWUtil_pct"] for B in bs]
        marker = "o" if "MP" in alg else "s"
        ls = "-" if "MP" in alg else "--"
        ax.plot(xb, vals, marker=marker, linestyle=ls, linewidth=2.0, label=ALG_LABELS[alg], color=ALG_COLORS[alg])
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1.2)
    ax.text(0.54, 64, "PrefillPlan cliff\n(B > 72/8 = 9)", fontsize=7.5, color="#444444")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"B={B}" for B in bs])
    ax.set_ylabel("DRAM BW Utilization (% of 448 GB/s)")
    ax.set_title("2. Extreme_Outlier (g=4): Batch Scaling & Split Cliff")
    ax.set_ylim(50, 96)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", ncol=2, frameon=True)

    # ------------------------------------------------------------------
    # Panel 3: Real Qwen3-4B g=4 Traces (Steady Speedup vs FlashInfer_Prefill)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    cats = [
        ("AdaKV\nB=4", "AdaKV_Real", 4),
        ("Twil\nB=4", "Twilight_Real", 4),
        ("LBv2\nB=4", "LBv2_Twilight", 4),
        ("AdaKV\nB=16", "AdaKV_Real", 16),
        ("Twil\nB=16", "Twilight_Real", 16),
        ("LBv2\nB=16", "LBv2_Twilight", 16),
        ("AdaKV\nB=64", "AdaKV_Real", 64),
        ("Twil\nB=64", "Twilight_Real", 64),
        ("LBv2\nB=64", "LBv2_Twilight", 64),
    ]
    xc = np.arange(len(cats))
    w3 = 0.20
    algs_p3 = ["Tangram_AOT_TC", "Sort_LPT_TC", "Host_MP_TC", "Dev_MP_TC"]
    for i, alg in enumerate(algs_p3):
        spds = [
            m3b_idx[("FlashInfer_Prefill", "Steady", wl, 4, B)]["GPU_us"]
            / m3b_idx[(alg, "Steady", wl, 4, B)]["GPU_us"]
            for (_, wl, B) in cats
        ]
        ax.bar(xc + (i - 1.5) * w3, spds, w3, label=ALG_LABELS[alg], color=ALG_COLORS[alg])
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.1, label="FlashInfer TC16 (1.0x)")
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.5)
    ax.set_ylabel("Speedup vs. FlashInfer_Prefill")
    ax.set_title("3. Real Qwen3-4B (g=4, Steady): Two-Regime Tradeoff")
    ax.set_ylim(0.55, 1.18)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(ncol=2, loc="lower right", frameon=True)

    # ------------------------------------------------------------------
    # Panel 4: Dynamic Mode End-to-End Speedup at g=4 (vs FlashInfer_Prefill)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cats_d = [
        ("Outlier\nB=16", "Extreme_Outlier", 16),
        ("Outlier\nB=64", "Extreme_Outlier", 64),
        ("AdaKV\nB=4", "AdaKV_Real", 4),
        ("Twil\nB=4", "Twilight_Real", 4),
        ("LBv2\nB=4", "LBv2_Twilight", 4),
        ("LBv2\nB=16", "LBv2_Twilight", 16),
        ("AdaKV\nB=64", "AdaKV_Real", 64),
        ("LBv2\nB=64", "LBv2_Twilight", 64),
    ]
    xd = np.arange(len(cats_d))
    w4 = 0.24
    for i, alg in enumerate(["Sort_LPT_TC", "Host_MP_TC", "Dev_MP_TC"]):
        spds = [
            m3b_idx[("FlashInfer_Prefill", "Dynamic", wl, 4, B)]["GPU_us"]
            / m3b_idx[(alg, "Dynamic", wl, 4, B)]["GPU_us"]
            for (_, wl, B) in cats_d
        ]
        bars = ax.bar(xd + (i - 1.0) * w4, spds, w4, label=ALG_LABELS[alg], color=ALG_COLORS[alg])
        if alg == "Dev_MP_TC":
            for b, val in zip(bars, spds):
                if val >= 1.05:
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        b.get_height() + 0.015,
                        f"{val:.2f}x",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        fontweight="bold",
                        color="#8a262a",
                    )
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.1)
    ax.set_xticks(xd)
    ax.set_xticklabels([c[0] for c in cats_d], fontsize=7.5)
    ax.set_ylabel("End-to-End Speedup (Dynamic)")
    ax.set_title("4. Dynamic Mode (g=4): Dev_MP_TC Beats Host Planners")
    ax.set_ylim(0.55, 1.65)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True)

    # ------------------------------------------------------------------
    # Panel 5: Dynamic Latency Breakdown (LBv2_Twilight, g=4, B=16 & B=64)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    algs_p5 = ["FlashInfer_Prefill", "Sort_LPT_TC", "Host_MP_TC", "Host_MP_Snap_TC", "Dev_MP_TC"]
    items = [("B=16", 16), ("B=64", 64)]
    labels_p5 = []
    kern_vals, d2h_vals, plan_vals, cg_flags = [], [], [], []
    for tag, B in items:
        for alg in algs_p5:
            r = m3b_idx[(alg, "Dynamic", "LBv2_Twilight", 4, B)]
            labels_p5.append(f"{ALG_LABELS[alg]}\n({tag})")
            kern_vals.append(r["Kernel_us"])
            d2h_vals.append(r["D2H_H2D_us"])
            plan_vals.append(r["Plan_us"])
            cg_flags.append(r["CUDAGraph_OK"])
    x5 = np.arange(len(labels_p5))
    kern_arr = np.array(kern_vals)
    d2h_arr = np.array(d2h_vals)
    plan_arr = np.array(plan_vals)
    ax.bar(x5, kern_arr, 0.58, label="Kernel + Merge (us)", color="#4C72B0")
    ax.bar(x5, d2h_arr, 0.58, bottom=kern_arr, label="D2H + H2D (us)", color="#DD8452")
    ax.bar(x5, plan_arr, 0.58, bottom=kern_arr + d2h_arr, label="CPU Plan (us)", color="#C44E52")
    for idx, (tot, cg) in enumerate(zip(kern_arr + d2h_arr + plan_arr, cg_flags)):
        if cg == 1:
            ax.text(idx, tot + 12, "CG=1", ha="center", va="bottom", fontsize=7, fontweight="bold", color="#2e6b3e")
    ax.axvline(4.5, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(x5)
    ax.set_xticklabels(labels_p5, rotation=32, ha="right", fontsize=7)
    ax.set_ylabel("Latency Breakdown (us)")
    ax.set_title("5. LBv2_Twilight (g=4, Dynamic): Plan & D2H Overhead")
    ax.set_ylim(0, 910)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", frameon=True)

    # ------------------------------------------------------------------
    # Panel 6: M3A (SIMT decode.cuh) vs M3B (TC16 prefill.cuh) at B=64
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    if m3a_idx:
        simt_fi = [m3a_idx[("FlashInfer_Cxx", "Steady", "Extreme_Outlier", g, 64)]["GPU_us"] for g in gs]
        simt_ik = [m3a_idx[("InKern_MergePath", "Steady", "Extreme_Outlier", g, 64)]["GPU_us"] for g in gs]
        tc_fi = [m3b_idx[("FlashInfer_Prefill", "Steady", "Extreme_Outlier", g, 64)]["GPU_us"] for g in gs]
        tc_mp = [m3b_idx[("Host_MP_TC", "Steady", "Extreme_Outlier", g, 64)]["GPU_us"] for g in gs]
        tc_dm = [m3b_idx[("Dev_MP_TC", "Steady", "Extreme_Outlier", g, 64)]["GPU_us"] for g in gs]

        w6 = 0.16
        bars1 = ax.bar(x - 2 * w6, simt_fi, w6, label="FlashInfer SIMT (M3A)", color="#A6BDD7")
        ax.bar(x - 1 * w6, simt_ik, w6, label="InKern MP SIMT (M3A)", color="#74C476")
        bars3 = ax.bar(x + 0 * w6, tc_fi, w6, label="FlashInfer TC16 (M3B)", color=ALG_COLORS["FlashInfer_Prefill"])
        ax.bar(x + 1 * w6, tc_mp, w6, label="Host MP TC16 (M3B)", color=ALG_COLORS["Host_MP_TC"])
        ax.bar(x + 2 * w6, tc_dm, w6, label="Dev MP TC16 (M3B)", color=ALG_COLORS["Dev_MP_TC"])

        for b, val in zip(bars1, simt_fi):
            ax.text(b.get_x() + b.get_width() / 2, val + 30, f"{val:.0f}", ha="center", va="bottom", fontsize=6.8)
        for j, b in enumerate(bars3):
            ax.text(
                b.get_x() + b.get_width() / 2,
                tc_fi[j] + 30,
                f"{tc_fi[j]/tc_mp[j]:.2f}x",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#2c4a7a",
            )
        ax.set_ylabel("Steady GPU Time (us)")
        ax.set_title("6. Extreme_Outlier (B=64): SIMT (M3A) vs. TC16 (M3B)")
        ax.set_ylim(0, 2500)
    else:
        # Fallback if M3A CSV is absent
        for wl, ls in [("Uniform_2048", "-"), ("Extreme_Outlier", "--")]:
            for alg in ["FlashInfer_Prefill", "Host_MP_TC", "Dev_MP_TC"]:
                vals = [m3b_idx[(alg, "Steady", wl, g, 64)]["BWUtil_pct"] for g in gs]
                ax.plot(x, vals, marker="o", linestyle=ls, label=f"{ALG_LABELS[alg]} ({wl[:4]})")
        ax.set_ylabel("DRAM BW Utilization (%)")
        ax.set_title("6. B=64 Compute Invariance Across g (TC16)")
        ax.set_ylim(50, 96)
    ax.set_xticks(x)
    ax.set_xticklabels([f"g={g}" for g in gs])
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", fontsize=7, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"\nSaved figure -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize M3B Tensor-Core GQA benchmark CSV.")
    parser.add_argument("--csv", type=Path, default=Path("results/kv_decode_m3b_tc_gqa.csv"))
    parser.add_argument("--m3a-csv", type=Path, default=Path("results/kv_decode_m3a_simt_gqa.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/m3b_tc_gqa_summary.png"))
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"ERROR: Could not find M3B CSV at {args.csv}", file=sys.stderr)
        sys.exit(1)

    m3b_idx = index_rows(load_nvbench_csv(args.csv))
    m3a_idx = index_rows(load_nvbench_csv(args.m3a_csv)) if args.m3a_csv.exists() else {}

    print_summary(m3b_idx, m3a_idx)
    make_figure(m3b_idx, m3a_idx, args.out)


if __name__ == "__main__":
    main()