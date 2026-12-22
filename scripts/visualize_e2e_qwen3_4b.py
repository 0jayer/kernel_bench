#!/usr/bin/env python3
"""Combine Step A1 (36L Qwen3-4B Non-Attn) + Step A2 (36L Attn+Plan) into TPOT & tok/s."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_non_attn(path: Path):
    out = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[int(r["B"])] = {
                "eager_ms": float(r["Eager_NonAttn_ms"]),
                "graph_ms": float(r["CUDAGraph_NonAttn_ms"]),
                "gap_ms": float(r["PyTorch_LaunchGap_ms"]),
            }
    return out


def load_attn_36l(path: Path):
    out = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["Workload"], int(r["B"]), r["Alg"])
            out[key] = {
                "banks": int(r["KV_Banks"]),
                "tokens_36l": int(r["Total_KV_Tokens_36L"]),
                "attn_ms": float(r["Total_36L_ms"]),
                "per_layer_us": float(r["Per_Layer_us"]),
            }
    return out


def main():
    non_attn = load_non_attn(Path("results/qwen3_4b_non_attn.csv"))
    attn = load_attn_36l(Path("results/qwen3_4b_36layer_attn.csv"))

    workloads = ["Uniform_2048", "Extreme_Outlier", "AdaKV_Real", "Twilight_Real", "LBv2_Twilight"]
    batches = [4, 16, 64]

    rows = []
    print("\n=== End-to-End Qwen3-4B (36L, FP16, g=4) Decode TPOT & Throughput (RTX 5060 Ti) ===")
    hdr = (
        f"{'Workload':15s} {'B':>2s} | {'FI_TPOT(ms)':>11s} {'DevMP_TPOT(ms)':>14s} "
        f"{'Saved':>7s} {'E2E_Spd':>7s} | {'FI_tok/s':>9s} {'DevMP_tok/s':>11s} | {'Attn_Spd':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for wl in workloads:
        for B in batches:
            na = non_attn[B]
            fi_a = attn[(wl, B, "FlashInfer_Prefill_Dyn")]["attn_ms"]
            sl_a = attn[(wl, B, "Sort_LPT_TC_Dyn")]["attn_ms"]
            hm_a = attn[(wl, B, "Host_MP_TC_Dyn")]["attn_ms"]
            dm_a = attn[(wl, B, "Dev_MP_TC_CUDAGraph")]["attn_ms"]

            # Host-planned baselines cannot keep the full decode step inside one CUDAGraph
            fi_tpot = na["eager_ms"] + fi_a
            sl_tpot = na["eager_ms"] + sl_a
            hm_tpot = na["eager_ms"] + hm_a
            # Dev_MP_TC captures all 36 layers (non-attn + plan + attn + merge) in CUDAGraph
            dm_tpot = na["graph_ms"] + dm_a

            fi_tps = B * 1000.0 / fi_tpot
            dm_tps = B * 1000.0 / dm_tpot
            e2e_spd = fi_tpot / dm_tpot
            attn_spd = fi_a / dm_a

            print(
                f"{wl:15s} {B:2d} | {fi_tpot:11.3f} {dm_tpot:14.3f} "
                f"{fi_tpot - dm_tpot:6.2f}m {e2e_spd:6.3f}x | "
                f"{fi_tps:9.1f} {dm_tps:11.1f} | {attn_spd:7.3f}x"
            )

            for alg, tpot, attn_ms, non_attn_ms, cg in [
                ("FlashInfer_Prefill_Dyn", fi_tpot, fi_a, na["eager_ms"], 0),
                ("Sort_LPT_TC_Dyn", sl_tpot, sl_a, na["eager_ms"], 0),
                ("Host_MP_TC_Dyn", hm_tpot, hm_a, na["eager_ms"], 0),
                ("Dev_MP_TC_CUDAGraph", dm_tpot, dm_a, na["graph_ms"], 1),
            ]:
                rows.append({
                    "Workload": wl,
                    "B": B,
                    "Alg": alg,
                    "CUDAGraph": cg,
                    "NonAttn_36L_ms": round(non_attn_ms, 4),
                    "AttnPlan_36L_ms": round(attn_ms, 4),
                    "TPOT_ms": round(tpot, 4),
                    "User_tok_s": round(1000.0 / tpot, 2),
                    "Batch_tok_s": round(B * 1000.0 / tpot, 2),
                    "Attn_Share_Pct": round(100.0 * attn_ms / tpot, 2),
                })

    out_csv = Path("results/qwen3_4b_e2e_metrics.csv")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {out_csv}")

    # ------------------------------------------------------------------
    # 4-Panel Supervisor Summary Plot
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 7.8,
        "figure.titlesize": 12.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=220)
    fig.suptitle(
        "Qwen3-4B (36 Layers, FP16, g=4) End-to-End Decode TPOT & Throughput on RTX 5060 Ti",
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: TPOT Stacked Breakdown at B=16
    ax = axes[0, 0]
    wls_p1 = ["Uniform_2048", "Extreme_Outlier", "AdaKV_Real", "Twilight_Real", "LBv2_Twilight"]
    short_wl = ["Uniform\n2048", "Extreme\nOutlier", "AdaKV\nReal", "Twilight\nReal", "LBv2\nTwilight"]
    x = np.arange(len(wls_p1))
    w = 0.34
    na16 = non_attn[16]

    fi_attn16 = np.array([attn[(wl, 16, "FlashInfer_Prefill_Dyn")]["attn_ms"] for wl in wls_p1])
    dm_attn16 = np.array([attn[(wl, 16, "Dev_MP_TC_CUDAGraph")]["attn_ms"] for wl in wls_p1])
    fi_base16 = np.full(len(wls_p1), na16["graph_ms"])
    fi_gap16 = np.full(len(wls_p1), na16["gap_ms"])
    dm_base16 = np.full(len(wls_p1), na16["graph_ms"])

    ax.bar(x - w / 2, fi_base16, w, color="#B0BEC5", label="Model Weights/GEMMs (36L)")
    ax.bar(x - w / 2, fi_gap16, w, bottom=fi_base16, color="#DD8452", label="PyTorch Eager Launch Gap")
    ax.bar(x - w / 2, fi_attn16, w, bottom=fi_base16 + fi_gap16, color="#4C72B0", label="FlashInfer Attn+Plan (36L)")

    ax.bar(x + w / 2, dm_base16, w, color="#B0BEC5")
    ax.bar(x + w / 2, dm_attn16, w, bottom=dm_base16, color="#C44E52", label="Dev_MP_TC CUDAGraph Attn+Plan")

    for i in range(len(wls_p1)):
        fi_tot = fi_base16[i] + fi_gap16[i] + fi_attn16[i]
        dm_tot = dm_base16[i] + dm_attn16[i]
        ax.text(x[i] - w / 2, fi_tot + 0.6, f"{fi_tot:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(
            x[i] + w / 2,
            dm_tot + 0.6,
            f"{dm_tot:.1f}\n({fi_tot / dm_tot:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#8a262a",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(short_wl)
    ax.set_ylabel("TPOT (ms / output token, lower is better)")
    ax.set_title("1. B=16 Decode TPOT Breakdown (Left: FlashInfer, Right: Dev_MP_TC)")
    ax.set_ylim(0, 51)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True)

    # Panel 2: System Batch Throughput (tok/s) at B=4, 16, 64
    ax = axes[0, 1]
    pts = [
        ("Outlier\nB=16", "Extreme_Outlier", 16),
        ("Outlier\nB=64", "Extreme_Outlier", 64),
        ("LBv2\nB=16", "LBv2_Twilight", 16),
        ("LBv2\nB=64", "LBv2_Twilight", 64),
        ("Twilight\nB=64", "Twilight_Real", 64),
        ("AdaKV\nB=64", "AdaKV_Real", 64),
    ]
    xp = np.arange(len(pts))
    fi_tps_l = [B * 1000.0 / (non_attn[B]["eager_ms"] + attn[(wl, B, "FlashInfer_Prefill_Dyn")]["attn_ms"]) for (_, wl, B) in pts]
    dm_tps_l = [B * 1000.0 / (non_attn[B]["graph_ms"] + attn[(wl, B, "Dev_MP_TC_CUDAGraph")]["attn_ms"]) for (_, wl, B) in pts]

    b1 = ax.bar(xp - w / 2, fi_tps_l, w, color="#4C72B0", label="FlashInfer_Prefill_Dyn (Eager)")
    b2 = ax.bar(xp + w / 2, dm_tps_l, w, color="#C44E52", label="Dev_MP_TC (Full-Step CUDAGraph)")
    for i, bar in enumerate(b2):
        pct = 100.0 * (dm_tps_l[i] / fi_tps_l[i] - 1.0)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 35,
            f"+{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#8a262a",
        )
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in pts])
    ax.set_ylabel("System Decode Throughput (tok/s, higher is better)")
    ax.set_title("2. System Output Throughput (B x 1000 / TPOT)")
    ax.set_ylim(0, max(dm_tps_l) * 1.18)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", frameon=True)

    # Panel 3: 36-Layer Attention+Plan Speedup Alone (All 15 Workload x B)
    ax = axes[1, 0]
    w_b = 0.24
    xw = np.arange(len(wls_p1))
    for bi, B in enumerate(batches):
        spds = [
            attn[(wl, B, "FlashInfer_Prefill_Dyn")]["attn_ms"]
            / attn[(wl, B, "Dev_MP_TC_CUDAGraph")]["attn_ms"]
            for wl in wls_p1
        ]
        bars = ax.bar(xw + (bi - 1) * w_b, spds, w_b, label=f"B={B}")
        for bar, val in zip(bars, spds):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}x", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.1)
    ax.set_xticks(xw)
    ax.set_xticklabels(short_wl)
    ax.set_ylabel("36L Attention + Plan Speedup")
    ax.set_title("3. Isolated 36-Layer Attention+Plan Speedup (Dev_MP_TC vs FlashInfer)")
    ax.set_ylim(0.85, 1.62)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", ncol=3, frameon=True)

    # Panel 4: End-to-End Qwen3-4B TPOT Speedup (All 15 Workload x B)
    ax = axes[1, 1]
    for bi, B in enumerate(batches):
        spds = []
        for wl in wls_p1:
            fi_t = non_attn[B]["eager_ms"] + attn[(wl, B, "FlashInfer_Prefill_Dyn")]["attn_ms"]
            dm_t = non_attn[B]["graph_ms"] + attn[(wl, B, "Dev_MP_TC_CUDAGraph")]["attn_ms"]
            spds.append(fi_t / dm_t)
        bars = ax.bar(xw + (bi - 1) * w_b, spds, w_b, label=f"B={B}")
        for bar, val in zip(bars, spds):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.2f}x", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.1)
    ax.set_xticks(xw)
    ax.set_xticklabels(short_wl)
    ax.set_ylabel("End-to-End Decode Speedup (TPOT & tok/s)")
    ax.set_title("4. End-to-End Qwen3-4B Speedup (C++ FlashInfer Baseline, Zero Python .plan() Tax)")
    ax.set_ylim(0.95, 1.24)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", ncol=3, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = Path("results/qwen3_4b_e2e_summary.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_png}")


if __name__ == "__main__":
    main()