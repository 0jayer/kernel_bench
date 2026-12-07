#!/usr/bin/env python3
"""Merge NVBench, Nsight Compute (ncu), and CG CSVs into consolidated CSV and Markdown tables."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

MATRIX_ORDER = [
    "cant",
    "consph",
    "FEM_3D_thermal2",
    "parabolic_fem",
    "thermal2",
    "rma10",
    "scircuit",
    "web-Google",
    "webbase-1M",
    "gupta2",
]

ALG_ORDER = [
    "CSR_ALG1",
    "CSR_ALG2",
    "CSR_Scalar",
    "CSR_Vector",
    "ELL",
    "SELL_C_Sigma",
    "Merge_CSR",
]

PATTERN_MAP = {
    "cant": "even-long (SPD)",
    "consph": "even-long (SPD)",
    "FEM_3D_thermal2": "even-short (SPD)",
    "parabolic_fem": "even-short (SPD)",
    "thermal2": "even-short (SPD)",
    "rma10": "moderate",
    "scircuit": "uneven",
    "web-Google": "uneven",
    "webbase-1M": "uneven (hub)",
    "gupta2": "uneven (dense)",
}


def parse_float(val: str):
    if val is None:
        return None
    s = val.strip().replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_nvbench_csvs(results_dir: Path):
    """Parse all NVBench CSVs in results_dir, handling duplicate header names."""
    data = {}
    for path in sorted(results_dir.glob("*.csv")):
        if path.name.startswith("ncu_") or path.name.startswith("cg_") or path.name.startswith("summary"):
            continue
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                continue
            if "Benchmark" not in header or "Matrix" not in header or "Alg" not in header:
                continue

            idx_matrix = header.index("Matrix")
            idx_alg = header.index("Alg")
            idx_skip = header.index("Skipped")
            idx_nnz = header.index("NNZ")
            idx_gpu = header.index("GPU Time (sec)")
            idx_elems = header.index("Elem/s (elem/sec)")
            idx_bw = header.index("GlobalMem BW (bytes/sec)")
            idx_bwutil = header.index("BWUtil")
            idx_batch = len(header) - 1 - header[::-1].index("Batch GPU (sec)")

            for row in reader:
                if len(row) <= max(idx_matrix, idx_alg, idx_skip):
                    continue
                mat = row[idx_matrix].strip()
                alg = row[idx_alg].strip()
                skipped = row[idx_skip].strip() == "Yes"
                if skipped or len(row) <= idx_batch:
                    data[(mat, alg)] = {"skipped": True}
                    continue

                nnz = parse_float(row[idx_nnz])
                gpu_s = parse_float(row[idx_gpu])
                elems_s = parse_float(row[idx_elems])
                bw_bs = parse_float(row[idx_bw])
                bw_util = parse_float(row[idx_bwutil])
                batch_s = parse_float(row[idx_batch])

                cold_gflops = (2.0 * elems_s / 1e9) if elems_s else None
                batch_gflops = (2.0 * nnz / batch_s / 1e9) if (nnz and batch_s) else None

                data[(mat, alg)] = {
                    "skipped": False,
                    "nnz": int(nnz) if nnz is not None else None,
                    "cold_us": gpu_s * 1e6 if gpu_s is not None else None,
                    "batch_us": batch_s * 1e6 if batch_s is not None else None,
                    "cold_gflops": cold_gflops,
                    "batch_gflops": batch_gflops,
                    "cold_bw_gbs": bw_bs / 1e9 if bw_bs is not None else None,
                    "bw_util_pct": bw_util * 100.0 if bw_util is not None else None,
                }
    return data


def parse_ncu_csvs(results_dir: Path):
    """Parse all ncu_*.csv files, extracting Matrix:Alg from NVTX stack and aggregating multi-kernel launches."""
    # key: (mat, alg) -> dict[kernel_id] -> metrics
    launches = defaultdict(lambda: defaultdict(dict))
    nvtx_re = re.compile(r'<default domain>:([^:"]+):([^:"]+):')

    for path in sorted(results_dir.glob("ncu_*.csv")):
        with path.open(encoding="utf-8") as f:
            lines = [line for line in f if not line.startswith("==") and line.strip()]

        header_idx = next((i for i, l in enumerate(lines) if l.startswith('"ID",')), None)
        if header_idx is None:
            continue

        reader = csv.DictReader(lines[header_idx:])
        nvtx_col = next((c for c in reader.fieldnames if "Push/Pop_Range" in c), None)
        if nvtx_col is None:
            continue

        for row in reader:
            matches = nvtx_re.findall(row.get(nvtx_col, ""))
            # Second NVTX push tag is <Matrix>:<Alg> inside spmv_exec
            mat_alg = next(((m, a) for (m, a) in matches if m != "spmv_exec"), None)
            if mat_alg is None:
                continue
            mat, alg = mat_alg
            kid = row.get("ID", "0")
            metric = row.get("Metric Name", "").strip()
            val = parse_float(row.get("Metric Value", ""))
            if val is not None:
                launches[(mat, alg)][kid][metric] = val

    agg = {}
    for key, per_kernel in launches.items():
        kernels = list(per_kernel.values())
        total_dram_bytes = sum(k.get("dram__bytes.sum", 0.0) for k in kernels)
        main_k = max(kernels, key=lambda k: k.get("dram__bytes.sum", 0.0))
        agg[key] = {
            "ncu_dram_mb": total_dram_bytes / 1e6,
            "ncu_dram_pct": main_k.get("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
            "warp_eff_pct": main_k.get("smsp__thread_inst_executed_per_inst_executed.pct"),
            "active_threads": main_k.get("smsp__thread_inst_executed_per_inst_executed.ratio"),
        }
    return agg


def parse_cg_csv(cg_path: Path):
    data = {}
    if not cg_path.exists():
        return data
    with cg_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["Matrix"].strip(), row["Alg"].strip())
            data[key] = {
                "cg_iters": int(row["Iters"]),
                "cg_conv": row["Converged"].strip(),
                "cg_setup_ms": parse_float(row["Setup_ms"]),
                "cg_solve_ms": parse_float(row["Solve_ms"]),
                "cg_spmv_pct": parse_float(row["SpMV_pct"]),
                "cg_vs_alg1": parse_float(row["Speedup_vs_ALG1"]),
                "cg_vs_alg2": parse_float(row["Speedup_vs_ALG2"]),
            }
    return data


def fmt(v, spec=".2f", suffix=""):
    if v is None:
        return "—"
    return f"{v:{spec}}{suffix}"


def main():
    parser = argparse.ArgumentParser(description="Consolidate SpMV + ncu + CG benchmark CSVs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/summary_all.csv"))
    parser.add_argument("--out-md", type=Path, default=Path("results/summary_tables.md"))
    args = parser.parse_args()

    nv = parse_nvbench_csvs(args.results_dir)
    ncu = parse_ncu_csvs(args.results_dir)
    cg = parse_cg_csv(args.results_dir / "cg_results.csv")

    # Write flat consolidated CSV
    fieldnames = [
        "Matrix", "Pattern", "Alg", "Skipped", "NNZ",
        "Cold_us", "Batch_us", "Cold_GFLOPs", "Batch_GFLOPs",
        "Cold_BW_GBs", "BWUtil_pct",
        "NCU_DRAM_MB", "NCU_DRAM_pct", "Warp_Eff_pct", "Active_Threads_per_Warp",
        "CG_Iters", "CG_Converged", "CG_Setup_ms", "CG_Solve_ms",
        "CG_SpMV_pct", "CG_Speedup_vs_ALG1", "CG_Speedup_vs_ALG2",
    ]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for mat in MATRIX_ORDER:
            for alg in ALG_ORDER:
                nv_r = nv.get((mat, alg), {})
                ncu_r = ncu.get((mat, alg), {})
                cg_r = cg.get((mat, alg), {})
                w.writerow({
                    "Matrix": mat,
                    "Pattern": PATTERN_MAP.get(mat, ""),
                    "Alg": alg,
                    "Skipped": "Yes" if nv_r.get("skipped") else "No",
                    "NNZ": nv_r.get("nnz", ""),
                    "Cold_us": fmt(nv_r.get("cold_us"), ".3f") if nv_r.get("cold_us") is not None else "",
                    "Batch_us": fmt(nv_r.get("batch_us"), ".3f") if nv_r.get("batch_us") is not None else "",
                    "Cold_GFLOPs": fmt(nv_r.get("cold_gflops"), ".2f") if nv_r.get("cold_gflops") is not None else "",
                    "Batch_GFLOPs": fmt(nv_r.get("batch_gflops"), ".2f") if nv_r.get("batch_gflops") is not None else "",
                    "Cold_BW_GBs": fmt(nv_r.get("cold_bw_gbs"), ".2f") if nv_r.get("cold_bw_gbs") is not None else "",
                    "BWUtil_pct": fmt(nv_r.get("bw_util_pct"), ".2f") if nv_r.get("bw_util_pct") is not None else "",
                    "NCU_DRAM_MB": fmt(ncu_r.get("ncu_dram_mb"), ".2f") if ncu_r.get("ncu_dram_mb") is not None else "",
                    "NCU_DRAM_pct": fmt(ncu_r.get("ncu_dram_pct"), ".2f") if ncu_r.get("ncu_dram_pct") is not None else "",
                    "Warp_Eff_pct": fmt(ncu_r.get("warp_eff_pct"), ".2f") if ncu_r.get("warp_eff_pct") is not None else "",
                    "Active_Threads_per_Warp": fmt(ncu_r.get("active_threads"), ".2f") if ncu_r.get("active_threads") is not None else "",
                    "CG_Iters": cg_r.get("cg_iters", ""),
                    "CG_Converged": cg_r.get("cg_conv", ""),
                    "CG_Setup_ms": fmt(cg_r.get("cg_setup_ms"), ".3f") if cg_r.get("cg_setup_ms") is not None else "",
                    "CG_Solve_ms": fmt(cg_r.get("cg_solve_ms"), ".3f") if cg_r.get("cg_solve_ms") is not None else "",
                    "CG_SpMV_pct": fmt(cg_r.get("cg_spmv_pct"), ".2f") if cg_r.get("cg_spmv_pct") is not None else "",
                    "CG_Speedup_vs_ALG1": fmt(cg_r.get("cg_vs_alg1"), ".3f") if cg_r.get("cg_vs_alg1") is not None else "",
                    "CG_Speedup_vs_ALG2": fmt(cg_r.get("cg_vs_alg2"), ".3f") if cg_r.get("cg_vs_alg2") is not None else "",
                })

    # Build Markdown deliverable tables
    md = []
    md.append("# Consolidated SpMV & Conjugate Gradient Results (RTX 5060 Ti, 448 GB/s Peak)\n")
    md.append("## 1. Full SpMV Benchmark & Hardware Counter Table\n")
    md.append("| Matrix | Pattern | Alg | Cold (us) | Batch (us) | Cold GFLOP/s | Batch GFLOP/s | Alg BW (GB/s) | NCU DRAM % | NCU DRAM (MB) | Warp Eff % | CG Solve (ms) | CG vs ALG1 | CG vs ALG2 |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for mat in MATRIX_ORDER:
        for alg in ALG_ORDER:
            nv_r = nv.get((mat, alg), {})
            ncu_r = ncu.get((mat, alg), {})
            cg_r = cg.get((mat, alg), {})
            if nv_r.get("skipped"):
                md.append(f"| {mat} | {PATTERN_MAP.get(mat, '')} | {alg} | OOM | OOM | — | — | — | — | — | — | — | — | — |")
                continue
            md.append(
                f"| {mat} | {PATTERN_MAP.get(mat, '')} | {alg} | "
                f"{fmt(nv_r.get('cold_us'), '.1f')} | "
                f"{fmt(nv_r.get('batch_us'), '.1f')} | "
                f"{fmt(nv_r.get('cold_gflops'), '.2f')} | "
                f"{fmt(nv_r.get('batch_gflops'), '.2f')} | "
                f"{fmt(nv_r.get('cold_bw_gbs'), '.1f')} | "
                f"{fmt(ncu_r.get('ncu_dram_pct'), '.1f', '%')} | "
                f"{fmt(ncu_r.get('ncu_dram_mb'), '.2f')} | "
                f"{fmt(ncu_r.get('warp_eff_pct'), '.1f', '%')} | "
                f"{fmt(cg_r.get('cg_solve_ms'), '.2f')} | "
                f"{fmt(cg_r.get('cg_vs_alg1'), '.3f', 'x')} | "
                f"{fmt(cg_r.get('cg_vs_alg2'), '.3f', 'x')} |"
            )

    md.append("\n## 2. Fastest Custom Kernel vs. Fastest cuSPARSE (Batch GFLOP/s)\n")
    md.append("| Matrix | Pattern | Fastest Custom | Custom Batch (us) | Custom Batch GFLOP/s | Fastest cuSPARSE | cuSPARSE Batch (us) | cuSPARSE Batch GFLOP/s | Custom / cuSPARSE |")
    md.append("|---|---|---|---:|---:|---|---:|---:|---:|")
    custom_algs = ["CSR_Scalar", "CSR_Vector", "ELL", "SELL_C_Sigma", "Merge_CSR"]
    cs_algs = ["CSR_ALG1", "CSR_ALG2"]
    for mat in MATRIX_ORDER:
        cust_cands = [(nv[(mat, a)]["batch_us"], a) for a in custom_algs if (mat, a) in nv and not nv[(mat, a)].get("skipped") and nv[(mat, a)].get("batch_us") is not None]
        cs_cands = [(nv[(mat, a)]["batch_us"], a) for a in cs_algs if (mat, a) in nv and nv[(mat, a)].get("batch_us") is not None]
        if not cust_cands or not cs_cands:
            continue
        best_c_us, best_c_alg = min(cust_cands)
        best_cs_us, best_cs_alg = min(cs_cands)
        c_gf = nv[(mat, best_c_alg)]["batch_gflops"]
        cs_gf = nv[(mat, best_cs_alg)]["batch_gflops"]
        ratio = best_cs_us / best_c_us
        md.append(
            f"| {mat} | {PATTERN_MAP.get(mat, '')} | {best_c_alg} | {best_c_us:.1f} | {c_gf:.2f} | "
            f"{best_cs_alg} | {best_cs_us:.1f} | {cs_gf:.2f} | {ratio:.3f}x |"
        )

    md_text = "\n".join(md) + "\n"
    args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"Wrote {args.out_csv} and {args.out_md}")


if __name__ == "__main__":
    main()