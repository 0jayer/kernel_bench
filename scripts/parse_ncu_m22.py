import csv
import glob
import os
from collections import defaultdict

RAW_DIR = "results/ncu_m22_raw"
OUT_CSV = "results/ncu_m22_summary.csv"

UNIT_SCALE = {
    "byte": 1.0,
    "kbyte": 1e3,
    "mbyte": 1e6,
    "gbyte": 1e9,
    "ns": 1e-3,
    "nsecond": 1e-3,
    "us": 1.0,
    "usecond": 1.0,
    "ms": 1e3,
    "msecond": 1e3,
    "s": 1e6,
    "second": 1e6,
}

def to_float(val_str: str, unit: str) -> float:
    v = float(val_str.replace(",", "").strip())
    return v * UNIT_SCALE.get(unit.strip().lower(), 1.0)

def classify_role(kernel_name: str) -> str:
    if "OnDeviceMergePathPlanKernel" in kernel_name:
        return "Planner"
    if (
        "MergeSplitSlotsKernel" in kernel_name
        or "MergePathBoundaryFixupKernel" in kernel_name
        or "MergeStates" in kernel_name
    ):
        return "MergeStates"
    return "Worker"

def main():
    rows_out = []
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV files found under {RAW_DIR}")

    for path in files:
        base = os.path.basename(path)[:-4]
        wl_part, rest = base.split("_B", 1)
        b_str, alg = rest.split("_", 1)

        with open(path, newline="") as f:
            lines = [ln for ln in f if not ln.startswith("==")]

        start_idx = next((i for i, ln in enumerate(lines) if ln.startswith('"ID"')), None)
        if start_idx is None:
            print(f"[warn] Could not find NCU CSV header in {path}")
            continue

        reader = csv.DictReader(lines[start_idx:])
        kernels = defaultdict(dict)
        meta = {}
        for row in reader:
            kid = (row["ID"], row["Kernel Name"])
            meta[kid] = (row.get("Grid Size", ""), row.get("Block Size", ""))
            mname = row["Metric Name"]
            munit = row.get("Metric Unit", "")
            mval = row.get("Metric Value", "") if "Metric Value" in row else ""
            if mname and mval and mval != "n/a":
                kernels[kid][mname] = to_float(mval, munit)

        for (kid_num, kname), m in sorted(kernels.items(), key=lambda x: int(x[0][0])):
            grid, block = meta[(kid_num, kname)]
            cyc_avg = m.get("sm__cycles_active.avg", 0.0)
            cyc_max = m.get("sm__cycles_active.max", 0.0)
            cyc_min = m.get("sm__cycles_active.min", 0.0)
            sp_avg = m.get("smsp__cycles_active.avg", 0.0)
            sp_max = m.get("smsp__cycles_active.max", 0.0)

            rows_out.append({
                "Workload": wl_part,
                "B": b_str,
                "Alg": alg,
                "Role": classify_role(kname),
                "Grid": grid,
                "Block": block,
                "Dur_us": f"{m.get('gpu__time_duration.sum', 0.0):.2f}",
                "DRAM_Peak_Pct": f"{m.get('dram__throughput.avg.pct_of_peak_sustained_elapsed', 0.0):.2f}",
                "DRAM_MB": f"{m.get('dram__bytes.sum', 0.0) / 1e6:.3f}",
                "DRAM_Read_MB": f"{m.get('dram__bytes_read.sum', 0.0) / 1e6:.3f}",
                "DRAM_Write_MB": f"{m.get('dram__bytes_write.sum', 0.0) / 1e6:.3f}",
                "SM_Imbal_MaxAvg": f"{(cyc_max / cyc_avg) if cyc_avg > 0 else 0.0:.3f}",
                "SM_Imbal_MaxMin": f"{(cyc_max / cyc_min) if cyc_min > 0 else 0.0:.3f}",
                "Warp_Imbal_MaxAvg": f"{(sp_max / sp_avg) if sp_avg > 0 else 0.0:.3f}",
                "Warp_Eff_Pct": f"{m.get('smsp__thread_inst_executed_per_inst_executed.pct', 0.0):.2f}",
                "Occ_Pct": f"{m.get('sm__warps_active.avg.pct_of_peak_sustained_active', 0.0):.2f}",
                "Regs": int(m.get("launch__registers_per_thread", 0.0)),
                "Smem_B": int(m.get("launch__shared_mem_per_block", 0.0)),
            })

    fieldnames = [
        "Workload", "B", "Alg", "Role", "Grid", "Block", "Dur_us",
        "DRAM_Peak_Pct", "DRAM_MB", "DRAM_Read_MB", "DRAM_Write_MB",
        "SM_Imbal_MaxAvg", "SM_Imbal_MaxMin", "Warp_Imbal_MaxAvg",
        "Warp_Eff_Pct", "Occ_Pct", "Regs", "Smem_B",
    ]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    print(f"Wrote {len(rows_out)} kernel rows to {OUT_CSV}")

if __name__ == "__main__":
    main()
