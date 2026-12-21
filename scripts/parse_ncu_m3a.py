import csv
from pathlib import Path

RAW_DIR = Path("results/ncu_m3a_raw")
OUT_CSV = Path("results/ncu_m3a_summary.csv")

def to_float(s: str) -> float:
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return 0.0

rows = []
for p in sorted(RAW_DIR.glob("*.csv")):
    # filename: <WL>_B64_g<G>_<ALG>.csv
    stem = p.stem
    parts = stem.split("_B64_g")
    wl = parts[0]
    g_str, alg = parts[1].split("_", 1)
    g = int(g_str)

    # Collect per-invocation metrics
    by_inv = {}
    with open(p, "r", newline="") as f:
        # Skip non-CSV preamble lines if any
        lines = [ln for ln in f if ln.startswith('"ID"') or ln.startswith('"')]
    if not lines:
        print(f"WARN: no CSV rows in {p}")
        continue
    reader = csv.DictReader(lines)
    for r in reader:
        kid = r.get("ID", "")
        kname = r.get("Kernel Name", "")
        mname = r.get("Metric Name", "")
        mval = r.get("Metric Value", "0")
        entry = by_inv.setdefault((kid, kname), {})
        entry[mname] = to_float(mval)

    for (kid, kname), m in by_inv.items():
        if "FlushL2" in kname:
            continue
        role = "Fixup" if ("Fixup" in kname or "Merge" in kname) else "Worker"
        dur_us = m.get("gpu__time_duration.sum", 0.0) / 1000.0
        c_min = m.get("sm__cycles_active.min", 0.0)
        c_avg = m.get("sm__cycles_active.avg", 0.0)
        c_max = m.get("sm__cycles_active.max", 0.0)
        rows.append({
            "WL": wl, "g": g, "Alg": alg, "Role": role,
            "Grid": m.get("launch__grid_size", 0.0),
            "Dur_us": round(dur_us, 2),
            "DRAM_Pct": round(m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0), 2),
            "Occ_Pct": round(m.get("sm__warps_active.avg.pct_of_peak_sustained_active", 0.0), 2),
            "Regs": int(m.get("launch__registers_per_thread", 0)),
            "SMEM_B": int(m.get("launch__shared_mem_per_block", 0)),
            "SM_MaxAvg": round(c_max / c_avg, 3) if c_avg > 0 else 0.0,
            "SM_MaxMin": round(c_max / c_min, 2) if c_min > 0 else 0.0,
            "MathThrot": round(m.get("smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio", 0.0), 3),
            "SFU_XU_Pct": round(m.get("smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active", 0.0), 2),
            "LocLD": int(m.get("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", 0)),
            "LocST": int(m.get("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", 0)),
        })

if rows:
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    header = f"{'WL':16s} {'g':>1s} {'Alg':16s} {'Role':6s} {'Grid':>4s} {'Dur_us':>8s} {'DRAM%':>6s} {'Occ%':>6s} {'Regs':>4s} {'SMEM':>6s} {'Imbal':>6s} {'MThrot':>6s} {'SFU%':>6s} {'SpillLD':>7s} {'SpillST':>7s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['WL']:16s} {r['g']:1d} {r['Alg']:16s} {r['Role']:6s} {int(r['Grid']):4d} {r['Dur_us']:8.2f} {r['DRAM_Pct']:6.2f} {r['Occ_Pct']:6.2f} {r['Regs']:4d} {r['SMEM_B']:6d} {r['SM_MaxAvg']:6.3f} {r['MathThrot']:6.3f} {r['SFU_XU_Pct']:6.2f} {r['LocLD']:7d} {r['LocST']:7d}")
    print(f"\nSaved -> {OUT_CSV}")
else:
    print("No rows parsed!")
