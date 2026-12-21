#!/usr/bin/env python3
"""Parse M3B Nsight Compute raw CSV logs into results/ncu_m3b_summary.csv."""

import csv
import re
from pathlib import Path

RAW_DIR = Path("results/ncu_m3b_raw")
OUT_CSV = Path("results/ncu_m3b_summary.csv")
FNAME_RE = re.compile(r"^(?P<wl>.+)_B(?P<B>\d+)_g(?P<g>\d+)_(?P<alg>.+)$")


def to_float(s: str) -> float:
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return 0.0


def classify_role(kname: str) -> str:
    if "OnDeviceMergePathPlan" in kname:
        return "Planner"
    if "MergeSplitSlots" in kname or "VariableLengthMergeStates" in kname:
        return "Merge"
    return "Worker"


rows = []
for p in sorted(RAW_DIR.glob("*.csv")):
    m_fn = FNAME_RE.match(p.stem)
    if not m_fn:
        print(f"WARN: skipping unexpected filename {p.name}")
        continue
    wl = m_fn.group("wl")
    B = int(m_fn.group("B"))
    g = int(m_fn.group("g"))
    alg = m_fn.group("alg")

    with open(p, "r", newline="", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.startswith('"ID"') or ln.startswith('"')]
    if not lines:
        print(f"WARN: no CSV rows in {p}")
        continue

    by_inv = {}
    for r in csv.DictReader(lines):
        kid = int(r.get("ID", "0"))
        kname = r.get("Kernel Name", "")
        if "FlushL2" in kname:
            continue
        mname = r.get("Metric Name", "")
        mval = r.get("Metric Value", "0")
        entry = by_inv.setdefault((kid, kname), {})
        entry[mname] = to_float(mval)

    # Keep the final (L2-flushed NVBench --profile) invocation per Role
    last_by_role = {}
    for (kid, kname), m in sorted(by_inv.items(), key=lambda kv: kv[0][0]):
        role = classify_role(kname)
        last_by_role[role] = (kid, kname, m)

    total_dram_bytes = sum(
        m.get("dram__bytes.sum", 0.0) for (_, _, m) in last_by_role.values()
    )

    for role in ("Planner", "Worker", "Merge"):
        if role not in last_by_role:
            continue
        kid, kname, m = last_by_role[role]
        dur_us = m.get("gpu__time_duration.sum", 0.0) / 1000.0
        c_min = m.get("sm__cycles_active.min", 0.0)
        c_avg = m.get("sm__cycles_active.avg", 0.0)
        c_max = m.get("sm__cycles_active.max", 0.0)
        dram_b = m.get("dram__bytes.sum", 0.0)
        tc_pct = m.get(
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
            m.get("smsp__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active", 0.0),
        )
        iss_pct = m.get("smsp__issue_active.avg.pct_of_peak_sustained_active", 0.0)

        rows.append({
            "WL": wl,
            "B": B,
            "g": g,
            "Alg": alg,
            "Role": role,
            "InvID": kid,
            "Grid": int(m.get("launch__grid_size", 0.0)),
            "Block": int(m.get("launch__block_size", 0.0)),
            "Dur_us": round(dur_us, 2),
            "DRAM_Pct": round(m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0), 2),
            "DRAM_Bytes": int(round(dram_b)),
            "DRAM_Share_Pct": round(100.0 * dram_b / total_dram_bytes, 3) if total_dram_bytes > 0 else 0.0,
            "Occ_Pct": round(m.get("sm__warps_active.avg.pct_of_peak_sustained_active", 0.0), 2),
            "Regs": int(m.get("launch__registers_per_thread", 0)),
            "SMEM_B": int(m.get("launch__shared_mem_per_block", 0)),
            "SM_MaxAvg": round(c_max / c_avg, 3) if c_avg > 0 else 0.0,
            "SM_MaxMin": round(c_max / c_min, 2) if c_min > 0 else 0.0,
            "TC_Pct": round(tc_pct, 2),
            "Issue_Pct": round(iss_pct, 2),
            "MathThrot": round(
                m.get("smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio", 0.0), 3
            ),
            "SFU_XU_Pct": round(m.get("smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active", 0.0), 2),
            "LocLD": int(m.get("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", 0)),
            "LocST": int(m.get("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", 0)),
        })

if not rows:
    print("No rows parsed!")
    raise SystemExit(1)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

header = (
    f"{'WL':15s} {'B':>2s} {'Alg':18s} {'Role':7s} {'Grid':>4s} {'Dur_us':>7s} "
    f"{'DRAM%':>6s} {'DRAM_KB':>9s} {'Share%':>7s} {'Occ%':>6s} {'Regs':>4s} {'SMEM':>6s} "
    f"{'Imbal':>6s} {'TC%':>5s} {'Iss%':>5s} {'SpLD':>4s} {'SpST':>4s}"
)
print(header)
print("-" * len(header))
for r in rows:
    print(
        f"{r['WL']:15s} {r['B']:2d} {r['Alg']:18s} {r['Role']:7s} {r['Grid']:4d} {r['Dur_us']:7.2f} "
        f"{r['DRAM_Pct']:6.2f} {r['DRAM_Bytes']/1024.0:9.1f} {r['DRAM_Share_Pct']:7.3f} "
        f"{r['Occ_Pct']:6.2f} {r['Regs']:4d} {r['SMEM_B']:6d} {r['SM_MaxAvg']:6.3f} "
        f"{r['TC_Pct']:5.2f} {r['Issue_Pct']:5.2f} {r['LocLD']:4d} {r['LocST']:4d}"
    )
print(f"\nSaved -> {OUT_CSV}")