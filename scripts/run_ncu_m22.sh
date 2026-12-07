#!/usr/bin/env bash
set -euo pipefail

BIN="./build/kv_decode_bench"
OUT_DIR="results/ncu_m22_raw"
NCU_BIN="${NCU_BIN:-$(command -v ncu || find /usr/local/cuda* /opt/nvidia -maxdepth 4 -name ncu 2>/dev/null | head -n1)}"

if [[ -z "${NCU_BIN}" || ! -x "${NCU_BIN}" ]]; then
  echo "ERROR: Could not find ncu executable. Run with: sudo NCU_BIN=\"\$(which ncu)\" bash $0" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

METRICS="gpu__time_duration.sum,\
sm__cycles_active.min,\
sm__cycles_active.avg,\
sm__cycles_active.max,\
smsp__cycles_active.avg,\
smsp__cycles_active.max,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__bytes.sum,\
dram__bytes_read.sum,\
dram__bytes_write.sum,\
smsp__thread_inst_executed_per_inst_executed.pct,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__grid_size,\
launch__block_size,\
launch__registers_per_thread,\
launch__shared_mem_per_block"

run_point() {
  local wl="$1"
  local b="$2"
  local alg="$3"
  local out_csv="${OUT_DIR}/${wl}_B${b}_${alg}.csv"
  echo "[ncu] ${wl} B=${b} Alg=${alg} -> ${out_csv}"
  "$NCU_BIN" \
    --nvtx --nvtx-include "kv_exec/" \
    --metrics "$METRICS" \
    --print-units=base \
    --csv --log-file "$out_csv" \
    "$BIN" --profile --quiet --skip-verify \
    -a "Workload=${wl}" -a "B=${b}" -a "Bc=16" -a "Mode=Steady" -a "Alg=${alg}" >/dev/null
}

# 1) Regular baseline
for alg in FlashInfer_Cxx Sort_LPT Host_MergePath InKern_MergePath; do
  run_point "Uniform_2048" 64 "$alg"
done

# 2) Extreme skew (all 7 algs)
for alg in FlashInfer_Cxx Tangram_AOT Sort_LPT Host_MergePath Host_MergePath_Snap Dev_MergePath InKern_MergePath; do
  run_point "Extreme_Outlier" 16 "$alg"
done

# 3) Dynamic Group Varlen skew (all 7 algs)
for alg in FlashInfer_Cxx Tangram_AOT Sort_LPT Host_MergePath Host_MergePath_Snap Dev_MergePath InKern_MergePath; do
  run_point "Twilight_Dynamic" 16 "$alg"
done

if [[ -n "${SUDO_USER:-}" ]]; then
  chown -R "${SUDO_USER}:${SUDO_USER}" "$OUT_DIR"
fi

echo "[done] Raw NCU CSVs written under ${OUT_DIR}/"
