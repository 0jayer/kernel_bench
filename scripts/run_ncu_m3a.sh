#!/usr/bin/env bash
set -euo pipefail

BIN="./build/kv_decode_gqa_simt_bench"
OUT_DIR="results/ncu_m3a_raw"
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
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__bytes.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__grid_size,\
launch__block_size,\
launch__registers_per_thread,\
launch__shared_mem_per_block,\
smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio,\
smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,\
l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"

for G in 1 4 8; do
  for WL in Uniform_2048 Extreme_Outlier; do
    for ALG in FlashInfer_Cxx InKern_MergePath; do
      out_csv="${OUT_DIR}/${WL}_B64_g${G}_${ALG}.csv"
      echo "[ncu] g=${G} ${WL} B=64 Alg=${ALG} -> ${out_csv}"
      "$NCU_BIN" \
        --kernel-name-base demangled \
        --kernel-name regex:"BatchDecode|InKernel|MergePath|MergeSplit|OnDevice" \
        --metrics "$METRICS" \
        --print-units=base \
        --csv --log-file "$out_csv" \
        "$BIN" --profile --quiet --skip-verify \
        -a "g=${G}" -a "Workload=${WL}" -a "Alg=${ALG}" -a "B=64" >/dev/null
    done
  done
done

if [[ -n "${SUDO_USER:-}" ]]; then
  chown -R "${SUDO_USER}:${SUDO_USER}" "$OUT_DIR"
fi

echo "[done] Raw NCU CSVs written under ${OUT_DIR}/"
