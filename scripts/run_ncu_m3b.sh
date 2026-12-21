#!/usr/bin/env bash
set -euo pipefail

BIN="./build/kv_decode_gqa_tc_bench"
OUT_DIR="results/ncu_m3b_raw"
NCU_BIN="${NCU_BIN:-$(command -v ncu || find /usr/local/cuda* /opt/nvidia -maxdepth 4 -name ncu 2>/dev/null | head -n1)}"

if [[ -z "${NCU_BIN}" || ! -x "${NCU_BIN}" ]]; then
  echo "ERROR: Could not find ncu executable. Run with: sudo NCU_BIN=\"\$(which ncu)\" bash $0" >&2
  exit 1
fi

if [[ ! -x "${BIN}" ]]; then
  echo "ERROR: Binary ${BIN} not found or not executable." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

# Base sm_120 metrics verified in M3A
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

# Probe optional Tensor Core & issue_active metrics safely on this GPU/NCU version
QUERY_OUT="$("$NCU_BIN" --query-metrics 2>/dev/null || true)"
for OPT_M in \
  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active" \
  "smsp__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active" \
  "smsp__issue_active.avg.pct_of_peak_sustained_active"; do
  base_m="${OPT_M%%.*}"
  if echo "$QUERY_OUT" | grep -q "$base_m"; then
    METRICS="${METRICS},${OPT_M}"
  fi
done

G=4
KERNEL_REGEX="BatchPrefillWithPagedKVCacheKernel|UnifiedTcTaskKernel|OnDeviceMergePathPlanKernel|MergeSplitSlotsKernel|VariableLengthMergeStates"

run_idx=0
total_runs=16
for WL in Extreme_Outlier LBv2_Twilight; do
  for B in 16 64; do
    for ALG in FlashInfer_Prefill Sort_LPT_TC Host_MP_TC Dev_MP_TC; do
      run_idx=$((run_idx + 1))
      out_csv="${OUT_DIR}/${WL}_B${B}_g${G}_${ALG}.csv"
      echo "[ncu ${run_idx}/${total_runs}] g=${G} ${WL} B=${B} Alg=${ALG} -> ${out_csv}"
      "$NCU_BIN" \
        --kernel-name-base demangled \
        --kernel-name regex:"${KERNEL_REGEX}" \
        --metrics "$METRICS" \
        --print-units=base \
        --csv --log-file "$out_csv" \
        "$BIN" --profile --quiet --skip-verify \
        -a "g=${G}" -a "Mode=Steady" -a "Workload=${WL}" -a "Alg=${ALG}" -a "B=${B}" >/dev/null
    done
  done
done

if [[ -n "${SUDO_USER:-}" ]]; then
  chown -R "${SUDO_USER}:${SUDO_USER}" "$OUT_DIR"
fi

echo "[done] Raw M3B NCU CSVs written under ${OUT_DIR}/"