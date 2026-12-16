#!/usr/bin/env bash
# Runs each assigned model sequentially, NEVER multiple models simultaneously on one GPU.
set -euo pipefail
GPU="${1:?Usage: run_gpu_queue.sh <0|1> <smoke|full>}"
MODE="${2:?Usage: run_gpu_queue.sh <0|1> <smoke|full>}"
case "$GPU" in
  0) MODELS=(qwen3 deepseek) ;;
  1) MODELS=(gptoss olmo ministral) ;;
  *) echo "ERROR: only GPU0 and GPU1 are assigned. Refusing GPU $GPU" >&2; exit 2 ;;
esac
case "$MODE" in
  smoke)
    DATA=data/qs_items_unreviewed.jsonl
    OUT=outputs/qs_smoke_v1
    FLAGS=(--allow-unreviewed-smoke --limit-items 2 --seeds 42)
    ;;
  full)
    DATA=data/qs_items_reviewed.jsonl
    OUT=outputs/qs_v1
    FLAGS=(--seeds 42,123,2027,17,99)
    ;;
  *) echo "ERROR: choose smoke or full" >&2; exit 2 ;;
esac
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[[ -f "$DATA" ]] || { echo "ERROR: missing $DATA; freeze reviewed data before full." >&2;exit 2; }
mkdir -p outputs/.locks "$OUT/logs"
# Lock per physical GPU across smoke and full runs. No more than one runner per GPU.
exec 9>"outputs/.locks/gpu_${GPU}.lock"
if ! flock -n 9; then echo "GPU $GPU queue already active (lock held); refusing duplicate." >&2; exit 3; fi
printf '%s START GPU=%s MODE=%s MODELS=%s\n' "$(date -Is)" "$GPU" "$MODE" "${MODELS[*]}"
for MODEL in "${MODELS[@]}"; do
  case "$MODEL" in
    qwen3|deepseek|olmo) ENV_NAME=torch310 ;;
    gptoss) ENV_NAME=gptoss_test ;;
    ministral) ENV_NAME=ministral_test ;;
  esac
  # Per-model lock across all modes. Protects shared output and model-specific process.
  exec 8>"outputs/.locks/model_${MODEL}.lock"
  if ! flock -n 8; then echo "ERROR: $MODEL already in progress; stop and inspect." >&2; exit 3; fi
  LOG="$OUT/logs/${MODEL}.log"
  printf '%s START gpu=%s model=%s env=%s mode=%s\n' "$(date -Is)" "$GPU" "$MODEL" "$ENV_NAME" "$MODE" | tee -a "$LOG"
  if CUDA_VISIBLE_DEVICES="$GPU" conda run --no-capture-output -n "$ENV_NAME" \
      python -u scripts/run_model.py --model "$MODEL" --data "$DATA" \
      --outdir "$OUT" "${FLAGS[@]}" >>"$LOG" 2>&1; then
    printf '%s DONE gpu=%s model=%s mode=%s\n' "$(date -Is)" "$GPU" "$MODEL" "$MODE" | tee -a "$LOG"
  else
    status=$?
    printf '%s FAILED gpu=%s model=%s exit=%s; stopping this GPU queue. Check %s\n' \
      "$(date -Is)" "$GPU" "$MODEL" "$status" "$LOG" | tee -a "$LOG"
    exit "$status"
  fi
  flock -u 8
  exec 8>&-
done
printf '%s ALL DONE GPU=%s MODE=%s\n' "$(date -Is)" "$GPU" "$MODE"
