#!/usr/bin/env bash
# Start TWO tmux sessions for GPUs 0 and 1; queues are sequential inside each GPU.
set -euo pipefail
MODE="${1:?Usage: bash scripts/launch_gpu_queues.sh smoke|full}"
case "$MODE" in smoke) OUT=outputs/qs_smoke_v1; DATA=data/qs_items_unreviewed.jsonl;; full) OUT=outputs/qs_v1; DATA=data/qs_items_reviewed.jsonl;; *)echo 'Use smoke or full' >&2; exit 2;; esac
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
command -v tmux >/dev/null || { echo 'Install tmux first' >&2; exit 2; }
command -v conda >/dev/null || { echo 'conda not on PATH' >&2; exit 2; }
command -v flock >/dev/null || { echo 'flock not installed' >&2; exit 2; }
[[ -f "$DATA" ]] || { echo "Missing $DATA; perform manual review and freeze first." >&2; exit 2; }
if [[ "$MODE" == full ]]; then
  python - "$DATA" <<'PY'
import json,sys
from collections import Counter
rows=[json.loads(x) for x in open(sys.argv[1],encoding='utf8') if x.strip()]
assert len(rows)==420 and all(r.get('approved') for r in rows), 'Full data must have 420 approved conditions'
print('Full input validated:',len(rows),'approved prompt conditions')
PY
fi
mkdir -p "$OUT/logs"
for gpu in 0 1; do
  SESSION="qs_${MODE}_gpu${gpu}"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: $SESSION already exists. Inspect it before starting another." >&2
    exit 3
  fi
done
for gpu in 0 1; do
  SESSION="qs_${MODE}_gpu${gpu}"
  # Quoted script is run inside tmux as a shell; queue manages both global GPU and per-model locks.
  tmux new-session -d -s "$SESSION" \
    "cd '$ROOT' && bash scripts/run_gpu_queue.sh '$gpu' '$MODE' >> '$OUT/logs/queue_gpu${gpu}.log' 2>&1"
  echo "Started $SESSION: $( [[ $gpu == 0 ]] && echo 'qwen3 -> deepseek' || echo 'gptoss -> olmo -> ministral' )"
done
printf 'Inspect: tmux ls; tail -n 15 %s/logs/queue_gpu{0,1}.log\n' "$OUT"
