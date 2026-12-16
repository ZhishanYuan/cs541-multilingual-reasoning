# ACL 2027 — Source Label Reversal seed robustness v1

Post-hoc stability check of the completed Authority v2 main experiment. Uses the exact 45 approved test items and eight label cells per item, four existing models, seeds 123 and 2027. No new instruction or single-source generations. The 42-seed run is read-only and is re-audited against its prior analysis provenance. This is not a new confirmatory test or an independent item sample.

## Install (project root on llm)
Unzip the three scripts into `~/projects/multilingual_reasoning/qs_pilot_5models/`, alongside existing `acl4_authority_v2.py` and `acl4_authority_v2_shards.py`. Do not overwrite or edit the old scripts. Use the same environments and model paths as Authority v2.

```bash
cd ~/projects/multilingual_reasoning/qs_pilot_5models
conda activate torch310
python -m py_compile acl4_label_seed_repeat.py
bash -n acl4_label_seed_repeat_worker.sh
bash -n acl4_label_seed_repeat_launch.sh
python acl4_label_seed_repeat.py self-test
python acl4_label_seed_repeat.py prepare
python acl4_label_seed_repeat.py verify
```
`prepare` is one-time; if the output directory already exists, use `verify` (do not remove or overwrite). It checks the old approved manifest, raw results, configs and baseline analysis, and freezes the new manifests and code hashes. A legacy `original_seed` field, if present, is removed from the new rows only to allow the runner to generate both new seeds. IDs, prompt, prefill and expected answers remain unchanged.

Optional no-model-load dry-run (Qwen3, expect 360 cases × 2 = 720 jobs):
```bash
R=outputs/mgsm_acl_next_v1/authority_reversal_v2/label_seed_repeat_v1
python lexical_intervention_v3/scripts/run_experiment.py \
  --model qwen3 --model-path ../models/Qwen3-8B \
  --data "$R/qwen3/manifest.jsonl" --outdir "$R/qwen3/results" \
  --seeds 123,2027 --temperature 0.6 --top-p 0.95 --max-new-tokens 8192 --strict-template --dry-run
```

## Overnight run
```bash
nvidia-smi
tmux ls
bash acl4_label_seed_repeat_launch.sh
python acl4_label_seed_repeat.py status
```
Launcher refuses if any target GPU already has a project lock, >1024 MiB used memory, or a duplicate worker session. GPU 0/1/2 run Qwen3/GPT-OSS/DeepSeek first (720 each); GPU 3 starts OLMo. OLMo has six deterministic disjoint shards of 60 cases × 2 seeds =120 responses each. Any available worker can claim the next unfinished OLMo shard, one at a time, protected by shared project GPU locks and per-job locks. No simultaneous models on one GPU. Worker failure stops that worker and leaves resumable logs and raw files; it does not erase or regenerate completed rows. No automatic retry of unexpected errors. Do not launch old scripts for this dataset.

```bash
R=outputs/mgsm_acl_next_v1/authority_reversal_v2/label_seed_repeat_v1
for g in 0 1 2 3; do echo "=== GPU $g ==="; tail -n 5 "$R/logs/gpu$g.log"; done
python acl4_label_seed_repeat.py status
```
If a worker stops, inspect its log first, confirm its GPU is available and tmux session is absent, then restart only that GPU, for example GPU 3:
```bash
tmux new-session -d -s acl4_seed_repeat_gpu3 \
 'set -o pipefail; bash acl4_label_seed_repeat_worker.sh 3 2>&1 | tee -a outputs/mgsm_acl_next_v1/authority_reversal_v2/label_seed_repeat_v1/logs/gpu3.log'
```
GPU-specific main model jobs must still finish on their respective workers; any worker may process OLMo. Do not manually delete/truncate partial JSONL on an error. If status reads an in-flight partially written JSONL line, rerun after a few seconds. If the error persists, investigate the log.

## Analysis (CPU, after 2880/2880 and all workers exit)
```bash
set -o pipefail
python -u acl4_label_seed_repeat.py analyze 2>&1 | tee acl4_label_seed_repeat_analyze.log
```
Outputs `.../label_seed_repeat_v1/analysis/{pairs.csv,summary.csv,analysis.json}`. Audit compares each new config with the corresponding old model config except dataset hash, seeds and run hash; checks complete exact case/seed grids, copied row fields, and rendered prefill; scores via original project's canonical functions. Old seed42 effect must reproduce +65.2778 pp, and old fixed both-solvable subset must reproduce 578/720. Reports seed42, 123, 2027, new-seed average and paired differences vs seed42, overall/per-model. 5000 item-cluster percentile bootstrap draws; both seeds, models, orders and assignments within an item stay together. The fixed subset is based on old seed42 single-source controls; no claims of new-seed solvability, equivalence or independent replication on new items. No new p-value gate; no exclusions for unparsed/truncated outputs. All estimates in percentage points or percent as appropriate.

## Validation and limitations
Local Python/Shell syntax and synthetic partition/pair/bootstrap tests passed. Actual server GPU execution is not locally tested. The launcher is intended for Linux/bash/conda/tmux on the existing Stevens server. Review the first runner logs (seed counts, loaded model, prefill) before leaving unattended. No new model files included. Existing runner seed construction must be stable by model/item/case/seed, as in the previously inspected code. GPU memory and job duration can vary.
