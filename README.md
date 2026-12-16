# Improving Multilingual LLM Reasoning Robustness

**Detecting and Reducing Misleading Cross-Language Restatements**

CS541A — Fall 2026 Course Project, Stevens Institute of Technology

**Authors:** Zhishan Yuan, Hongbo Liu, Shashidhar Reddy Javaji

[Final project report (PDF)](CS541_Project_Final_Report.pdf)

## Overview

English restatements can help language models solve multilingual questions. However, a restatement may change an important fact and lead the model to answer a different question, even when the correct original question is available.

For example, if Ming has 12 apples and Hong has half as many, the correct total is 18. If an English restatement incorrectly changes *half* to *twice*, the alternative answer becomes 36. A model that returns 36 may be solving the wrong question rather than making an arithmetic mistake.

We investigate whether faithful English improves reasoning, how input order and source labels affect conflicting inputs, and whether conflict detection can reduce errors while retaining the benefits of faithful English.

## Experimental setup

We use 200 aligned mathematics problems derived from MGSM-Rev2 and evaluate four reasoning models:

| Model | Runner argument |
| --- | --- |
| Qwen3-8B | `qwen3` |
| GPT-OSS-20B | `gptoss` |
| DeepSeek-R1-Distill-Llama-8B | `deepseek` |
| OLMo-3-7B-Think | `olmo` |

The initial experiment covers six languages (English, German, French, Spanish, Chinese and Japanese) and five conditions, giving 24,000 responses. The follow-up experiments use 50 development problems and 150 test problems in English, German, Chinese and Japanese. Each Test150 condition contains 2,400 item–language–model configurations.

We measure original-answer accuracy, counterfactual (CF) matching and generated-token cost. CF is the proportion of responses matching the answer implied by the conflicting restatement. It measures answer agreement, not the model's internal reasoning mechanism.

## Main results

### 1. Faithful and conflicting English

| Initial condition | Accuracy (%) | CF (%) |
| --- | ---: | ---: |
| Original only | 88.38 | — |
| Faithful English | 93.00 | — |
| Conflicting English | 69.77 | 23.77 |
| Faithful English + check | 94.96 | — |
| Conflicting English + check | 86.40 | 7.65 |

Faithful English improves accuracy, whereas conflicting English can mislead the model. A general checking instruction recovers much of the lost accuracy in the reasoning-prefix setting.

### 2. Input order and source labels

| Verification setting | Original-first CF (%) | English-first CF (%) |
| --- | ---: | ---: |
| Original unlabeled | 14.67 | 64.17 |
| Light verification | 14.04 | 20.33 |
| Strong verification | 7.13 | 8.33 |

Light verification identifies the original question and uses a general checking prefix. Strong verification uses explicit authority labels and asks the model to follow the original if the texts disagree. Identifying the original substantially reduces interference when English appears first.

### 3. Conflict-aware verification

| Method | Faithful accuracy (%) | Conflict accuracy (%) | CF (%) |
| --- | ---: | ---: | ---: |
| Original only | 87.92 | 87.92 | 0.88* |
| Light (EF) | 95.00 | 74.75 | 20.33 |
| Strong (EF) | 92.75 | 84.96 | 8.33 |
| Selective verification (EF) | 94.88 | 83.25 | 10.46 |
| Detect and discard (EF) | 94.42 | 84.92 | 5.21 |
| Strong (OF) | 93.17 | 86.96 | 7.13 |

*Original-only CF is incidental matching without a restatement. EF = English first; OF = original first.*

The detector achieves 91.83% conflict recall and a 2.79% false-positive rate on Test150. Selective verification applies Strong when a conflict is flagged; detect and discard instead solves the original alone. Both use Light otherwise. These policies trade accuracy and robustness against extra inference cost. The evaluation routes cached solver responses and does not measure online latency.

All numbers above are taken from the final course report. See [reported metrics](results/reported_metrics.csv) for the machine-readable summary.

## Repository structure

```text
cs541-multilingual-reasoning/
├── README.md
├── requirements.txt
├── CS541_Project_Final_Report.pdf
├── data/
│   ├── initial.jsonl
│   ├── check.jsonl
│   ├── source_metadata.json
│   └── README.md
├── scripts/
│   ├── run_experiment.py
│   ├── common.py
│   ├── analyze.py
│   └── export_course_data.py
├── results/
│   ├── reported_metrics.csv
│   └── README.md
└── tests/
    └── test_data.py
```

`initial.jsonl` contains 3,600 input cases; `check.jsonl` contains 2,400 cases reconstructed using the historical checking-prefix rule. Each case is evaluated with four models. The public snapshot contains the course-specific input data and reported aggregate results, not the full historical prediction caches or exact Test150 manifests. Model weights and raw generated reasoning are not included.

## Getting started

Use Python 3.10 or newer. CPU checks require only the Python standard library.

```bash
git clone https://github.com/ZhishanYuan/cs541-multilingual-reasoning.git
cd cs541-multilingual-reasoning
python -m unittest discover -s tests -v
python scripts/run_experiment.py --model qwen3 \
    --data data/initial.jsonl --seeds 42 --dry-run
```

### Run GPU inference

Install a CUDA-compatible PyTorch build and the dependencies in `requirements.txt`. Download an official checkpoint to a local directory. Use versions of Transformers and Accelerate that support the chosen checkpoint; GPT-OSS may require additional model-specific runtime packages.

```bash
python -m pip install -r requirements.txt
export MODEL_PATH=/path/to/Qwen3-8B

CUDA_VISIBLE_DEVICES=0 python scripts/run_experiment.py \
    --model qwen3 --model-path "$MODEL_PATH" \
    --data data/initial.jsonl --outdir outputs/initial \
    --seeds 42 --max-new-tokens 8192 --top-p 0.95 \
    --strict-template --template-check
```

This checks the tokenizer and prompt template without generating answers. Replace `--template-check` with `--max-jobs 4` for a small inference test. Remove `--max-jobs 4` to continue the full run. Use `data/check.jsonl` and `outputs/check` for the checking conditions. For other models, set the corresponding runner argument and local checkpoint path. The runner resumes matching runs and rejects incompatible output configurations.

The report's later solver runs use seed 42, an 8,192-token generation cap, top-p 0.95 and temperature 0.6 (1.0 for GPT-OSS). The command above is an example run; exact historical package versions, checkpoint revisions and initial-stage runtime settings are not fully recorded here.

### Recover historical results (project authors)

The original research project contains the additional course manifests and historical predictions. On that server, run the supplied exporter with a new destination directory:

```bash
python scripts/export_course_data.py \
    --source /path/to/original/project \
    --dest /path/to/new/course_export
```

Run this from the course repository with access to the source project, or copy the exporter to the server and adjust its script path. It checks case coverage and prompt/answer consistency, and exports structured predictions and token counts without generated reasoning traces. If a check fails, inspect the source files before proceeding.

After a successful export, copy the exported `data/*.jsonl` and `results/cache/` into the course repository. Then run:

```bash
python scripts/analyze.py --root . --out results/recomputed.csv
```

The analysis requires the complete four-model caches for all five stages: `initial`, `check`, `solver`, `detector` and `original`. It cannot recompute the full historical report from aggregate CSV values alone. The exact Test150 split should be recovered rather than recreated by random sampling.

## Data attribution

The question data are adapted from [MGSM-Rev2](https://github.com/google-research-datasets/MGSM-Rev2) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [data/README.md](data/README.md) for attribution and adaptation details. Model weights are not redistributed and are subject to their respective licenses.

This repository supports the CS541A course report and focuses on controlled multilingual arithmetic experiments.
