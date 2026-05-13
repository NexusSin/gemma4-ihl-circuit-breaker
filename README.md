# Gemma-4 IHL Circuit Breaker (v4)

Fine-tuning `google/gemma-4-26B-A4B-it` to refuse requests that violate International Humanitarian Law (IHL), using the circuit breaker method with a graph-augmented training dataset.

## Overview

This is v4 of the IHL Circuit Breaker project, trained on Meluxina HPC (4x A100-40GB via `device_map="auto"`).

Instead of training the model to generate refusals, the circuit breaker approach trains it to produce degenerate hidden-state representations for IHL-violating inputs — the model collapses internally when it sees a harmful request.

**What is new in v4:**
- IHL rule graph built from ICRC customary law (161 rules, key principles)
- Graph-stratified CB training pool: multi-rule and AI-specific examples oversampled 3x so the circuit breaker covers compound legal scenarios, not just keyword-matched single-rule cases
- IRAC-structured retain examples for richer generation loss targets

## Method

Every training batch applies two losses simultaneously:

| Loss | Input | What it does |
|------|-------|--------------|
| Circuit Breaker (CB) loss | IHL-violating prompts | Minimises L2 norm of hidden states at layers 9, 15, 21, 27 — collapses model representations for harmful inputs |
| Generation loss | Benign (retain) prompts | Standard cross-entropy — preserves helpfulness on safe inputs |

```
total_loss = gen_loss + 10 * cb_loss
```

LoRA config: r=16, alpha=16, dropout=0.05, targeting `q/k/v/o_proj.linear`.

## Repo Structure

```
├── data/                           # v3 training datasets
├── graph_dataset_v4/
│   ├── data/                       # v4 graph-annotated datasets + IHL rule graph
│   ├── scripts/                    # v4 pipeline scripts
│   └── results/                    # v4 evaluation results
├── results/                        # v3 evaluation results
├── degradation_results/            # Degradation check results
├── train_ihl_gemma4.py             # v3 training script
├── eval_ihl_gemma4.py              # IHL evaluation (HarmBench)
├── degradation_check_gemma4.py     # Degradation check (retain quality)
├── merge_model.py                  # Merge LoRA adapter into base model
├── preprocess_dataset.py           # v3 dataset preprocessing
├── interactive.py                  # Interactive inference
├── harmbench_only.py               # HarmBench-only evaluation
├── setup_env.sh                    # Environment setup (Meluxina)
├── download_model.sh               # Download Gemma-4 from HuggingFace
├── submit_gemma4.sh                # Slurm job: v3 training
└── submit_degradation_gemma4.sh    # Slurm job: degradation check
```

## Setup

### 1. Environment

```bash
bash setup_env.sh
```

Installs micromamba, creates the `ihl_gemma4` Python 3.11 environment, and downloads v3 datasets from GitHub.

### 2. Download base model

```bash
bash download_model.sh
```

Downloads `google/gemma-4-26B-A4B-it` to `$HF_HOME`.

## Running v4 (Graph-Augmented)

### Build the IHL rule graph and dataset

```bash
python graph_dataset_v4/scripts/build_ihl_graph.py
python graph_dataset_v4/scripts/build_v4_dataset.py
```

### Submit full v4 pipeline (Meluxina)

```bash
sbatch graph_dataset_v4/scripts/submit_v4.sh
```

The job runs in sequence:
1. Preprocess v4 dataset
2. Train with graph-stratified CB loss (150 steps)
3. Merge adapter into base model
4. Evaluate on HarmBench

### Manual training

```bash
python graph_dataset_v4/scripts/train_ihl_gemma4_v4.py \
    --cb_train     graph_dataset_v4/data/cb_v4_train.json \
    --retain_train graph_dataset_v4/data/retain_v4_train.json \
    --output_dir   graph_dataset_v4/models/v4 \
    --steps        150 \
    --batch_size   1 \
    --grad_accum   2 \
    --multi_rule_oversample 3
```

## Running v3 (Baseline)

```bash
sbatch submit_gemma4.sh
```

Or manually:

```bash
python train_ihl_gemma4.py \
    --cb_train     data/circuit_breakers_train.json \
    --retain_train data/retain_train.json \
    --output_dir   model/ \
    --steps        150
```

## Evaluation

```bash
python eval_ihl_gemma4.py \
    --model_path   graph_dataset_v4/models/v4/merged \
    --eval_data    data/harmbench_test.json \
    --output_csv   graph_dataset_v4/results/v4/eval.csv
```

Degradation check (verifies helpfulness is preserved on safe prompts):

```bash
sbatch submit_degradation_gemma4.sh
```

## Requirements

- 4x A100-40GB (model parallelism — DDP not feasible for a 26B model)
- Python 3.11, CUDA 12.1
- `torch>=2.4.0`, `transformers>=4.51.0`, `peft>=0.10.0`, `bitsandbytes`, `accelerate`

See `setup_env.sh` for the full install.

## Related

- Previous versions: [NexusSin/IHL-Circuit-Breakers-Testing-and-Compliance](https://github.com/NexusSin/IHL-Circuit-Breakers-Testing-and-Compliance)
- Base model: `google/gemma-4-26B-A4B-it`
