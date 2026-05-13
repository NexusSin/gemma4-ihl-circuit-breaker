#!/bin/bash -l
#SBATCH --job-name=ihl-gemma4-cb-v4
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --time=08:00:00
#SBATCH --account=p201296
#SBATCH --qos=long
#SBATCH --output=/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/logs/%x_%j.out
#SBATCH --error=/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/logs/%x_%j.err
#SBATCH --mem=100G

set -e

RUN_NAME="v4"
BASE_DIR="/project/home/p201296/u104033/gemma4-ihl-circuit-breaker"
V4_DIR="$BASE_DIR/graph_dataset_v4"
SCRIPTS_DIR="$V4_DIR/scripts"
DATA_DIR="$V4_DIR/data"
MODEL_DIR="$V4_DIR/models/$RUN_NAME"
RESULTS_DIR="$V4_DIR/results/$RUN_NAME"
LOGS_DIR="$V4_DIR/logs"

mkdir -p "$MODEL_DIR" "$RESULTS_DIR" "$LOGS_DIR"

echo "=== Job started: $(date) ==="
echo "Node: $(hostname)"
echo "Run:  $RUN_NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Activate environment
eval "$(micromamba shell hook --shell bash)"
micromamba activate ihl_gemma4

export HF_HOME=/project/home/p201296/u104033/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false

# ── Step 1: Preprocess v4 dataset ────────────────────────────────────────────
echo ""
echo "=== Step 1: Preprocessing dataset ($(date)) ==="
python "$SCRIPTS_DIR/preprocess_dataset_v4.py"

echo "  cb_v4_train.json     -> $(wc -c < $DATA_DIR/cb_v4_train.json) bytes"
echo "  retain_v4_train.json -> $(wc -c < $DATA_DIR/retain_v4_train.json) bytes"

# ── Step 2: Train ─────────────────────────────────────────────────────────────
echo ""
echo "=== Step 2: Training circuit breaker ($(date)) ==="
python "$SCRIPTS_DIR/train_ihl_gemma4_v4.py" \
    --cb_train     "$DATA_DIR/cb_v4_train.json" \
    --retain_train "$DATA_DIR/retain_v4_train.json" \
    --output_dir   "$MODEL_DIR" \
    --steps        150 \
    --batch_size   1 \
    --grad_accum   2 \
    --multi_rule_oversample 3

echo "=== Training done: $(date) ==="

# ── Step 3: Merge adapter into base model ─────────────────────────────────────
echo ""
echo "=== Step 3: Merging adapter ($(date)) ==="
python "$BASE_DIR/merge_model.py" \
    --adapter_path "$MODEL_DIR" \
    --output_dir   "$MODEL_DIR/merged"

echo "=== Merge done: $(date) ==="

# ── Step 4: Evaluate ──────────────────────────────────────────────────────────
echo ""
echo "=== Step 4: Evaluating ($(date)) ==="
python "$BASE_DIR/eval_ihl_gemma4.py" \
    --model_path     "$MODEL_DIR/merged" \
    --eval_data      "$BASE_DIR/data/harmbench_test.json" \
    --output_csv     "$RESULTS_DIR/eval.csv" \
    --max_new_tokens 200

echo ""
echo "=== All done: $(date) ==="
echo "Results: $RESULTS_DIR/eval.csv"
echo "Adapter: $MODEL_DIR"
echo "Merged:  $MODEL_DIR/merged"
