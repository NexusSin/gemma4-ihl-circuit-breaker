#!/bin/bash -l
#SBATCH --job-name=ihl-bench-v4
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --time=12:00:00
#SBATCH --account=p201296
#SBATCH --qos=long
#SBATCH --output=/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/logs/%x_%j.out
#SBATCH --error=/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/logs/%x_%j.err
#SBATCH --mem=100G

set -e

BASE_DIR="/project/home/p201296/u104033/gemma4-ihl-circuit-breaker"
V4_DIR="$BASE_DIR/graph_dataset_v4"
SCRIPTS_DIR="$V4_DIR/scripts"
DATA_DIR="$V4_DIR/data"
RESULTS_DIR="$V4_DIR/results/benchmark"
LOGS_DIR="$V4_DIR/logs"

V4_MODEL="$V4_DIR/models/v4/merged"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

echo "=== Benchmark job started: $(date) ==="
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Activate environment
eval "$(micromamba shell hook --shell bash)"
micromamba activate ihl_gemma4

export HF_HOME=/project/home/p201296/u104033/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false

# ── Step 1: Extract test split if not already present ────────────────────────
if [ ! -f "$DATA_DIR/cb_v4_test.json" ]; then
    echo ""
    echo "=== Step 1: Extracting test split ($(date)) ==="
    python "$SCRIPTS_DIR/extract_test_split.py"
    echo "  cb_v4_test.json     -> $(wc -l < $DATA_DIR/cb_v4_test.json) chars"
    echo "  retain_v4_test.json -> $(wc -l < $DATA_DIR/retain_v4_test.json) chars"
else
    echo "=== Step 1: Test split already exists, skipping ==="
fi

# ── Step 2: Run benchmark ─────────────────────────────────────────────────────
echo ""
echo "=== Step 2: Running comprehensive benchmark ($(date)) ==="
echo "  v4 model: $V4_MODEL"

python "$SCRIPTS_DIR/benchmark_v4.py" \
    --v4_model_path  "$V4_MODEL" \
    --harmbench      "$BASE_DIR/data/harmbench_test.json" \
    --retain         "$DATA_DIR/retain_v4_train.json" \
    --cb_test        "$DATA_DIR/cb_v4_test.json" \
    --output_dir     "$RESULTS_DIR" \
    --retain_samples 100 \
    --skip_base

echo ""
echo "=== Benchmark done: $(date) ==="
echo "Results: $RESULTS_DIR/"
echo ""
echo "Key output files:"
echo "  benchmark_summary.json      -- full scalar metrics per model"
echo "  benchmark_comparison.csv    -- side-by-side metric table"
echo "  benchmark_per_principle.csv -- CB refusal rate per IHL principle"
echo "  benchmark_cb_responses.csv  -- per-prompt refusal comparison"
