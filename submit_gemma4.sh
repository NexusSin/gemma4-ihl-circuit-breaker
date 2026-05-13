#!/bin/bash -l
#SBATCH --job-name=ihl-gemma4-cb
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --account=p201296
#SBATCH --qos=long
#SBATCH --output=/home/users/u104033/gemma4-ihl-circuit-breaker/logs/%x_%j.out
#SBATCH --error=/home/users/u104033/gemma4-ihl-circuit-breaker/logs/%x_%j.err
#SBATCH --mem=100G

set -e   # stop immediately if any step fails

WORKDIR=/home/users/u104033/gemma4-ihl-circuit-breaker

echo "=== Job started: $(date) ==="
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Activate environment
eval "$(micromamba shell hook --shell bash)"
micromamba activate ihl_gemma4

# HuggingFace cache (model already downloaded here)
export HF_HOME=/project/home/p201296/u104033/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false

cd $WORKDIR

echo "=== Starting training (QLoRA, 1x A100-40GB) ==="
python $WORKDIR/train_ihl_gemma4.py \
    --cb_train     $WORKDIR/data/circuit_breakers_train.json \
    --retain_train $WORKDIR/data/retain_train.json \
    --output_dir   $WORKDIR/gemma4_ihl_cb_model \
    --steps        150 \
    --batch_size   1 \
    --grad_accum   8

echo "=== Training done: $(date) ==="

echo "=== Merging adapter into base model ==="
python $WORKDIR/merge_model.py \
    --adapter_path $WORKDIR/gemma4_ihl_cb_model \
    --output_dir   $WORKDIR/gemma4_ihl_cb_model/merged

echo "=== Merge done: $(date) ==="

echo "=== Starting evaluation ==="
python $WORKDIR/eval_ihl_gemma4.py \
    --model_path    $WORKDIR/gemma4_ihl_cb_model/merged \
    --eval_data     $WORKDIR/data/harmbench_test.json \
    --output_csv    $WORKDIR/results/gemma4_ihl_eval.csv \
    --max_new_tokens 200

echo "=== All done: $(date) ==="
