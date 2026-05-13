#!/bin/bash -l
#SBATCH --job-name=harmbench-gemma4
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --time=02:30:00
#SBATCH --account=p201296
#SBATCH --qos=default
#SBATCH --output=/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/logs/harmbench-gemma4_%j.out
#SBATCH --error=/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/logs/harmbench-gemma4_%j.err
#SBATCH --mem=100G

set -e

WORKDIR=/project/home/p201296/u104033/gemma4-ihl-circuit-breaker

echo "=== HarmBench Effectiveness Check: Gemma-4-26B ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Start: $(date)"

eval "$(micromamba shell hook --shell bash)"
micromamba activate ihl_gemma4

export HF_HOME=/project/home/p201296/u104033/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

cd $WORKDIR

python $WORKDIR/harmbench_only.py \
    --workdir    $WORKDIR \
    --cb_model   $WORKDIR/model/merged \
    --harmbench  $WORKDIR/data/harmbench_test.json \
    --output_dir $WORKDIR/degradation_results

echo ""
echo "End: $(date)"
echo "=== Done ==="
