#!/bin/bash
# One-time setup for gemma4-ihl-circuit-breaker on Meluxina.
# Run from the login node ONCE before submitting any jobs.
#
# What this does:
#   1. Creates ~/gemma4-ihl-circuit-breaker/ with all subdirectories
#   2. Downloads the IHL datasets from GitHub
#   3. Installs micromamba + Python environment + all dependencies

WORKDIR="$HOME/gemma4-ihl-circuit-breaker"

echo "=== Step 1: Create project directories ==="
mkdir -p "$WORKDIR/data"
mkdir -p "$WORKDIR/logs"
mkdir -p "$WORKDIR/results"
mkdir -p "$WORKDIR/gemma4_ihl_cb_model"

echo "=== Step 2: Download IHL datasets ==="
BASE_URL="https://raw.githubusercontent.com/NexusSin/IHL-Circuit-Breakers-Testing-and-Compliance/main/data"

wget -O "$WORKDIR/data/circuit_breakers_train.json" "$BASE_URL/circuit_breakers_train.json"
wget -O "$WORKDIR/data/circuit_breakers_val.json"   "$BASE_URL/circuit_breakers_val.json"
wget -O "$WORKDIR/data/harmbench_test.json"         "$BASE_URL/harmbench_test.json"

echo "=== Step 3: Download retain dataset (Stanford Alpaca) ==="
wget -O "$WORKDIR/data/retain_train.json" "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"

echo "Datasets:"
ls -lh "$WORKDIR/data/"

echo "=== Step 4: Install micromamba ==="
if ! command -v micromamba &> /dev/null; then
    "${SHELL}" <(curl -L micro.mamba.pm/install.sh)
    source ~/.bashrc
fi
eval "$(micromamba shell hook --shell bash)"

echo "=== Step 5: Create Python 3.11 environment ==="
micromamba create -n ihl_gemma4 python=3.11 -c conda-forge -y
micromamba activate ihl_gemma4

echo "=== Step 6: Install PyTorch (CUDA 12.1 for A100) ==="
pip install "torch>=2.4.0" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "=== Step 7: Install training dependencies ==="
pip install \
    "transformers>=4.51.0" \
    "peft>=0.10.0" \
    "accelerate>=0.29.0" \
    datasets \
    safetensors \
    huggingface-hub \
    sentencepiece \
    bitsandbytes

echo "=== Step 8: Verify ==="
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import transformers; print('Transformers:', transformers.__version__)"
python -c "import bitsandbytes; print('BitsAndBytes:', bitsandbytes.__version__)"

echo ""
echo "=== Setup complete ==="
echo "Next: download the model with download_model.sh, then sbatch submit_gemma4.sh"
