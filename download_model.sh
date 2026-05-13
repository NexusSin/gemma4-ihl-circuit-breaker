#!/bin/bash
# Download Gemma-4-26B-A4B-it to project home cache.
# Run from login node after setup_env.sh completes.
# Model is ~52GB — takes ~1-2 minutes on Meluxina.

eval "$(micromamba shell hook --shell bash)"
micromamba activate ihl_gemma4

export HF_HOME=/project/home/p201296/u104033/hf_cache
mkdir -p $HF_HOME

echo "Downloading google/gemma-4-26B-A4B-it to $HF_HOME ..."
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='google/gemma-4-26B-A4B-it',
    cache_dir='/project/home/p201296/u104033/hf_cache'
)
print('Download complete.')
"
