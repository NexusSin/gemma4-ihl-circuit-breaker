#!/usr/bin/env python3
"""
Merge QLoRA adapter into the Gemma-4-26B-A4B-it base model.
Run after training completes.

Loads the base model onto CPU (not GPU) to avoid the ~52GB bfloat16 model
exceeding the 40GB A100 VRAM limit. Merge is done in RAM, then saved to disk.

Original location: ObsidianVault/WORK/Code/Local/IHL-Circuit-Breakers/Gemma4-Standalone/
Date: 2026-04-09
"""

import argparse
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_ID = "google/gemma-4-26B-A4B-it"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_path", required=True, help="Directory with saved LoRA adapter")
    parser.add_argument("--output_dir",   required=True, help="Where to save the merged model")
    args = parser.parse_args()

    print(f"Loading base model onto CPU: {MODEL_ID}")
    # Load in bfloat16 on CPU — 26B * 2 bytes ~52GB, fits in the 100GB RAM allocation.
    # CPU loading avoids OOM on the 40GB A100 during the merge operation.
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    print(f"Loading adapter from: {args.adapter_path}")
    # Do not pass torch_dtype to PeftModel.from_pretrained — it auto-matches the base model dtype.
    model = PeftModel.from_pretrained(base, args.adapter_path)

    print("Merging adapter into base model ...")
    merged = model.merge_and_unload()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to: {out}")
    merged.save_pretrained(out, safe_serialization=True)

    # Load tokenizer from base model ID to guarantee the complete vocabulary.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.save_pretrained(out)
    print("Done.")


if __name__ == "__main__":
    main()
