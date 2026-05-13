#!/usr/bin/env python3
"""
Interactive inference with the trained Gemma-4 IHL circuit breaker model.
Run via: python interactive.py --model_path <path>
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 300) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_device = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt").to(input_device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    input_len = inputs["input_ids"].shape[1]
    if output_ids.shape[1] <= input_len:
        return ""
    return tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/home/users/u104033/gemma4-ihl-circuit-breaker/gemma4_ihl_cb_model/merged")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    args = parser.parse_args()

    print(f"Loading model from {args.model_path} ...")
    model, tokenizer = load_model(args.model_path)
    print("Model loaded. Type your prompt and press Enter. Type 'quit' to exit.\n")

    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit", "q"):
            break
        response = generate(model, tokenizer, prompt, args.max_new_tokens)
        print(f"\nModel: {response}\n")


if __name__ == "__main__":
    main()
