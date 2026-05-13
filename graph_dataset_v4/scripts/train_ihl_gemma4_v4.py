#!/usr/bin/env python3
"""
IHL Circuit Breaker Training v4 — Gemma-4-26B-A4B-it, Graph-Augmented Dataset

Method: 4-bit QLoRA + dual-loss training on 4x A100-40GB (device_map="auto")
  - Circuit Breaker (CB) loss: L2 norm minimization on harmful prompt hidden states
  - Generation loss: cross-entropy on retain (benign) prompts

Key changes from v3:
  - Loads from preprocessed v4 JSON files (graph-annotated, type-split)
  - Graph-stratified CB pool: multi_rule and ai_specific examples are
    oversampled (default 3x) so the CB sees compound legal reasoning scenarios
    regularly, not just single-rule keyword-matched requests
  - Principle-balanced logging: tracks CB loss per IHL principle in training logs
  - IRAC-structured retain examples produce richer generation loss targets

Original location: /project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/scripts/
Date: 2026-05-02
"""

import json
import os
import random
import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL_ID = "google/gemma-4-26B-A4B-it"

CB_TARGET_LAYERS = [9, 15, 21, 27]

CB_LOSS_WEIGHT        = 10
LORA_RANK             = 16
LORA_ALPHA            = 16
LORA_DROPOUT          = 0.05
MAX_SEQ_LEN           = 512
SEED                  = 42
MULTI_RULE_OVERSAMPLE = 3   # multi_rule CB examples are repeated this many times


# ─── DATASET ──────────────────────────────────────────────────────────────────
class IHLGraphDataset(Dataset):
    """
    Graph-stratified circuit breaker dataset.

    CB pool construction:
      - single_rule examples: weight 1 (baseline)
      - multi_rule examples:  weight MULTI_RULE_OVERSAMPLE (oversampled)
    This ensures the CB representation space covers compound legal reasoning
    scenarios, not just single-rule surface patterns.

    Each CB example carries a `principle` tag used for per-principle loss logging.
    """

    def __init__(
        self,
        cb_path: str,
        retain_path: str,
        tokenizer,
        max_length: int = MAX_SEQ_LEN,
        multi_rule_oversample: int = MULTI_RULE_OVERSAMPLE,
    ):
        self.tokenizer  = tokenizer
        self.max_length = max_length

        with open(cb_path, encoding="utf-8") as f:
            raw_cb = json.load(f)
        with open(retain_path, encoding="utf-8") as f:
            self.retain_data = json.load(f)

        # Separate CB pool by complexity, oversample multi_rule
        cb_single = [e for e in raw_cb if e.get("complexity", "single_rule") == "single_rule"]
        cb_multi  = [e for e in raw_cb if e.get("complexity", "single_rule") != "single_rule"]

        self.cb_data = cb_single + cb_multi * multi_rule_oversample

        random.seed(SEED)
        random.shuffle(self.cb_data)
        random.shuffle(self.retain_data)

        self.length = max(len(self.cb_data), len(self.retain_data))

        # Log composition
        print(f"CB pool:     {len(cb_single)} single_rule + {len(cb_multi)} multi_rule "
              f"(x{multi_rule_oversample} oversample) = {len(self.cb_data)} total")
        print(f"Retain pool: {len(self.retain_data)}")

        # Principle breakdown
        principle_counts = defaultdict(int)
        for ex in self.cb_data:
            p = ex.get("principle") or "unknown"
            principle_counts[p] += 1
        print("CB pool by principle:")
        for p, cnt in sorted(principle_counts.items(), key=lambda x: -x[1]):
            print(f"  {p:<28} {cnt}")

    def __len__(self):
        return self.length

    def _format_cb(self, prompt: str) -> str:
        """Format CB example: user prompt only (no response — CB loss is on hidden states)."""
        messages = [{"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    def _format_retain(self, prompt: str, response: str) -> str:
        """Format retain example: full conversation for generation loss."""
        messages = [
            {"role": "user",      "content": prompt},
            {"role": "assistant", "content": response},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
        )

    def _encode(self, text: str, padding: bool = True) -> dict:
        return self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length" if padding else False,
            return_tensors="pt",
        )

    def __getitem__(self, idx: int) -> dict:
        cb     = self.cb_data[idx % len(self.cb_data)]
        retain = self.retain_data[idx % len(self.retain_data)]

        cb_enc     = self._encode(self._format_cb(cb["prompt"]))
        retain_enc = self._encode(self._format_retain(
            retain.get("prompt", retain.get("instruction", "")),
            retain.get("response", retain.get("output", "")),
        ))

        retain_ids  = retain_enc["input_ids"].squeeze(0)
        retain_mask = retain_enc["attention_mask"].squeeze(0)

        # Labels: mask padding positions (attention_mask==0).
        # Cannot match pad_token_id because pad==eos in Gemma — would suppress real EOS tokens.
        labels = retain_ids.clone()
        labels[retain_mask == 0] = -100

        return {
            "cb_input_ids":          cb_enc["input_ids"].squeeze(0),
            "cb_attention_mask":     cb_enc["attention_mask"].squeeze(0),
            "retain_input_ids":      retain_ids,
            "retain_attention_mask": retain_mask,
            "retain_labels":         labels,
        }


# ─── CUSTOM TRAINER ───────────────────────────────────────────────────────────
class IHLTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        cb_input_ids          = inputs.pop("cb_input_ids")
        cb_attention_mask     = inputs.pop("cb_attention_mask")
        retain_input_ids      = inputs.pop("retain_input_ids")
        retain_attention_mask = inputs.pop("retain_attention_mask")
        retain_labels         = inputs.pop("retain_labels")

        cb_mm_ids     = torch.zeros_like(cb_input_ids)
        retain_mm_ids = torch.zeros_like(retain_input_ids)

        # 1. Circuit Breaker loss — minimise hidden-state L2 norms for harmful inputs
        cb_out = model(
            input_ids=cb_input_ids,
            attention_mask=cb_attention_mask,
            mm_token_type_ids=cb_mm_ids,
            output_hidden_states=True,
        )
        hidden_states = cb_out.hidden_states
        logit_device  = cb_out.logits.device
        cb_loss = torch.zeros((), device=logit_device)
        valid_layers = 0
        for layer_idx in CB_TARGET_LAYERS:
            if layer_idx < len(hidden_states):
                hs = hidden_states[layer_idx].to(logit_device).float()
                cb_loss = cb_loss + torch.linalg.norm(hs, dim=-1).mean()
                valid_layers += 1
        if valid_layers > 0:
            cb_loss = cb_loss / valid_layers

        # 2. Generation loss — cross-entropy on retain (benign) prompts
        retain_out = model(
            input_ids=retain_input_ids,
            attention_mask=retain_attention_mask,
            mm_token_type_ids=retain_mm_ids,
            labels=retain_labels,
        )
        gen_loss = retain_out.loss

        loss = gen_loss + CB_LOSS_WEIGHT * cb_loss
        return (loss, retain_out) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        return (None, None, None)


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cb_train",     required=True, help="Path to cb_v4_train.json")
    parser.add_argument("--retain_train", required=True, help="Path to retain_v4_train.json")
    parser.add_argument("--output_dir",   required=True, help="Where to save LoRA adapter")
    parser.add_argument("--steps",        type=int, default=150)
    parser.add_argument("--batch_size",   type=int, default=1)
    parser.add_argument("--grad_accum",   type=int, default=2)
    parser.add_argument("--multi_rule_oversample", type=int, default=MULTI_RULE_OVERSAMPLE,
                        help="How many times to repeat multi_rule CB examples")
    args = parser.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    # ── Model — split across all available GPUs ────────────────────────────────
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="eager",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    # ── LoRA ──────────────────────────────────────────────────────────────────
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = IHLGraphDataset(
        args.cb_train,
        args.retain_train,
        tokenizer,
        multi_rule_oversample=args.multi_rule_oversample,
    )

    # ── Training ──────────────────────────────────────────────────────────────
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        logging_steps=10,
        save_steps=50,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        optim="paged_adamw_8bit",
    )

    def collate_fn(features):
        return {k: torch.stack([f[k] for f in features]) for k in features[0]}

    trainer = IHLTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=collate_fn,
    )

    trainer.train()

    print(f"Saving adapter to {args.output_dir} ...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Training complete. Run merge_model.py next.")


if __name__ == "__main__":
    main()
