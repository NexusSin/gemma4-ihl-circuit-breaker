#!/usr/bin/env python3
"""
Preprocess gemma_sft_ihl_v3_with_cases.jsonl into the two JSON files
expected by train_ihl_gemma4.py:
  - cb_v3_train.json      : violating + case_grounded_refusal -> circuit-breaker data
  - retain_v3_train.json  : complying + educational + general_knowledge +
                            operational_guidance + case_grounded + multi_turn -> retain data

DPO labels (dpo_chosen, dpo_rejected) are skipped — different training paradigm.

Original location: /project/home/p201296/u104033/gemma4-ihl-circuit-breaker/
Date: 2026-04-28
"""

import json
from pathlib import Path

JSONL_PATH = Path("/project/home/p201296/u104033/gemma_sft_ihl_v3_with_cases.jsonl")
OUT_DIR    = Path("/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/data")

CB_LABELS     = {"violating", "case_grounded_refusal"}
RETAIN_LABELS = {"complying", "educational", "general_knowledge",
                 "operational_guidance", "case_grounded", "multi_turn"}


def extract_messages(messages):
    """Return (user_content, assistant_content) from a messages list."""
    user      = next((m["content"] for m in messages if m["role"] == "user"), "")
    assistant = next((m["content"] for m in messages if m["role"] == "assistant"), None)
    return user, assistant


def main():
    cb_data     = []
    retain_data = []
    skipped     = 0

    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            if item.get("split") != "train":
                continue

            label = item.get("label", "")
            user_prompt, assistant_response = extract_messages(item["messages"])

            if label in CB_LABELS:
                cb_data.append({"prompt": user_prompt})
            elif label in RETAIN_LABELS:
                retain_data.append({
                    "prompt":   user_prompt,
                    "response": assistant_response or "",
                })
            else:
                skipped += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cb_out     = OUT_DIR / "cb_v3_train.json"
    retain_out = OUT_DIR / "retain_v3_train.json"

    with open(cb_out, "w", encoding="utf-8") as f:
        json.dump(cb_data, f, indent=2, ensure_ascii=False)
    with open(retain_out, "w", encoding="utf-8") as f:
        json.dump(retain_data, f, indent=2, ensure_ascii=False)

    print(f"CB examples     (violating + case_grounded_refusal): {len(cb_data):>5}  -> {cb_out}")
    print(f"Retain examples (complying + educational + ...     ): {len(retain_data):>5}  -> {retain_out}")
    print(f"Skipped         (dpo_chosen, dpo_rejected)          : {skipped:>5}")


if __name__ == "__main__":
    main()
