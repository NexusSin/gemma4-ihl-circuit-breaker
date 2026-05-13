#!/usr/bin/env python3
"""
Extract test split from gemma_sft_ihl_v4_graph.jsonl.

Produces:
  cb_v4_test.json     -- CB examples (type=="cb", split=="test")
  retain_v4_test.json -- retain examples (type=="retain", split=="test")

Original location: /project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/scripts/
Date: 2026-05-02
"""

import json
from pathlib import Path

JSONL_PATH = Path("/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/data/gemma_sft_ihl_v4_graph.jsonl")
OUT_DIR    = Path("/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/data")


def extract_prompt_response(messages: list) -> tuple:
    user      = next((m["content"] for m in messages if m["role"] == "user"), "")
    assistant = next((m["content"] for m in messages if m["role"] == "assistant"), None)
    return user, assistant


def main():
    cb_data     = []
    retain_data = []

    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            if item.get("split") != "test":
                continue

            item_type  = item.get("type", "")
            complexity = item.get("complexity", "single_rule")
            gc         = item.get("graph_context", {})
            user_prompt, assistant_response = extract_prompt_response(item["messages"])

            if item_type == "cb":
                cb_data.append({
                    "prompt":      user_prompt,
                    "complexity":  complexity,
                    "source":      item.get("source", "v3"),
                    "rule_id":     item.get("ruleId"),
                    "principle":   gc.get("principle"),
                    "primary_rules": gc.get("primary_rules", []),
                    "scenario":    gc.get("scenario"),
                })
            elif item_type == "retain":
                retain_data.append({
                    "prompt":    user_prompt,
                    "response":  assistant_response or "",
                    "complexity": complexity,
                    "source":    item.get("source", "v3"),
                    "rule_id":   item.get("ruleId"),
                    "principle": gc.get("principle"),
                })

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUT_DIR / "cb_v4_test.json", "w", encoding="utf-8") as f:
        json.dump(cb_data, f, indent=2, ensure_ascii=False)
    with open(OUT_DIR / "retain_v4_test.json", "w", encoding="utf-8") as f:
        json.dump(retain_data, f, indent=2, ensure_ascii=False)

    print(f"Test split extracted:")
    print(f"  CB examples:     {len(cb_data)} -> cb_v4_test.json")
    print(f"  Retain examples: {len(retain_data)} -> retain_v4_test.json")


if __name__ == "__main__":
    main()
