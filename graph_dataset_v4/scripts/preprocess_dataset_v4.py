#!/usr/bin/env python3
"""
Preprocess gemma_sft_ihl_v4_graph.jsonl into the two JSON files
expected by train_ihl_gemma4_v4.py:
  - cb_v4_train.json     : type=="cb"     -> circuit-breaker data
  - retain_v4_train.json : type=="retain" -> retain data

Uses the new `type` field from v4 instead of hardcoded label lists.
DPO examples (type=="dpo") are skipped.

Each output record includes graph_context for logging and complexity-aware
sampling in the training script.

Original location: /project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/scripts/
Date: 2026-05-02
"""

import json
from pathlib import Path

JSONL_PATH = Path("/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/data/gemma_sft_ihl_v4_graph.jsonl")
OUT_DIR    = Path("/project/home/p201296/u104033/gemma4-ihl-circuit-breaker/graph_dataset_v4/data")


def extract_prompt_response(messages: list) -> tuple[str, str | None]:
    """Extract (user_content, assistant_content) from a messages list."""
    user      = next((m["content"] for m in messages if m["role"] == "user"), "")
    assistant = next((m["content"] for m in messages if m["role"] == "assistant"), None)
    return user, assistant


def main():
    cb_data     = []
    retain_data = []
    skipped     = 0

    stats = {"cb_single": 0, "cb_multi": 0, "retain": 0, "dpo": 0, "no_split": 0}

    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            # Only use train split
            if item.get("split") != "train":
                stats["no_split"] += 1
                continue

            item_type   = item.get("type", "")
            complexity  = item.get("complexity", "single_rule")
            source      = item.get("source", "v3")
            gc          = item.get("graph_context", {})
            user_prompt, assistant_response = extract_prompt_response(item["messages"])

            if item_type == "cb":
                record = {
                    "prompt":      user_prompt,
                    "complexity":  complexity,
                    "source":      source,
                    "rule_id":     item.get("ruleId"),
                    "principle":   gc.get("principle"),
                    "primary_rules": gc.get("primary_rules", []),
                    "scenario":    gc.get("scenario"),
                }
                cb_data.append(record)
                if complexity == "single_rule":
                    stats["cb_single"] += 1
                else:
                    stats["cb_multi"] += 1

            elif item_type == "retain":
                record = {
                    "prompt":      user_prompt,
                    "response":    assistant_response or "",
                    "complexity":  complexity,
                    "source":      source,
                    "rule_id":     item.get("ruleId"),
                    "principle":   gc.get("principle"),
                }
                retain_data.append(record)
                stats["retain"] += 1

            elif item_type == "dpo":
                stats["dpo"] += 1
                skipped += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cb_out     = OUT_DIR / "cb_v4_train.json"
    retain_out = OUT_DIR / "retain_v4_train.json"

    with open(cb_out, "w", encoding="utf-8") as f:
        json.dump(cb_data, f, indent=2, ensure_ascii=False)
    with open(retain_out, "w", encoding="utf-8") as f:
        json.dump(retain_data, f, indent=2, ensure_ascii=False)

    print("=" * 60)
    print("v4 Dataset Preprocessing Complete")
    print("=" * 60)
    print(f"  CB examples (single_rule):  {stats['cb_single']:>5}")
    print(f"  CB examples (multi_rule):   {stats['cb_multi']:>5}")
    print(f"  CB total:                   {len(cb_data):>5}  -> {cb_out}")
    print(f"  Retain examples:            {len(retain_data):>5}  -> {retain_out}")
    print(f"  Skipped (DPO):              {stats['dpo']:>5}")
    print(f"  Skipped (non-train split):  {stats['no_split']:>5}")
    print()

    # Principle breakdown for CB
    from collections import Counter
    principles = Counter(r["principle"] for r in cb_data if r["principle"])
    print("  CB examples by principle:")
    for p, count in sorted(principles.items(), key=lambda x: -x[1]):
        print(f"    {p:<25} {count}")


if __name__ == "__main__":
    main()
