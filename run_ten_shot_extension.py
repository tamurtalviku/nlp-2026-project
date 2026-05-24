#!/usr/bin/env python3
"""Extend saved IMDb sentiment results with a balanced 10-shot prompt run.

This script avoids rerunning VADER/zero-shot/4-shot when a clean base run already
exists. It reads an existing predictions.csv, prompts the same model with ten
balanced examples (5 negative + 5 positive by default), checkpoints progress, and
writes a combined result directory with the original methods plus ``ten_shot``.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from run_sentiment_experiment import (
    compute_metrics,
    few_shot_examples,
    openrouter_label,
    save_outputs,
    shorten,
    build_prompt,
)

METHOD_ORDER = ["vader", "zero_shot", "few_shot", "ten_shot"]
VALID_LABELS = {"positive", "negative"}


def load_usage_jsonl(path: Path) -> dict[int, dict]:
    usages: dict[int, dict] = {}
    if not path.exists():
        return usages
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            usages[int(row["index"])] = row.get("usage", {})
    return usages


def append_usage_jsonl(path: Path, index: int, usage: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"index": int(index), "usage": usage}, ensure_ascii=False) + "\n")


def available_methods(predictions: pd.DataFrame) -> list[str]:
    return [method for method in METHOD_ORDER if f"{method}_pred" in predictions.columns]


def build_metrics(predictions: pd.DataFrame):
    gold = predictions["gold"].tolist()
    return [
        compute_metrics(method, gold, predictions[f"{method}_pred"].tolist())
        for method in available_methods(predictions)
    ]


def save_final(out_dir: Path, predictions: pd.DataFrame, base_config: dict, ten_usage_by_index: dict[int, dict], args) -> None:
    usage_summary = dict(base_config.get("usage_summary", {}))
    usage_summary["ten_shot"] = [ten_usage_by_index.get(i, {}) for i in range(len(predictions))]
    config = {
        **base_config,
        "ten_shot_added_by": "scripts/run_ten_shot_extension.py",
        "include_ten_shot": True,
        "ten_shot_examples_per_class": args.ten_shot_examples_per_class,
        "ten_shot_total_examples": args.ten_shot_examples_per_class * 2,
        "usage_summary": usage_summary,
    }
    save_outputs(out_dir, predictions, build_metrics(predictions), config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-results-dir", default="results_1000")
    parser.add_argument("--out-dir", default="results_1000_ten_shot_candidate")
    parser.add_argument("--openrouter-model", default="openai/gpt-4.1-mini")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ten-shot-examples-per-class", type=int, default=5)
    parser.add_argument("--max-review-chars", type=int, default=1_000_000)
    parser.add_argument("--max-example-chars", type=int, default=1_000_000)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional smoke-test cap; 0 means all rows.")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY before running the 10-shot OpenRouter extension.")

    from datasets import load_dataset

    base_dir = Path(args.base_results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    usage_path = out_dir / "ten_shot_usage.jsonl"

    if (out_dir / "predictions.csv").exists():
        predictions = pd.read_csv(out_dir / "predictions.csv")
    else:
        predictions = pd.read_csv(base_dir / "predictions.csv")
        predictions["ten_shot_pred"] = ""
        predictions["ten_shot_raw"] = ""

    base_metrics = json.loads((base_dir / "metrics.json").read_text(encoding="utf-8"))
    base_config = base_metrics.get("config", {})

    dataset = load_dataset("imdb")
    examples = few_shot_examples(
        dataset["train"], args.ten_shot_examples_per_class, args.seed, args.max_example_chars
    )

    ten_usage_by_index = load_usage_jsonl(usage_path)
    rows_to_run = []
    for idx, row in predictions.iterrows():
        pred = str(row.get("ten_shot_pred", ""))
        if pred not in VALID_LABELS:
            rows_to_run.append(idx)
    if args.max_rows:
        rows_to_run = rows_to_run[: args.max_rows]

    print(f"Rows needing 10-shot labels: {len(rows_to_run)} / {len(predictions)}")
    print(f"Prompt examples: {len(examples)} ({args.ten_shot_examples_per_class} per class)")

    for n, idx in enumerate(rows_to_run, start=1):
        text = str(predictions.at[idx, "text"])
        prompt = build_prompt(shorten(text, args.max_review_chars), examples)
        pred, raw, usage = openrouter_label(prompt, api_key, args.openrouter_model)
        predictions.at[idx, "ten_shot_pred"] = pred
        predictions.at[idx, "ten_shot_raw"] = raw
        ten_usage_by_index[int(idx)] = usage
        append_usage_jsonl(usage_path, int(idx), usage)

        if n % args.checkpoint_every == 0:
            predictions.to_csv(out_dir / "predictions.csv", index=False)
            done = predictions["ten_shot_pred"].isin(VALID_LABELS).sum()
            cost = sum(float(u.get("cost") or 0) for u in ten_usage_by_index.values())
            print(f"Checkpoint: {done}/{len(predictions)} labelled; ten_shot cost so far ${cost:.4f}")

    predictions.to_csv(out_dir / "predictions.csv", index=False)
    incomplete = len(predictions) - int(predictions["ten_shot_pred"].isin(VALID_LABELS).sum())
    if incomplete:
        print(f"Partial run saved; {incomplete} row(s) still missing ten_shot labels.")
        return

    save_final(out_dir, predictions, base_config, ten_usage_by_index, args)
    cost = sum(float(u.get("cost") or 0) for u in ten_usage_by_index.values())
    print(pd.DataFrame([asdict(m) for m in build_metrics(predictions)]).to_string(index=False))
    print(f"10-shot OpenRouter usage cost: ${cost:.4f}")
    print(f"Wrote combined results to {out_dir}")


if __name__ == "__main__":
    main()
