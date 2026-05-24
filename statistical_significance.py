#!/usr/bin/env python3
"""Compute uncertainty intervals and paired significance tests for saved sentiment results."""

from __future__ import annotations

import argparse
import json
import math
import random
from math import comb
from pathlib import Path

import pandas as pd

LABELS = ["negative", "positive"]
METHOD_ORDER = ["vader", "zero_shot", "few_shot", "ten_shot"]
COMPARISON_ORDER = [
    ("zero_shot", "vader"),
    ("few_shot", "vader"),
    ("ten_shot", "vader"),
    ("few_shot", "zero_shot"),
    ("ten_shot", "zero_shot"),
    ("ten_shot", "few_shot"),
]


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion by default."""
    phat = correct / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return center - half, center + half


def exact_mcnemar_p(b_count: int, c_count: int) -> float:
    """Two-sided exact McNemar/binomial test on discordant paired predictions."""
    discordant = b_count + c_count
    if discordant == 0:
        return 1.0
    smaller = min(b_count, c_count)
    tail = sum(comb(discordant, i) * (0.5 ** discordant) for i in range(smaller + 1))
    return min(1.0, 2 * tail)


def macro_f1(gold: list[str], pred: list[str]) -> float:
    scores = []
    for label in LABELS:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


def method_metrics(frame: pd.DataFrame, method: str) -> tuple[float, float]:
    gold = frame["gold"].tolist()
    pred = frame[f"{method}_pred"].tolist()
    accuracy = sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)
    return accuracy, macro_f1(gold, pred)


def percentile_interval(values: list[float], lower: float = 0.025, upper: float = 0.975) -> tuple[float, float]:
    sorted_values = sorted(values)
    low_index = int(lower * len(sorted_values))
    high_index = int(upper * len(sorted_values)) - 1
    return sorted_values[low_index], sorted_values[high_index]


def bootstrap(frame: pd.DataFrame, methods: list[str], comparisons: list[tuple[str, str]], iterations: int, seed: int):
    rng = random.Random(seed)
    total = len(frame)
    indices = list(range(total))
    method_boot = {method: {"accuracy": [], "macro_f1": []} for method in methods}
    comparison_boot = {comparison: {"accuracy_diff": [], "macro_f1_diff": []} for comparison in comparisons}

    for _ in range(iterations):
        sample = frame.iloc[[rng.choice(indices) for _ in range(total)]]
        values = {method: method_metrics(sample, method) for method in methods}
        for method, (accuracy, f1) in values.items():
            method_boot[method]["accuracy"].append(accuracy)
            method_boot[method]["macro_f1"].append(f1)
        for left, right in comparisons:
            comparison_boot[(left, right)]["accuracy_diff"].append(values[left][0] - values[right][0])
            comparison_boot[(left, right)]["macro_f1_diff"].append(values[left][1] - values[right][1])
    return method_boot, comparison_boot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results", help="Directory containing predictions.csv")
    parser.add_argument("--out-dir", default="reports/final_submission/derived", help="Directory for JSON/CSV outputs")
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(results_dir / "predictions.csv")
    methods = [method for method in METHOD_ORDER if f"{method}_pred" in predictions.columns]
    comparison_specs = [(left, right) for left, right in COMPARISON_ORDER if left in methods and right in methods]
    total = len(predictions)
    method_boot, comparison_boot = bootstrap(predictions, methods, comparison_specs, args.bootstrap_iterations, args.seed)

    metrics = []
    for method in methods:
        accuracy, f1 = method_metrics(predictions, method)
        correct = int(round(accuracy * total))
        acc_wilson = wilson_interval(correct, total)
        f1_boot = percentile_interval(method_boot[method]["macro_f1"])
        metrics.append(
            {
                "method": method,
                "correct": correct,
                "errors": total - correct,
                "accuracy": accuracy,
                "accuracy_wilson_95_ci": list(acc_wilson),
                "macro_f1": f1,
                "macro_f1_bootstrap_95_ci": list(f1_boot),
            }
        )

    comparisons = []
    gold = predictions["gold"].tolist()
    for left, right in comparison_specs:
        left_pred = predictions[f"{left}_pred"].tolist()
        right_pred = predictions[f"{right}_pred"].tolist()
        left_ok = [g == p for g, p in zip(gold, left_pred)]
        right_ok = [g == p for g, p in zip(gold, right_pred)]
        left_correct_right_wrong = sum(1 for l_ok, r_ok in zip(left_ok, right_ok) if l_ok and not r_ok)
        left_wrong_right_correct = sum(1 for l_ok, r_ok in zip(left_ok, right_ok) if (not l_ok) and r_ok)
        left_accuracy, left_f1 = method_metrics(predictions, left)
        right_accuracy, right_f1 = method_metrics(predictions, right)
        comparisons.append(
            {
                "comparison": f"{left}_vs_{right}",
                "accuracy_difference": left_accuracy - right_accuracy,
                "macro_f1_difference": left_f1 - right_f1,
                "accuracy_diff_bootstrap_95_ci": list(percentile_interval(comparison_boot[(left, right)]["accuracy_diff"])),
                "macro_f1_diff_bootstrap_95_ci": list(percentile_interval(comparison_boot[(left, right)]["macro_f1_diff"])),
                "mcnemar_exact_p": exact_mcnemar_p(left_correct_right_wrong, left_wrong_right_correct),
                "discordant_counts": {
                    f"{left}_correct_{right}_wrong": left_correct_right_wrong,
                    f"{left}_wrong_{right}_correct": left_wrong_right_correct,
                },
            }
        )

    output = {
        "sample_size": total,
        "label_counts": predictions["gold"].value_counts().to_dict(),
        "bootstrap_iterations": args.bootstrap_iterations,
        "bootstrap_seed": args.seed,
        "metrics": metrics,
        "paired_comparisons": comparisons,
    }
    (out_dir / "statistical_significance.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    rows = []
    for item in metrics:
        rows.append(
            {
                "kind": "metric",
                "name": item["method"],
                "estimate_pct": item["accuracy"] * 100,
                "ci_low_pct": item["accuracy_wilson_95_ci"][0] * 100,
                "ci_high_pct": item["accuracy_wilson_95_ci"][1] * 100,
                "p_value": "",
                "notes": "Accuracy Wilson 95% CI",
            }
        )
    for item in comparisons:
        rows.append(
            {
                "kind": "comparison",
                "name": item["comparison"],
                "estimate_pct": item["accuracy_difference"] * 100,
                "ci_low_pct": item["accuracy_diff_bootstrap_95_ci"][0] * 100,
                "ci_high_pct": item["accuracy_diff_bootstrap_95_ci"][1] * 100,
                "p_value": item["mcnemar_exact_p"],
                "notes": "Paired accuracy difference bootstrap 95% CI; exact McNemar p-value",
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "statistical_significance_summary.csv", index=False)

    for row in rows:
        p_value = row["p_value"]
        p_text = "" if p_value == "" else f", p={p_value:.3g}"
        print(
            f"{row['kind']} {row['name']}: {row['estimate_pct']:.1f}% "
            f"[{row['ci_low_pct']:.1f}, {row['ci_high_pct']:.1f}]{p_text} -- {row['notes']}"
        )


if __name__ == "__main__":
    main()
