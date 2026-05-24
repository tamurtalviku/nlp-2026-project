#!/usr/bin/env python3
"""Create final-report tables and a compact qualitative error analysis.

This script is intentionally lightweight: it consumes the saved experiment outputs
from ``scripts/run_sentiment_experiment.py`` and writes small derived artifacts
used in the final report. It does not call external APIs.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


METHOD_LABELS = {
    "vader": "VADER",
    "zero_shot": "GPT-4.1-mini zero-shot",
    "few_shot": "GPT-4.1-mini 4-shot",
    "ten_shot": "GPT-4.1-mini 10-shot",
}
METHOD_ORDER = ["vader", "zero_shot", "few_shot", "ten_shot"]


def ordered_methods(metrics: pd.DataFrame, predictions: pd.DataFrame) -> list[str]:
    """Return report methods present in both metrics and prediction columns."""
    metric_methods = set(metrics["method"].tolist())
    known = [m for m in METHOD_ORDER if m in metric_methods and f"{m}_pred" in predictions.columns]
    extras = [
        m
        for m in metrics["method"].tolist()
        if m not in METHOD_ORDER and f"{m}_pred" in predictions.columns
    ]
    return known + extras


def detect_error_category(text: str, gold: str, pred: str) -> str:
    """Assign a coarse, report-friendly qualitative category."""
    lower = text.lower()
    contrast_markers = ["but", "however", "although", "despite", "unfortunately", "except"]
    mixed_markers = ["not bad", "good effort", "no problem", "wonderful", "great", "best", "terrible", "worst"]
    humor_markers = ["haha", "funny", "joke", "ironic", "silly", "comedy"]
    if gold == "negative" and pred == "positive" and any(m in lower for m in contrast_markers + mixed_markers):
        return "negative review with local positive wording / mixed sentiment"
    if any(m in lower for m in contrast_markers):
        return "contrast or late sentiment shift"
    if any(m in lower for m in humor_markers):
        return "humour/sarcasm or genre-specific wording"
    if len(text) > 2500:
        return "long review with dispersed evidence"
    if gold == "positive" and pred == "negative":
        return "positive review with criticism or unusual phrasing"
    return "ambiguous/context-dependent wording"


def pct(value: float) -> str:
    return f"{value * 100:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="reports/final_submission/derived")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(results_dir / "metrics.csv")
    predictions = pd.read_csv(results_dir / "predictions.csv")
    methods = ordered_methods(metrics, predictions)

    metrics = metrics.copy()
    metrics["display_method"] = metrics["method"].map(METHOD_LABELS).fillna(metrics["method"])
    metrics["errors"] = metrics["fp"] + metrics["fn"]
    metrics["accuracy_pct"] = metrics["accuracy"].map(pct)
    metrics["precision_macro_pct"] = metrics["precision_macro"].map(pct)
    metrics["recall_macro_pct"] = metrics["recall_macro"].map(pct)
    metrics["f1_macro_pct"] = metrics["f1_macro"].map(pct)
    metrics["confusion"] = metrics.apply(lambda r: f"{int(r.tn)}/{int(r.fp)}/{int(r.fn)}/{int(r.tp)}", axis=1)

    table_cols = [
        "display_method",
        "accuracy_pct",
        "precision_macro_pct",
        "recall_macro_pct",
        "f1_macro_pct",
        "confusion",
        "errors",
    ]
    metrics[table_cols].to_csv(out_dir / "final_metrics_table.csv", index=False)

    latex_rows = []
    for _, r in metrics.iterrows():
        latex_rows.append(
            f"{r.display_method} & {r.accuracy_pct} & {r.precision_macro_pct} & "
            f"{r.recall_macro_pct} & {r.f1_macro_pct} & {r.confusion} & {int(r.errors)} \\\\" 
        )
    (out_dir / "final_metrics_table_rows.tex").write_text("\n".join(latex_rows) + "\n", encoding="utf-8")

    error_rows = []
    for method in methods:
        pred_col = f"{method}_pred"
        errs = predictions[predictions[pred_col] != predictions["gold"]].copy()
        for idx, row in errs.iterrows():
            text = str(row["text"])
            pred = str(row[pred_col])
            error_rows.append(
                {
                    "index": int(idx),
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "gold": row["gold"],
                    "prediction": pred,
                    "category": detect_error_category(text, row["gold"], pred),
                    "review_excerpt": row["review_excerpt"],
                }
            )
    error_df = pd.DataFrame(error_rows)
    error_df.to_csv(out_dir / "qualitative_error_analysis.csv", index=False)

    category_summary = (
        error_df.groupby(["method_label", "category"]).size().reset_index(name="count")
        if not error_df.empty
        else pd.DataFrame(columns=["method_label", "category", "count"])
    )
    category_summary.to_csv(out_dir / "error_category_summary.csv", index=False)

    # Representative examples: take the first few errors for each available method,
    # kept short for the report.
    representative_indices = []
    for method in methods:
        method_errors = error_df[error_df["method"] == method]
        if not method_errors.empty:
            representative_indices.extend(method_errors.head(2).index.tolist())
    examples = error_df.loc[representative_indices].drop_duplicates(subset=["index", "gold", "prediction"]).head(5)
    examples.to_csv(out_dir / "report_error_examples.csv", index=False)

    summary = {
        "sample_size": int(len(predictions)),
        "gold_label_counts": predictions["gold"].value_counts().to_dict(),
        "methods": metrics[["method", "accuracy", "precision_macro", "recall_macro", "f1_macro", "tn", "fp", "fn", "tp", "errors"]].to_dict(orient="records"),
        "unparsed_outputs": {
            method: int((predictions[f"{method}_pred"] == "unparsed").sum())
            for method in methods
            if method != "vader"
            if f"{method}_pred" in predictions
        },
        "overlap_zero_few_error_indices": sorted(
            set(predictions.index[predictions["zero_shot_pred"] != predictions["gold"]]).intersection(
                set(predictions.index[predictions["few_shot_pred"] != predictions["gold"]])
            )
        ),
    }
    (out_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({"out_dir": str(out_dir), **summary}, indent=2))


if __name__ == "__main__":
    main()
