#!/usr/bin/env python3
"""Run preliminary IMDb sentiment experiments for Project Milestone II."""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


LABEL_NAMES = {0: "negative", 1: "positive"}
HTML_TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def progress(iterable, desc: str):
    """Use tqdm when available, but keep lightweight tests importable without it."""
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=desc)


@dataclass
class MethodMetrics:
    method: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    tn: int
    fp: int
    fn: int
    tp: int


def clean_review(text: str) -> str:
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def shorten(text: str, max_chars: int) -> str:
    text = clean_review(text)
    if len(text) <= max_chars:
        return text
    shortened = text[:max_chars].rsplit(" ", 1)[0]
    return shortened + " ..."


def balanced_sample(split, sample_size: int, seed: int) -> pd.DataFrame:
    if sample_size % 2 != 0:
        raise ValueError("--sample-size must be even so the subset can be balanced.")

    rng = random.Random(seed)
    rows_by_label: dict[int, list[dict]] = {0: [], 1: []}
    for row in split:
        rows_by_label[int(row["label"])].append(row)

    per_label = sample_size // 2
    sampled = []
    for label, rows in rows_by_label.items():
        chosen = rng.sample(rows, per_label)
        for row in chosen:
            sampled.append(
                {
                    "text": clean_review(row["text"]),
                    "label": int(label),
                    "gold": LABEL_NAMES[int(label)],
                }
            )

    rng.shuffle(sampled)
    return pd.DataFrame(sampled)


def few_shot_examples(train_split, examples_per_class: int, seed: int, max_chars: int) -> list[tuple[str, str]]:
    rng = random.Random(seed + 17)
    by_label: dict[int, list[dict]] = {0: [], 1: []}
    for row in train_split:
        by_label[int(row["label"])].append(row)

    examples: list[tuple[str, str]] = []
    for label in [0, 1]:
        for row in rng.sample(by_label[label], examples_per_class):
            examples.append((shorten(row["text"], max_chars), LABEL_NAMES[label]))
    rng.shuffle(examples)
    return examples


def vader_predictions(texts: Iterable[str]) -> list[str]:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    preds = []
    for text in texts:
        compound = analyzer.polarity_scores(text)["compound"]
        preds.append("positive" if compound >= 0 else "negative")
    return preds


def build_prompt(review: str, examples: list[tuple[str, str]] | None = None) -> str:
    instruction = (
        "Classify the sentiment of this IMDb movie review. "
        "Answer with exactly one word: positive or negative."
    )
    if not examples:
        return f"{instruction}\nReview: {review}\nSentiment:"

    example_block = "\n\n".join(
        f"Review: {example_text}\nSentiment: {label}" for example_text, label in examples
    )
    return (
        f"{instruction}\n\nExamples:\n{example_block}\n\n"
        f"Review: {review}\nSentiment:"
    )


def parse_label(raw_output: str) -> str:
    normalized = raw_output.strip().lower()
    if re.search(r"\bpositive\b", normalized):
        return "positive"
    if re.search(r"\bnegative\b", normalized):
        return "negative"
    return "unparsed"


def llm_prompt_predictions(
    texts: Iterable[str],
    model_name: str,
    examples: list[tuple[str, str]] | None,
    max_review_chars: int,
    max_input_tokens: int,
) -> tuple[list[str], list[str]]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()

    predictions: list[str] = []
    raw_outputs: list[str] = []
    for text in progress(list(texts), desc=f"Prompting {model_name}"):
        prompt = build_prompt(shorten(text, max_review_chars), examples)
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=max_input_tokens,
            truncation=True,
        )
        with torch.inference_mode():
            output_ids = model.generate(
                **encoded,
                max_new_tokens=4,
                do_sample=False,
                num_beams=1,
            )
        raw = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        raw_outputs.append(raw)
        predictions.append(parse_label(raw))
    return predictions, raw_outputs


def openrouter_label(
    prompt: str,
    api_key: str,
    model_name: str,
    max_retries: int = 4,
    timeout: int = 60,
) -> tuple[str, str, dict]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 16,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://local.invalid/nlp-p",
        "X-OpenRouter-Title": "IMDb Sentiment Milestone II",
    }

    for attempt in range(max_retries):
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
            raw = result["choices"][0]["message"]["content"]
            return parse_label(raw), raw, result.get("usage", {})
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt == max_retries - 1:
                raise RuntimeError(f"OpenRouter request failed ({exc.code}): {body}") from exc
        except urllib.error.URLError as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"OpenRouter request failed: {exc}") from exc
        time.sleep(2**attempt)

    raise RuntimeError("OpenRouter request failed after retries")


def openrouter_prompt_predictions(
    texts: Iterable[str],
    model_name: str,
    examples: list[tuple[str, str]] | None,
    max_review_chars: int,
) -> tuple[list[str], list[str], list[dict]]:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY to run with --llm-backend openrouter.")

    predictions: list[str] = []
    raw_outputs: list[str] = []
    usages: list[dict] = []
    for text in progress(list(texts), desc=f"Prompting {model_name} via OpenRouter"):
        prompt = build_prompt(shorten(text, max_review_chars), examples)
        pred, raw, usage = openrouter_label(prompt, api_key, model_name)
        predictions.append(pred)
        raw_outputs.append(raw)
        usages.append(usage)
    return predictions, raw_outputs, usages


def compute_metrics(method: str, gold: list[str], pred: list[str]) -> MethodMetrics:
    cleaned_pred = [p if p in {"positive", "negative"} else "negative" for p in pred]
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold,
        cleaned_pred,
        labels=["negative", "positive"],
        average="macro",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(
        gold,
        cleaned_pred,
        labels=["negative", "positive"],
    ).ravel()
    return MethodMetrics(
        method=method,
        accuracy=accuracy_score(gold, cleaned_pred),
        precision_macro=precision,
        recall_macro=recall,
        f1_macro=f1,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def save_outputs(
    out_dir: Path,
    predictions: pd.DataFrame,
    metrics: list[MethodMetrics],
    config: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame([asdict(m) for m in metrics]).to_csv(out_dir / "metrics.csv", index=False)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": config,
                "metrics": [asdict(m) for m in metrics],
            },
            f,
            indent=2,
        )

    error_cols = ["gold", "review_excerpt"]
    for method in [m.method for m in metrics]:
        method_errors = predictions[predictions[f"{method}_pred"] != predictions["gold"]]
        cols = error_cols + [f"{method}_pred"]
        if f"{method}_raw" in predictions:
            cols.append(f"{method}_raw")
        method_errors[cols].head(20).to_csv(out_dir / f"errors_{method}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-backend", choices=["local", "openrouter"], default="local")
    parser.add_argument("--model-name", default="google/flan-t5-small")
    parser.add_argument("--openrouter-model", default="openai/gpt-4.1-mini")
    parser.add_argument("--examples-per-class", type=int, default=2)
    parser.add_argument(
        "--include-ten-shot",
        action="store_true",
        help="Also run a balanced 10-example prompt condition (5 negative + 5 positive examples).",
    )
    parser.add_argument("--ten-shot-examples-per-class", type=int, default=5)
    parser.add_argument("--max-review-chars", type=int, default=1_000_000)
    parser.add_argument("--max-example-chars", type=int, default=1_000_000)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    from datasets import load_dataset

    dataset = load_dataset("imdb")
    sample_df = balanced_sample(dataset["test"], args.sample_size, args.seed)
    examples = few_shot_examples(
        dataset["train"], args.examples_per_class, args.seed, args.max_example_chars
    )

    predictions = sample_df.copy()
    predictions["review_excerpt"] = predictions["text"].map(lambda text: shorten(text, 240))
    metrics: list[MethodMetrics] = []

    predictions["vader_pred"] = vader_predictions(predictions["text"])
    metrics.append(compute_metrics("vader", predictions["gold"].tolist(), predictions["vader_pred"].tolist()))

    usage_summary = {}
    selected_model_name = args.model_name
    if args.llm_backend == "openrouter":
        selected_model_name = args.openrouter_model

    if not args.skip_llm:
        if args.llm_backend == "openrouter":
            zero_pred, zero_raw, zero_usage = openrouter_prompt_predictions(
                predictions["text"],
                selected_model_name,
                examples=None,
                max_review_chars=args.max_review_chars,
            )
            usage_summary["zero_shot"] = zero_usage
        else:
            zero_pred, zero_raw = llm_prompt_predictions(
                predictions["text"],
                selected_model_name,
                examples=None,
                max_review_chars=args.max_review_chars,
                max_input_tokens=args.max_input_tokens,
            )
        predictions["zero_shot_pred"] = zero_pred
        predictions["zero_shot_raw"] = zero_raw
        metrics.append(compute_metrics("zero_shot", predictions["gold"].tolist(), zero_pred))

        if args.llm_backend == "openrouter":
            few_pred, few_raw, few_usage = openrouter_prompt_predictions(
                predictions["text"],
                selected_model_name,
                examples=examples,
                max_review_chars=args.max_review_chars,
            )
            usage_summary["few_shot"] = few_usage
        else:
            few_pred, few_raw = llm_prompt_predictions(
                predictions["text"],
                selected_model_name,
                examples=examples,
                max_review_chars=args.max_review_chars,
                max_input_tokens=args.max_input_tokens,
            )
        predictions["few_shot_pred"] = few_pred
        predictions["few_shot_raw"] = few_raw
        metrics.append(compute_metrics("few_shot", predictions["gold"].tolist(), few_pred))

        if args.include_ten_shot:
            ten_shot_examples = few_shot_examples(
                dataset["train"], args.ten_shot_examples_per_class, args.seed, args.max_example_chars
            )
            if args.llm_backend == "openrouter":
                ten_pred, ten_raw, ten_usage = openrouter_prompt_predictions(
                    predictions["text"],
                    selected_model_name,
                    examples=ten_shot_examples,
                    max_review_chars=args.max_review_chars,
                )
                usage_summary["ten_shot"] = ten_usage
            else:
                ten_pred, ten_raw = llm_prompt_predictions(
                    predictions["text"],
                    selected_model_name,
                    examples=ten_shot_examples,
                    max_review_chars=args.max_review_chars,
                    max_input_tokens=args.max_input_tokens,
                )
            predictions["ten_shot_pred"] = ten_pred
            predictions["ten_shot_raw"] = ten_raw
            metrics.append(compute_metrics("ten_shot", predictions["gold"].tolist(), ten_pred))

    config = {
        "dataset": "IMDb Large Movie Review Dataset via Hugging Face datasets",
        "sample_size": args.sample_size,
        "balanced_labels": True,
        "seed": args.seed,
        "llm_backend": args.llm_backend,
        "model_name": selected_model_name,
        "examples_per_class": args.examples_per_class,
        "include_ten_shot": args.include_ten_shot,
        "ten_shot_examples_per_class": args.ten_shot_examples_per_class,
        "llm_decoding": (
            "temperature 0 via OpenRouter chat completions"
            if args.llm_backend == "openrouter"
            else "greedy deterministic generation (do_sample=False, num_beams=1)"
        ),
        "max_review_chars": args.max_review_chars,
        "max_input_tokens": args.max_input_tokens,
        "usage_summary": usage_summary,
    }
    save_outputs(Path(args.out_dir), predictions, metrics, config)

    print(pd.DataFrame([asdict(m) for m in metrics]).to_string(index=False))


if __name__ == "__main__":
    main()
