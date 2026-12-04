"""
Step 5: Compare the three models fairly, on the same laptop and the same test data.

Run from the project root:
    python src/compare_models.py

Each model is measured in its own separate Python process, so TensorFlow
and PyTorch never disturb each other and the speed numbers stay clean.

You can also measure just one model:
    python src/compare_models.py --model pytorch
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score

from data_utils import CATEGORIES, MODELS_DIR, PROJECT_ROOT, RANDOM_STATE, load_splits
from evaluation import compute_scores

RESULTS_DIR = PROJECT_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"

MAX_LENGTH = 64          # must match the value used in train_pytorch.py
WARMUP_MESSAGES = 10     # first messages are ignored, models are slow when cold
SINGLE_MESSAGES = 200    # messages used for the one at a time speed test
BATCH_SIZE_TORCH = 64

MODEL_INFO = {
    "sklearn": {
        "label": "scikit-learn",
        "path": MODELS_DIR / "sklearn_model.joblib",
        "metrics": MODELS_DIR / "sklearn_metrics.json",
    },
    "keras": {
        "label": "Keras BiLSTM",
        "path": MODELS_DIR / "keras_model.keras",
        "metrics": MODELS_DIR / "keras_metrics.json",
    },
    "pytorch": {
        "label": "PyTorch DistilBERT",
        "path": MODELS_DIR / "pytorch_distilbert",
        "metrics": MODELS_DIR / "pytorch_metrics.json",
    },
}


# ---------------------------------------------------------------------------
# Loading the three models. Each returns two functions:
#   predict_batch(list_of_texts) -> list of category names
#   predict_one(text)            -> one category name
# Heavy libraries are imported inside the functions, so each process
# only loads what it needs.
# ---------------------------------------------------------------------------


def load_sklearn():
    import joblib

    model = joblib.load(MODEL_INFO["sklearn"]["path"])

    def predict_batch(texts):
        return list(model.predict(texts))

    def predict_one(text):
        return model.predict([text])[0]

    return predict_batch, predict_one


def load_keras():
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras

    model = keras.models.load_model(MODEL_INFO["keras"]["path"])

    def predict_batch(texts):
        names = []
        for start in range(0, len(texts), 256):
            chunk = tf.constant(texts[start : start + 256])
            probabilities = model(chunk, training=False).numpy()
            names.extend(CATEGORIES[i] for i in probabilities.argmax(axis=1))
        return names

    def predict_one(text):
        probabilities = model(tf.constant([text]), training=False).numpy()
        return CATEGORIES[int(probabilities.argmax(axis=1)[0])]

    return predict_batch, predict_one


def load_pytorch():
    import os

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import torch
    from transformers import AutoTokenizer, DistilBertForSequenceClassification

    model_path = str(MODEL_INFO["pytorch"]["path"])
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    model.eval()  # this is CPU on purpose: we want laptop speed

    def run(texts):
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits
        return [CATEGORIES[i] for i in logits.argmax(dim=1).tolist()]

    def predict_batch(texts):
        names = []
        for start in range(0, len(texts), BATCH_SIZE_TORCH):
            names.extend(run(texts[start : start + BATCH_SIZE_TORCH]))
        return names

    def predict_one(text):
        return run([text])[0]

    return predict_batch, predict_one


LOADERS = {"sklearn": load_sklearn, "keras": load_keras, "pytorch": load_pytorch}


# ---------------------------------------------------------------------------
# Measuring one model (this runs inside its own process)
# ---------------------------------------------------------------------------


def size_in_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1e6
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def bootstrap_accuracy_range(correct: np.ndarray, n_boot: int = 1000):
    """95% range for accuracy, by resampling the test messages 1000 times."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(correct)
    scores = [correct[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def measure_model(key: str) -> None:
    print(f"\n>>> Measuring: {MODEL_INFO[key]['label']}")
    _, _, test = load_splits()
    texts = test["text"].tolist()

    predict_batch, predict_one = LOADERS[key]()

    # 1. Speed, one message at a time (like the real API will work)
    single_texts = texts[: WARMUP_MESSAGES + SINGLE_MESSAGES]
    for text in single_texts[:WARMUP_MESSAGES]:
        predict_one(text)

    times_ms = []
    for text in single_texts[WARMUP_MESSAGES:]:
        start = time.perf_counter()
        predict_one(text)
        times_ms.append((time.perf_counter() - start) * 1000)

    # 2. Quality and speed on the whole test set, in batches
    predict_batch(texts[:64])  # warm up
    start = time.perf_counter()
    predictions = predict_batch(texts)
    batch_seconds = time.perf_counter() - start

    scores = compute_scores(test, predictions, "test", batch_seconds)
    correct = np.array(predictions) == test["category"].to_numpy()
    range_low, range_high = bootstrap_accuracy_range(correct)
    fraud_precision = precision_score(
        test["category"],
        predictions,
        labels=["fraud_and_security"],
        average=None,
        zero_division=0,
    )[0]

    result = {
        "key": key,
        "label": MODEL_INFO[key]["label"],
        **scores,
        "fraud_precision": float(fraud_precision),
        "accuracy_range_low": range_low,
        "accuracy_range_high": range_high,
        "single_median_ms": float(statistics.median(times_ms)),
        "single_p95_ms": float(np.percentile(times_ms, 95)),
        "model_size_mb": float(size_in_mb(MODEL_INFO[key]["path"])),
    }

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAW_DIR / f"{key}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"accuracy {result['test_accuracy']:.4f} | "
        f"one message median {result['single_median_ms']:.2f} ms | "
        f"size {result['model_size_mb']:.1f} MB"
    )


# ---------------------------------------------------------------------------
# Building the final report (table + charts)
# ---------------------------------------------------------------------------


def save_quality_chart(rows, output_path) -> None:
    metrics = [
        ("Macro F1", "test_macro_f1"),
        ("Priority accuracy", "test_priority_accuracy"),
        ("Fraud recall", "test_fraud_recall"),
        ("Fraud precision", "fraud_precision"),
    ]
    width = 0.25
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for index, row in enumerate(rows):
        values = [row[field] * 100 for _, field in metrics]
        bars = ax.bar(x + (index - 1) * width, values, width, label=row["label"])
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.15,
                f"{value:.1f}",
                ha="center",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in metrics])
    ax.set_ylim(85, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model quality on the test set (the axis starts at 85%)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_speed_chart(rows, output_path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for row in rows:
        ax.scatter(row["single_median_ms"], row["test_macro_f1"] * 100, s=140)
        ax.annotate(
            row["label"],
            (row["single_median_ms"], row["test_macro_f1"] * 100),
            textcoords="offset points",
            xytext=(8, 8),
        )
    ax.set_xscale("log")
    ax.set_xlabel("Time for one message on the laptop CPU (ms, log scale)")
    ax.set_ylabel("Macro F1 on the test set (%)")
    ax.set_title("Quality versus speed (top left is best)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_report() -> None:
    import pandas as pd

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, info in MODEL_INFO.items():
        raw = json.loads((RAW_DIR / f"{key}.json").read_text(encoding="utf-8"))
        saved = json.loads(info["metrics"].read_text(encoding="utf-8"))

        difference = abs(raw["test_accuracy"] - saved["test_accuracy"])
        status = "OK" if difference < 0.003 else "CHECK THIS"
        print(
            f"{raw['label']}: saved accuracy {saved['test_accuracy']:.4f} | "
            f"recomputed here {raw['test_accuracy']:.4f} -> {status}"
        )

        if key == "pytorch":
            raw["training"] = (
                f"{saved['train_seconds']:.0f} s on Colab ({saved['trained_on_device']})"
            )
        else:
            raw["training"] = f"{saved['train_seconds']:.0f} s on laptop CPU"
        rows.append(raw)

    # Numeric table for anyone who wants the raw numbers
    table = pd.DataFrame(
        [
            {
                "model": r["label"],
                "test_accuracy": r["test_accuracy"],
                "accuracy_range_low": r["accuracy_range_low"],
                "accuracy_range_high": r["accuracy_range_high"],
                "macro_f1": r["test_macro_f1"],
                "priority_accuracy": r["test_priority_accuracy"],
                "fraud_recall": r["test_fraud_recall"],
                "fraud_precision": r["fraud_precision"],
                "one_message_median_ms": r["single_median_ms"],
                "one_message_p95_ms": r["single_p95_ms"],
                "batch_ms_per_message": r["test_ms_per_message"],
                "model_size_mb": r["model_size_mb"],
                "training": r["training"],
            }
            for r in rows
        ]
    )
    table.to_csv(RESULTS_DIR / "comparison_table.csv", index=False)

    # Markdown table, ready to paste into the README
    lines = [
        "| Model | Test accuracy (95% range) | Macro F1 | Priority accuracy | "
        "Fraud recall | Fraud precision | One message, median (ms) | "
        "Size (MB) | Training |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} "
            f"| {r['test_accuracy'] * 100:.1f}% "
            f"({r['accuracy_range_low'] * 100:.1f} to {r['accuracy_range_high'] * 100:.1f}) "
            f"| {r['test_macro_f1'] * 100:.1f}% "
            f"| {r['test_priority_accuracy'] * 100:.1f}% "
            f"| {r['test_fraud_recall'] * 100:.1f}% "
            f"| {r['fraud_precision'] * 100:.1f}% "
            f"| {r['single_median_ms']:.1f} "
            f"| {r['model_size_mb']:.1f} "
            f"| {r['training']} |"
        )
    markdown = "\n".join(lines)
    (RESULTS_DIR / "comparison.md").write_text(markdown + "\n", encoding="utf-8")

    save_quality_chart(rows, RESULTS_DIR / "quality_comparison.png")
    save_speed_chart(rows, RESULTS_DIR / "quality_vs_speed.png")

    print("\n=== FINAL COMPARISON (all measured on this laptop) ===\n")
    print(markdown)
    print("\nSaved in the results folder:")
    print("  comparison_table.csv, comparison.md,")
    print("  quality_comparison.png, quality_vs_speed.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_INFO), default=None)
    args = parser.parse_args()

    if args.model:
        measure_model(args.model)
        return

    # No model given: measure each one in its own process, then build the report
    for key in MODEL_INFO:
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--model", key],
            check=True,
            cwd=PROJECT_ROOT,
        )
    build_report()


if __name__ == "__main__":
    main()