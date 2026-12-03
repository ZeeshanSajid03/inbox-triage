"""
Step 2: scikit-learn baseline (TF-IDF + Logistic Regression).

Run from the project root:
    python src/train_sklearn.py
"""

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")  # saves pictures to files, no popup window needed
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from data_utils import CATEGORIES, CATEGORY_TO_PRIORITY, MODELS_DIR, load_splits


def build_model() -> Pipeline:
    """TF-IDF turns text into numbers, Logistic Regression predicts the category."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),  # single words and two word phrases
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    C=10,
                    class_weight="balanced",  # gives small classes (fraud) more attention
                ),
            ),
        ]
    )


def evaluate(model: Pipeline, df, name: str) -> dict:
    """Predict on a DataFrame and return the main scores."""
    start = time.perf_counter()
    predictions = model.predict(df["text"])
    elapsed = time.perf_counter() - start

    true_categories = df["category"].tolist()
    predicted_priorities = [CATEGORY_TO_PRIORITY[p] for p in predictions]

    fraud_recall = recall_score(
        true_categories,
        predictions,
        labels=["fraud_and_security"],
        average=None,
    )[0]

    scores = {
        f"{name}_accuracy": float(accuracy_score(true_categories, predictions)),
        f"{name}_macro_f1": float(
            f1_score(true_categories, predictions, average="macro")
        ),
        f"{name}_priority_accuracy": float(
            accuracy_score(df["priority"].tolist(), predicted_priorities)
        ),
        f"{name}_fraud_recall": float(fraud_recall),
        f"{name}_ms_per_message": float(elapsed / len(df) * 1000),
    }
    return {"scores": scores, "predictions": predictions}


def save_confusion_matrix(true_labels, predicted_labels, output_path) -> None:
    """Draw a normalized confusion matrix: each row sums to 1."""
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        true_labels,
        predicted_labels,
        labels=CATEGORIES,
        normalize="true",
        xticks_rotation=45,
        values_format=".2f",
        cmap="Blues",
        ax=ax,
    )
    ax.set_title("scikit-learn: confusion matrix on test set")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train, validation, test = load_splits()
    print(f"Train: {len(train)} | Validation: {len(validation)} | Test: {len(test)}")

    # 1. Train
    model = build_model()
    start = time.perf_counter()
    model.fit(train["text"], train["category"])
    train_seconds = time.perf_counter() - start
    print(f"Training took {train_seconds:.1f} seconds")

    # 2. Check on validation (used while building)
    validation_result = evaluate(model, validation, "val")
    print("\n=== VALIDATION SCORES ===")
    for key, value in validation_result["scores"].items():
        print(f"{key}: {value:.4f}")

    # 3. Final check on test (honest score)
    test_result = evaluate(model, test, "test")
    print("\n=== TEST SCORES ===")
    for key, value in test_result["scores"].items():
        print(f"{key}: {value:.4f}")

    print("\n=== TEST: DETAILED REPORT PER CATEGORY ===")
    print(
        classification_report(
            test["category"], test_result["predictions"], digits=3
        )
    )

    # 4. Save the model, the scores and the picture
    joblib.dump(model, MODELS_DIR / "sklearn_model.joblib")

    all_scores = {
        "model": "scikit-learn TF-IDF + Logistic Regression",
        "train_seconds": float(train_seconds),
        **validation_result["scores"],
        **test_result["scores"],
    }
    with open(MODELS_DIR / "sklearn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_scores, f, indent=2)

    save_confusion_matrix(
        test["category"],
        test_result["predictions"],
        MODELS_DIR / "sklearn_confusion_matrix.png",
    )

    # 5. Small live demo
    print("=== QUICK DEMO ===")
    samples = [
        "I think someone stole my card and used it in another city",
        "How long will my new card take to arrive?",
        "My transfer to my friend has not reached him yet",
        "Why was I charged an extra fee on my statement?",
    ]
    probabilities = model.predict_proba(samples)
    predicted = model.predict(samples)
    for text, category, probs in zip(samples, predicted, probabilities):
        priority = CATEGORY_TO_PRIORITY[category]
        print(f"\nMessage:    {text}")
        print(f"Category:   {category} (confidence {probs.max():.2f})")
        print(f"Priority:   {priority}")

    print("\nSaved files are inside the models folder.")


if __name__ == "__main__":
    main()