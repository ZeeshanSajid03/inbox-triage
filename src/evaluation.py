"""
Shared scoring code for the TensorFlow and PyTorch models.

The score definitions are the same as in train_sklearn.py,
so the three models can be compared fairly.
"""

import matplotlib

matplotlib.use("Agg")  # saves pictures to files, no popup window needed
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    recall_score,
)

from data_utils import CATEGORIES, CATEGORY_TO_PRIORITY


def compute_scores(df, predictions, name: str, seconds: float) -> dict:
    """
    df: DataFrame with 'category' and 'priority' columns
    predictions: list of predicted category names
    name: 'val' or 'test'
    seconds: time taken to predict the whole DataFrame
    """
    predictions = list(predictions)
    true_categories = df["category"].tolist()
    predicted_priorities = [CATEGORY_TO_PRIORITY[p] for p in predictions]

    fraud_recall = recall_score(
        true_categories,
        predictions,
        labels=["fraud_and_security"],
        average=None,
    )[0]

    return {
        f"{name}_accuracy": float(accuracy_score(true_categories, predictions)),
        f"{name}_macro_f1": float(
            f1_score(true_categories, predictions, average="macro")
        ),
        f"{name}_priority_accuracy": float(
            accuracy_score(df["priority"].tolist(), predicted_priorities)
        ),
        f"{name}_fraud_recall": float(fraud_recall),
        f"{name}_ms_per_message": float(seconds / len(df) * 1000),
    }


def save_confusion_matrix(true_labels, predicted_labels, title, output_path) -> None:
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
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)