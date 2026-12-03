"""
Shared helpers used by every model (scikit-learn, TensorFlow, PyTorch).

Using one shared file means all models see exactly the same
train, validation and test data, so the comparison is fair.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from intent_groups import CATEGORY_TO_PRIORITY  # noqa: F401 (re-exported)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.15

# Fixed order, so label ids stay the same in every model
CATEGORIES = [
    "account_and_identity",
    "card_services",
    "fraud_and_security",
    "payments_and_charges",
    "top_ups",
    "transfers",
]


def load_splits():
    """
    Returns three DataFrames: train, validation, test.

    Validation is taken from the original training file.
    The test file is never used for training or tuning.
    """
    full_train = pd.read_csv(PROCESSED_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")

    train, validation = train_test_split(
        full_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=full_train["intent"],
    )

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )