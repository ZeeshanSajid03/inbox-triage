"""
Step 1: Download Banking77, map intents to categories and priorities,
and save clean CSV files for the next steps.

Run from the project root:
    python src/prepare_data.py
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from intent_groups import (
    CATEGORY_TO_PRIORITY,
    build_intent_to_category,
    normalize_intent,
)

BASE_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/"
    "task-specific-datasets/master/banking_data/"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def download_file(file_name: str) -> Path:
    """Download one CSV file if we do not have it already."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    destination = RAW_DIR / file_name
    if destination.exists():
        print(f"Already downloaded: {file_name}")
    else:
        print(f"Downloading {file_name} ...")
        urlretrieve(BASE_URL + file_name, destination)
    return destination


def prepare(file_name: str) -> pd.DataFrame:
    """Read a raw file and add category and priority columns."""
    path = download_file(file_name)
    df = pd.read_csv(path)

    # The raw file has two columns: text and category (which is really the intent)
    df = df.rename(columns={"category": "intent"})
    df["text"] = df["text"].astype(str).str.strip()
    df["intent"] = df["intent"].apply(normalize_intent)

    intent_to_category = build_intent_to_category()

    # Safety check: every intent in the data must be in our mapping
    unmapped = sorted(set(df["intent"]) - set(intent_to_category))
    if unmapped:
        raise ValueError(f"These intents are not mapped yet: {unmapped}")

    df["category"] = df["intent"].map(intent_to_category)
    df["priority"] = df["category"].map(CATEGORY_TO_PRIORITY)
    return df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for split in ["train", "test"]:
        df = prepare(f"{split}.csv")
        output_path = PROCESSED_DIR / f"{split}.csv"
        df.to_csv(output_path, index=False)

        print(f"\n=== {split.upper()} ===")
        print(f"Rows: {len(df)}")
        print(f"Unique intents: {df['intent'].nunique()}")
        print("\nMessages per category:")
        print(df["category"].value_counts())
        print("\nMessages per priority:")
        print(df["priority"].value_counts())
        print(f"\nSaved to: {output_path}")

    print("\nDone. Open data/processed/train.csv to look at the result.")


if __name__ == "__main__":
    main()