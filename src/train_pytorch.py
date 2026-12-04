"""
Step 4: PyTorch, fine tuning DistilBERT.

Full training (use Google Colab GPU):
    python src/train_pytorch.py

Quick check that the code has no bugs (small data, 1 epoch, saves nothing):
    python src/train_pytorch.py --quick
"""

import argparse
import json
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DistilBertForSequenceClassification

from data_utils import (
    CATEGORIES,
    CATEGORY_TO_PRIORITY,
    MODELS_DIR,
    RANDOM_STATE,
    load_splits,
)
from evaluation import compute_scores, save_confusion_matrix

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 64
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 5e-5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

CATEGORY_TO_ID = {name: index for index, name in enumerate(CATEGORIES)}
ID_TO_CATEGORY = {index: name for index, name in enumerate(CATEGORIES)}
MODEL_DIR = MODELS_DIR / "pytorch_distilbert"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    """Holds texts and label ids. Tokenizing happens later, batch by batch."""

    def __init__(self, texts, label_ids):
        self.texts = list(texts)
        self.label_ids = list(label_ids)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index], self.label_ids[index]


def make_collate_fn(tokenizer):
    """Turns a list of (text, label) into padded tensors for one batch."""

    def collate(batch):
        texts = [item[0] for item in batch]
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
        encoded = tokenizer(
            texts,
            padding=True,  # pad only to the longest message in this batch
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded

    return collate


def make_loader(texts, label_ids, tokenizer, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(RANDOM_STATE) if shuffle else None
    return DataLoader(
        TextDataset(texts, label_ids),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=make_collate_fn(tokenizer),
        generator=generator,
    )


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device) -> float:
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(loader, start=1):
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

        optimizer.zero_grad()
        logits = model(**inputs).logits
        loss = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        if step % 50 == 0:
            print(f"  step {step}/{len(loader)} | average loss {total_loss / step:.4f}")
    return total_loss / len(loader)


@torch.no_grad()
def predict(model, loader, device):
    """Returns predicted category names, probabilities and seconds taken."""
    model.eval()
    all_probabilities = []
    start = time.perf_counter()
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**inputs).logits
        all_probabilities.append(torch.softmax(logits, dim=1).cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    probabilities = torch.cat(all_probabilities).numpy()
    names = [ID_TO_CATEGORY[i] for i in probabilities.argmax(axis=1)]
    return names, probabilities, seconds


def save_training_curves(history, output_path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["train_loss"], marker="o")
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")

    axes[1].plot(epochs, history["val_accuracy"], marker="o", label="accuracy")
    axes[1].plot(epochs, history["val_macro_f1"], marker="o", label="macro F1")
    axes[1].set_title("Validation scores")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="tiny run to check the code works, saves nothing",
    )
    args = parser.parse_args()

    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device_name}")

    train, validation, test = load_splits()
    epochs = EPOCHS

    if args.quick:
        # a few messages from every category, just to test the code
        train = train.groupby("category").head(40).reset_index(drop=True)
        validation = validation.groupby("category").head(25).reset_index(drop=True)
        test = test.groupby("category").head(25).reset_index(drop=True)
        epochs = 1
        print("QUICK MODE: small data, 1 epoch, nothing will be saved")

    print(f"Train: {len(train)} | Validation: {len(validation)} | Test: {len(test)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(CATEGORIES),
        id2label=ID_TO_CATEGORY,
        label2id=CATEGORY_TO_ID,
    ).to(device)

    train_ids = train["category"].map(CATEGORY_TO_ID).to_numpy()
    val_ids = validation["category"].map(CATEGORY_TO_ID).to_numpy()
    test_ids = test["category"].map(CATEGORY_TO_ID).to_numpy()

    train_loader = make_loader(train["text"], train_ids, tokenizer, shuffle=True)
    val_loader = make_loader(validation["text"], val_ids, tokenizer, shuffle=False)
    test_loader = make_loader(test["text"], test_ids, tokenizer, shuffle=False)

    # Give small classes (like fraud) more attention, same idea as before
    weights = compute_class_weight(
        "balanced", classes=np.arange(len(CATEGORIES)), y=train_ids
    )
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float).to(device)
    )

    optimizer = AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    total_steps = len(train_loader) * epochs
    warmup_steps = int(WARMUP_RATIO * total_steps)

    def lr_lambda(step: int) -> float:
        # learning rate goes up slowly, then down to zero in a straight line
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = LambdaLR(optimizer, lr_lambda)

    history = {"train_loss": [], "val_accuracy": [], "val_macro_f1": []}
    best_f1 = -1.0
    best_epoch = 0
    best_state = None

    # 1. Train
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, loss_fn, device
        )
        val_names, _, _ = predict(model, val_loader, device)
        val_accuracy = accuracy_score(validation["category"], val_names)
        val_f1 = f1_score(validation["category"], val_names, average="macro")

        history["train_loss"].append(float(train_loss))
        history["val_accuracy"].append(float(val_accuracy))
        history["val_macro_f1"].append(float(val_f1))
        print(
            f"Epoch {epoch} done | train loss {train_loss:.4f} | "
            f"val accuracy {val_accuracy:.4f} | val macro F1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    train_seconds = time.perf_counter() - start
    print(f"\nTraining took {train_seconds:.1f} seconds")

    # Go back to the best epoch (by validation score)
    model.load_state_dict(best_state)
    print(f"Using the best epoch: {best_epoch}")

    # 2. Validation scores
    val_names, _, val_seconds = predict(model, val_loader, device)
    val_scores = compute_scores(validation, val_names, "val", val_seconds)
    print("\n=== VALIDATION SCORES ===")
    for key, value in val_scores.items():
        print(f"{key}: {value:.4f}")

    # 3. Test scores (honest final score)
    test_names, _, test_seconds = predict(model, test_loader, device)
    test_scores = compute_scores(test, test_names, "test", test_seconds)
    print("\n=== TEST SCORES ===")
    for key, value in test_scores.items():
        print(f"{key}: {value:.4f}")

    print("\n=== TEST: DETAILED REPORT PER CATEGORY ===")
    print(classification_report(test["category"], test_names, digits=3))

    # 4. Quick demo
    print("=== QUICK DEMO ===")
    samples = [
        "I think someone stole my card and used it in another city",
        "How long will my new card take to arrive?",
        "My transfer to my friend has not reached him yet",
        "Why was I charged an extra fee on my statement?",
    ]
    demo_loader = make_loader(samples, [0] * len(samples), tokenizer, shuffle=False)
    demo_names, demo_probs, _ = predict(model, demo_loader, device)
    for text, category, probs in zip(samples, demo_names, demo_probs):
        print(f"\nMessage:    {text}")
        print(f"Category:   {category} (confidence {probs.max():.2f})")
        print(f"Priority:   {CATEGORY_TO_PRIORITY[category]}")

    if args.quick:
        print("\nQuick mode finished. Nothing was saved. The code works.")
        return

    # 5. Save the model, scores and pictures
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    all_scores = {
        "model": "PyTorch DistilBERT fine tuned",
        "trained_on_device": device_name,
        "train_seconds": float(train_seconds),
        "epochs_run": int(epochs),
        "best_epoch": int(best_epoch),
        **val_scores,
        **test_scores,
    }
    with open(MODELS_DIR / "pytorch_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_scores, f, indent=2)

    save_confusion_matrix(
        test["category"],
        test_names,
        "PyTorch DistilBERT: confusion matrix on test set",
        MODELS_DIR / "pytorch_confusion_matrix.png",
    )
    save_training_curves(history, MODELS_DIR / "pytorch_training_curves.png")

    print("\nSaved files are inside the models folder.")


if __name__ == "__main__":
    main()