"""
Step 3: TensorFlow / Keras model (Embedding + Bidirectional LSTM).

Run from the project root:
    python src/train_keras.py
"""

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from data_utils import (
    CATEGORIES,
    CATEGORY_TO_PRIORITY,
    MODELS_DIR,
    RANDOM_STATE,
    load_splits,
)
from evaluation import compute_scores, save_confusion_matrix

MAX_WORDS = 10000       # size of the vocabulary
SEQUENCE_LENGTH = 40    # every message is cut or padded to 40 words
EMBEDDING_DIM = 64
LSTM_UNITS = 64
BATCH_SIZE = 64
MAX_EPOCHS = 30

CATEGORY_TO_ID = {name: index for index, name in enumerate(CATEGORIES)}


def make_text_dataset(texts, labels=None, batch_size=BATCH_SIZE, shuffle=False):
    """Wrap texts (and optional labels) in a tf.data pipeline."""
    if labels is None:
        dataset = tf.data.Dataset.from_tensor_slices(texts)
    else:
        dataset = tf.data.Dataset.from_tensor_slices((texts, labels))
        if shuffle:
            dataset = dataset.shuffle(len(texts), seed=RANDOM_STATE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(train_texts) -> keras.Model:
    """
    The text vectorizer is part of the model, so the saved model
    accepts raw text strings directly. This makes the API easy later.
    """
    vectorizer = layers.TextVectorization(
        max_tokens=MAX_WORDS,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
    )
    # The vocabulary is learned from the training texts only
    vectorizer.adapt(make_text_dataset(train_texts, batch_size=256))

    inputs = keras.Input(shape=(), dtype="string", name="text")
    x = vectorizer(inputs)
    x = layers.Embedding(
        input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, mask_zero=True
    )(x)
    x = layers.Bidirectional(layers.LSTM(LSTM_UNITS))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CATEGORIES), activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="keras_triage_model")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def predict_categories(model, texts):
    """Return predicted category names and the time taken in seconds."""
    dataset = make_text_dataset(texts, batch_size=256)
    start = time.perf_counter()
    probabilities = model.predict(dataset, verbose=0)
    seconds = time.perf_counter() - start
    names = [CATEGORIES[i] for i in np.argmax(probabilities, axis=1)]
    return names, seconds


def save_training_curves(history, output_path) -> None:
    """Draw loss and accuracy per epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(RANDOM_STATE)

    train, validation, test = load_splits()
    print(f"Train: {len(train)} | Validation: {len(validation)} | Test: {len(test)}")

    train_texts = train["text"].tolist()
    y_train = train["category"].map(CATEGORY_TO_ID).to_numpy()
    y_val = validation["category"].map(CATEGORY_TO_ID).to_numpy()

    # Give small classes (like fraud) more attention, same idea as in sklearn
    weights = compute_class_weight(
        "balanced", classes=np.arange(len(CATEGORIES)), y=y_train
    )
    class_weight = {i: float(w) for i, w in enumerate(weights)}

    model = build_model(train_texts)
    model.summary()

    train_ds = make_text_dataset(train_texts, y_train, shuffle=True)
    val_ds = make_text_dataset(validation["text"].tolist(), y_val)

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )

    # 1. Train
    start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=2,
    )
    train_seconds = time.perf_counter() - start
    epochs_run = len(history.history["loss"])
    print(f"\nTraining took {train_seconds:.1f} seconds ({epochs_run} epochs)")

    # Warm up once so the speed measurement is fair
    predict_categories(model, validation["text"].tolist()[:256])

    # 2. Validation scores
    val_pred, val_seconds = predict_categories(model, validation["text"].tolist())
    val_scores = compute_scores(validation, val_pred, "val", val_seconds)
    print("\n=== VALIDATION SCORES ===")
    for key, value in val_scores.items():
        print(f"{key}: {value:.4f}")

    # 3. Test scores (honest final score)
    test_pred, test_seconds = predict_categories(model, test["text"].tolist())
    test_scores = compute_scores(test, test_pred, "test", test_seconds)
    print("\n=== TEST SCORES ===")
    for key, value in test_scores.items():
        print(f"{key}: {value:.4f}")

    print("\n=== TEST: DETAILED REPORT PER CATEGORY ===")
    print(classification_report(test["category"], test_pred, digits=3))

    # 4. Save the model, scores and pictures
    model.save(MODELS_DIR / "keras_model.keras")

    all_scores = {
        "model": "TensorFlow Keras Embedding + BiLSTM",
        "train_seconds": float(train_seconds),
        "epochs_run": int(epochs_run),
        **val_scores,
        **test_scores,
    }
    with open(MODELS_DIR / "keras_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_scores, f, indent=2)

    save_confusion_matrix(
        test["category"],
        test_pred,
        "TensorFlow Keras: confusion matrix on test set",
        MODELS_DIR / "keras_confusion_matrix.png",
    )
    save_training_curves(history, MODELS_DIR / "keras_training_curves.png")

    # 5. Small live demo
    print("=== QUICK DEMO ===")
    samples = [
        "I think someone stole my card and used it in another city",
        "How long will my new card take to arrive?",
        "My transfer to my friend has not reached him yet",
        "Why was I charged an extra fee on my statement?",
    ]
    probabilities = model.predict(tf.constant(samples), verbose=0)
    for text, probs in zip(samples, probabilities):
        category = CATEGORIES[int(np.argmax(probs))]
        print(f"\nMessage:    {text}")
        print(f"Category:   {category} (confidence {probs.max():.2f})")
        print(f"Priority:   {CATEGORY_TO_PRIORITY[category]}")

    print("\nSaved files are inside the models folder.")


if __name__ == "__main__":
    main()