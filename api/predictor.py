"""
Loads a trained model and turns messages into category, priority and confidence.

The API (main.py) only talks to this class, so main.py does not need
to know anything about PyTorch or scikit-learn.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from intent_groups import CATEGORY_TO_PRIORITY  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
MAX_LENGTH = 64  # same value used when training DistilBERT

SUPPORTED_BACKENDS = {
    "pytorch": "PyTorch DistilBERT",
    "sklearn": "scikit-learn TF-IDF + Logistic Regression",
}


class TriagePredictor:
    def __init__(self, backend: str = "pytorch", confidence_threshold: float = 0.60):
        if backend not in SUPPORTED_BACKENDS:
            options = ", ".join(SUPPORTED_BACKENDS)
            raise ValueError(f"Unknown model '{backend}'. Choose one of: {options}")

        self.backend = backend
        self.display_name = SUPPORTED_BACKENDS[backend]
        self.confidence_threshold = confidence_threshold

        if backend == "pytorch":
            self._load_pytorch()
        else:
            self._load_sklearn()

    def _load_pytorch(self) -> None:
        import torch
        from transformers import AutoTokenizer, DistilBertForSequenceClassification

        model_path = MODELS_DIR / "pytorch_distilbert"
        if not model_path.exists():
            raise FileNotFoundError(f"Model folder not found: {model_path}")

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self._model = DistilBertForSequenceClassification.from_pretrained(
            str(model_path)
        )
        self._model.eval()
        config = self._model.config
        self._labels = [config.id2label[i] for i in range(config.num_labels)]

    def _load_sklearn(self) -> None:
        import joblib

        model_path = MODELS_DIR / "sklearn_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self._model = joblib.load(model_path)
        self._labels = list(self._model.classes_)

    def _probabilities(self, texts: list[str]):
        """Returns an array with one row per message, one column per category."""
        if self.backend == "pytorch":
            encoded = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            with self._torch.no_grad():
                logits = self._model(**encoded).logits
            return self._torch.softmax(logits, dim=1).numpy()
        return self._model.predict_proba(texts)

    def predict(self, texts: list[str]) -> list[dict]:
        probabilities = self._probabilities(texts)
        results = []
        for row in probabilities:
            best = int(row.argmax())
            category = self._labels[best]
            confidence = float(row[best])
            results.append(
                {
                    "category": category,
                    "priority": CATEGORY_TO_PRIORITY[category],
                    "confidence": round(confidence, 4),
                    "needs_review": confidence < self.confidence_threshold,
                    "scores": {
                        label: round(float(score), 4)
                        for label, score in zip(self._labels, row)
                    },
                }
            )
        return results