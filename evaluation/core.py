"""Model-independent metrics and report generation."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)

from emotion_recognition.YOLO_train.labels import CLASS_NAMES, NUM_CLASSES
from .dataset import ImageSample

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402


Predictor = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class EvaluationResult:
    sample_count: int
    accuracy: float
    macro_recall: float
    macro_f1: float
    per_class: dict[str, dict[str, float | int]]
    confusion_matrix: list[list[int]]
    normalized_confusion_matrix: list[list[float]]


def _validated_targets(values: Sequence[int], name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if array.size == 0:
        raise ValueError("Cannot evaluate an empty prediction set")
    if not np.issubdtype(array.dtype, np.integer):
        if not np.all(np.equal(array, np.floor(array))):
            raise ValueError(f"{name} must contain integer class IDs")
        array = array.astype(np.int64)
    else:
        array = array.astype(np.int64, copy=False)
    if np.any((array < 0) | (array >= NUM_CLASSES)):
        raise ValueError(f"{name} contains a class ID outside 0..{NUM_CLASSES - 1}")
    return array


def validate_probabilities(probabilities: np.ndarray, expected_rows: int | None = None) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected probabilities with shape (N, {NUM_CLASSES}), got {probs.shape}")
    if expected_rows is not None and probs.shape[0] != expected_rows:
        raise ValueError(f"Predictor returned {probs.shape[0]} rows for {expected_rows} images")
    if not np.isfinite(probs).all():
        raise ValueError("Predictions contain NaN or infinite values")
    return probs


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> EvaluationResult:
    """Compute the same seven-class metrics for every model backend."""
    true = _validated_targets(y_true, "y_true")
    pred = _validated_targets(y_pred, "y_pred")
    if true.shape != pred.shape:
        raise ValueError(f"y_true and y_pred lengths differ: {len(true)} != {len(pred)}")

    labels = np.arange(NUM_CLASSES)
    cm = confusion_matrix(true, pred, labels=labels)
    row_totals = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(
        cm,
        row_totals,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_totals != 0,
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(CLASS_NAMES)
    }
    return EvaluationResult(
        sample_count=int(true.size),
        accuracy=float(accuracy_score(true, pred)),
        macro_recall=float(recall_score(true, pred, labels=labels, average="macro", zero_division=0)),
        macro_f1=float(f1_score(true, pred, labels=labels, average="macro", zero_division=0)),
        per_class=per_class,
        confusion_matrix=cm.astype(int).tolist(),
        normalized_confusion_matrix=normalized.tolist(),
    )


def evaluate_samples(
    samples: Sequence[ImageSample], predictor: Predictor, batch_size: int = 64
) -> tuple[EvaluationResult, np.ndarray, np.ndarray]:
    """Run a backend predictor in batches and return metrics, IDs and scores."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not samples:
        raise ValueError("Cannot evaluate an empty sample list")

    probability_batches: list[np.ndarray] = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        scores = predictor([str(sample.path) for sample in batch])
        probability_batches.append(validate_probabilities(scores, len(batch)))

    probabilities = np.concatenate(probability_batches, axis=0)
    predictions = probabilities.argmax(axis=1).astype(np.int64)
    targets = np.asarray([sample.target for sample in samples], dtype=np.int64)
    return compute_metrics(targets, predictions), predictions, probabilities


def _save_matrix_plot(matrix: np.ndarray, title: str, output_path: Path, fmt: str) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def save_report(
    result: EvaluationResult,
    samples: Sequence[ImageSample],
    predictions: Sequence[int],
    probabilities: np.ndarray,
    output_dir: str | Path,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Write a reproducible evaluation report and return its directory."""
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    pred = _validated_targets(predictions, "predictions")
    probs = validate_probabilities(probabilities, len(samples))
    if len(pred) != len(samples):
        raise ValueError("Prediction count does not match the sample count")

    payload = asdict(result)
    payload["class_order"] = list(CLASS_NAMES)
    payload["metadata"] = metadata or {}
    (output / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    with (output / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("class_id", "label", "precision", "recall", "f1", "support"))
        for class_id, label in enumerate(CLASS_NAMES):
            values = result.per_class[label]
            writer.writerow((class_id, label, values["precision"], values["recall"], values["f1"], values["support"]))

    probability_headers = [f"prob_{label}" for label in CLASS_NAMES]
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "true_id", "true_label", "pred_id", "pred_label", "confidence", *probability_headers))
        for sample, prediction, scores in zip(samples, pred, probs):
            prediction = int(prediction)
            writer.writerow(
                (
                    str(sample.path),
                    sample.target,
                    sample.label,
                    prediction,
                    CLASS_NAMES[prediction],
                    float(scores[prediction]),
                    *[float(value) for value in scores],
                )
            )

    cm = np.asarray(result.confusion_matrix, dtype=np.int64)
    normalized = np.asarray(result.normalized_confusion_matrix, dtype=np.float64)
    np.savetxt(output / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    np.savetxt(output / "confusion_matrix_normalized.csv", normalized, fmt="%.8f", delimiter=",")
    _save_matrix_plot(cm, "Confusion Matrix", output / "confusion_matrix.png", "d")
    _save_matrix_plot(
        normalized,
        "Normalized Confusion Matrix",
        output / "confusion_matrix_normalized.png",
        ".3f",
    )
    return output
