from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "artifacts" / "figures"
ARTIFACTS = ROOT / "artifacts"


def save_eda(images: np.ndarray, target: np.ndarray) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
    for digit, ax in enumerate(axes.flat):
        index = int(np.flatnonzero(target == digit)[0])
        ax.imshow(images[index], cmap="gray_r", vmin=0, vmax=16)
        ax.set_title(f"Digit {digit}")
        ax.axis("off")
    fig.suptitle("One example of each handwritten digit class", y=0.98)
    fig.tight_layout()
    fig.savefig(FIGURES / "digit_examples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    classes, counts = np.unique(target, return_counts=True)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(classes, counts, color="#3264a8")
    ax.set(xlabel="Digit class", ylabel="Image count", title="Class frequency in sklearn digits")
    ax.set_xticks(classes)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "class_frequencies.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.hist(images.ravel(), bins=np.arange(-0.5, 17.5, 1), color="#4c9f70", edgecolor="white")
    ax.set(xlabel="Pixel intensity", ylabel="Number of pixels", title="Pixel-intensity distribution (valid range: 0-16)")
    ax.set_xticks(range(17))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "pixel_intensity_distribution.png", dpi=180)
    plt.close(fig)


def make_models() -> dict[str, Pipeline]:
    return {
        "Dummy (most frequent)": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
        "KNN (k=3)": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=3))]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=5000, solver="lbfgs", random_state=RANDOM_STATE)),
        ]),
    }


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    digits = load_digits()
    X, y, images = digits.data, digits.target, digits.images
    save_eda(images, y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, float | str]] = []
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in make_models().items():
        started = time.perf_counter()
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=None)
        elapsed = time.perf_counter() - started
        rows.append({"model": name, "cv_accuracy_mean": float(scores["test_score"].mean()),
                     "cv_accuracy_std": float(scores["test_score"].std()), "cv_runtime_seconds": elapsed})
        fitted[name] = pipeline.fit(X_train, y_train)
    rows.sort(key=lambda row: float(row["cv_accuracy_mean"]), reverse=True)
    winner = str(rows[0]["model"])
    final_model = fitted[winner]
    predictions = final_model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    }
    labels = np.arange(10)
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    disp = ConfusionMatrixDisplay(matrix, display_labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Held-out test confusion matrix: {winner}")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    mistakes = np.flatnonzero(predictions != y_test)
    fig, axes = plt.subplots(1, min(5, len(mistakes)), figsize=(10, 2.4))
    axes = np.atleast_1d(axes)
    for ax, test_index in zip(axes, mistakes[:5]):
        ax.imshow(X_test[test_index].reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
        ax.set_title(f"actual {y_test[test_index]}\npredicted {predictions[test_index]}")
        ax.axis("off")
    fig.suptitle("First five held-out misclassifications", y=1.04)
    fig.tight_layout()
    fig.savefig(FIGURES / "misclassified_examples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    joblib.dump(final_model, ARTIFACTS / "model.joblib")
    report = {
        "dataset": {"name": "sklearn.datasets.load_digits", "samples": int(len(y)), "feature_shape": [8, 8], "features": 64,
                    "classes": 10, "pixel_value_range": [int(X.min()), int(X.max())]},
        "split": {"train_samples": int(len(y_train)), "test_samples": int(len(y_test)), "test_size": 0.20, "stratified": True,
                  "random_state": RANDOM_STATE},
        "cross_validation": {"folds": 5, "stratified": True, "shuffle": True, "random_state": RANDOM_STATE, "results": rows},
        "selected_model": winner, "held_out_metrics": metrics, "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "misclassification_count": int(len(mistakes)),
        "environment": {"python": sys.version, "platform": platform.platform(), "scikit_learn": sklearn.__version__},
    }
    with (ARTIFACTS / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"selected_model": winner, "held_out_metrics": metrics, "artifact": str(ARTIFACTS / "model.joblib")}, indent=2))


if __name__ == "__main__":
    main()
