"""Predict a digit from a JSON 8 x 8 matrix using the trained pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

PIXEL_MIN, PIXEL_MAX = 0.0, 16.0


def validate_matrix(payload: Any) -> np.ndarray:
    """Validate an 8 x 8 numeric matrix and return a 1 x 64 float array."""
    if not isinstance(payload, list) or len(payload) != 8:
        raise ValueError("Input must be a JSON list containing exactly 8 rows.")
    if any(not isinstance(row, list) or len(row) != 8 for row in payload):
        raise ValueError("Each input row must be a JSON list containing exactly 8 values.")
    try:
        matrix = np.asarray(payload, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All pixel values must be numeric.") from exc
    if not np.isfinite(matrix).all():
        raise ValueError("All pixel values must be finite numbers.")
    if ((matrix < PIXEL_MIN) | (matrix > PIXEL_MAX)).any():
        raise ValueError(f"Pixel values must be within [{PIXEL_MIN:g}, {PIXEL_MAX:g}].")
    return matrix.reshape(1, 64)


def predict(matrix: Any, model_path: str | Path = "artifacts/model.joblib") -> dict[str, Any]:
    """Return the predicted digit and class probabilities for a valid 8 x 8 matrix."""
    features = validate_matrix(matrix)
    pipeline = joblib.load(model_path)
    predicted = int(pipeline.predict(features)[0])
    probabilities = pipeline.predict_proba(features)[0]
    classes = pipeline.classes_
    return {
        "predicted_digit": predicted,
        "probabilities": {str(int(label)): round(float(prob), 8) for label, prob in zip(classes, probabilities)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify an 8 x 8 handwritten-digit pixel matrix.")
    parser.add_argument("input", type=Path, help="Path to a JSON file containing an 8 x 8 matrix.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"), help="Saved joblib pipeline path.")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8") as handle:
            result = predict(json.load(handle), args.model)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
