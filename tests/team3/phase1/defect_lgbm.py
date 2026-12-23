#!/usr/bin/env python3
"""LightGBM defect classifier and SHAP explanations for Team 3 mock windows."""

import json
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap


FEATURE_COLUMNS = [
    "current_mean",
    "current_std",
    "current_min",
    "current_max",
    "current_rms",
    "voltage_mean",
    "voltage_std",
    "voltage_min",
    "voltage_max",
    "gap_width_mm",
    "temperature_c",
    "wire_feed_speed_mpm",
    "linear_velocity_mms",
    "tracking_error_mm",
]

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = REPOSITORY_ROOT / "data/mock/team3_welding_windows.jsonl"
DEFAULT_SAMPLE_PATH = REPOSITORY_ROOT / "data/mock/team3_cell_state_sample.json"


def extract_features(window: dict) -> dict[str, float]:
    """Extract the fourteen model inputs from a flat mock welding window."""
    current = np.asarray(window["current_samples_a"], dtype=float)
    voltage = np.asarray(window["voltage_samples_v"], dtype=float)

    return {
        "current_mean": float(np.mean(current)),
        "current_std": float(np.std(current)),
        "current_min": float(np.min(current)),
        "current_max": float(np.max(current)),
        "current_rms": float(np.sqrt(np.mean(np.square(current)))),
        "voltage_mean": float(np.mean(voltage)),
        "voltage_std": float(np.std(voltage)),
        "voltage_min": float(np.min(voltage)),
        "voltage_max": float(np.max(voltage)),
        "gap_width_mm": float(window["gap_width_mm"]),
        "temperature_c": float(window["temperature_c"]),
        "wire_feed_speed_mpm": float(window["wire_feed_speed_mpm"]),
        "linear_velocity_mms": float(window["linear_velocity_mms"]),
        "tracking_error_mm": float(window["tracking_error_mm"]),
    }


def load_jsonl_dataset(
    jsonl_path: str | Path = DEFAULT_DATASET_PATH,
) -> tuple[pd.DataFrame, list[str]]:
    """Load labeled mock windows as a feature frame and label list."""
    rows: list[dict[str, float]] = []
    labels: list[str] = []
    with Path(jsonl_path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if "label" not in record:
                raise ValueError(f"Missing label on JSONL line {line_number}")
            rows.append(extract_features(record))
            labels.append(str(record["label"]))

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS), labels


class DefectClassifier:
    """Trained multiclass LightGBM model with per-prediction SHAP attribution."""

    def __init__(
        self,
        features: pd.DataFrame,
        labels: Sequence[str],
    ) -> None:
        self.classes = sorted(set(str(label) for label in labels))
        if not self.classes:
            raise ValueError("At least one training label is required")
        if len(features) != len(labels):
            raise ValueError("Feature and label counts must match")

        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(self.classes),
            n_estimators=100,
            n_jobs=1,
            random_state=42,
            verbosity=-1,
        )
        self.model.fit(features, list(labels))
        self.classes = [str(label) for label in self.model.classes_]
        self.explainer = shap.TreeExplainer(self.model)
        self.feature_names = list(features.columns)

    def _predicted_class_shap_values(
        self, feature_row: pd.DataFrame, class_index: int
    ) -> np.ndarray:
        """Normalize SHAP's supported list and multi-output array layouts."""
        values: Any = self.explainer.shap_values(feature_row)
        feature_count = len(self.feature_names)

        if isinstance(values, list):
            class_values = np.asarray(values[class_index], dtype=float)
            return class_values[0] if class_values.ndim == 2 else class_values

        values_array = np.asarray(values, dtype=float)
        if values_array.ndim == 2:
            return values_array[0]
        if values_array.ndim != 3:
            raise ValueError(
                f"Unexpected SHAP value shape: {values_array.shape}"
            )
        if values_array.shape == (1, feature_count, len(self.classes)):
            return values_array[0, :, class_index]
        if values_array.shape == (len(self.classes), 1, feature_count):
            return values_array[class_index, 0, :]
        if values_array.shape == (1, len(self.classes), feature_count):
            return values_array[0, class_index, :]
        raise ValueError(f"Unexpected SHAP value shape: {values_array.shape}")

    def predict_one(self, features: dict[str, float]) -> dict[str, Any]:
        """Predict one window, returning probabilities and SHAP feature impact."""
        row = pd.DataFrame(
            [[features[column] for column in self.feature_names]],
            columns=self.feature_names,
        )
        probabilities = self.model.predict_proba(row)[0]
        class_index = int(np.argmax(probabilities))
        defect_classification = self.classes[class_index]
        shap_values = self._predicted_class_shap_values(row, class_index)
        importance_index = int(np.argmax(np.abs(shap_values)))
        good_probability = float(
            probabilities[self.classes.index("GOOD")]
        ) if "GOOD" in self.classes else 0.0
        defect_probability = 1.0 - good_probability

        return {
            "defect_classification": defect_classification,
            "confidence": float(probabilities[class_index]),
            "quality_score": round(good_probability, 4),
            "defect_probability_pct": round(defect_probability * 100.0, 2),
            "predicted_strength_pct": round(good_probability * 100.0, 2),
            "class_probabilities": {
                label: float(probabilities[index])
                for index, label in enumerate(self.classes)
            },
            "explainability": {
                "primary_contributing_feature": self.feature_names[
                    importance_index
                ],
                "shap_importance_score": float(
                    abs(shap_values[importance_index])
                ),
            },
        }


def main() -> None:
    features, labels = load_jsonl_dataset()
    classifier = DefectClassifier(features, labels)
    with DEFAULT_SAMPLE_PATH.open(encoding="utf-8") as source:
        sample = json.load(source)
    print("Classes:", ", ".join(classifier.classes))
    print(json.dumps(classifier.predict_one(extract_features(sample)), indent=2))


if __name__ == "__main__":
    main()
