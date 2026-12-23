#!/usr/bin/env python3
"""Isolation Forest anomaly detector for Team 3 (Member 2) welding telemetry.

Consumes the 21-feature contract from ``tests/team3/features.py`` and emits
deterministic anomaly scores, flags, and per-window inference latency metrics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

try:
    from .features import (
        FEATURE_NAMES,
        extract_features,
        features_to_vector,
        normalize_window,
    )
except ImportError:
    from features import (
        FEATURE_NAMES,
        extract_features,
        features_to_vector,
        normalize_window,
    )


MODEL_VERSION: str = "iforest-v0.1"
DATA_SOURCE: str = "MOCK_SIMULATED"


def _get_field(payload: Any, field: str, default: Any = None) -> Any:
    """Read a field from a mapping, Pydantic model, or ``cell_state`` wrapper."""
    if isinstance(payload, Mapping):
        if field in payload:
            return payload[field]
        inner = payload.get("cell_state")
        if inner is not None:
            return _get_field(inner, field, default)
        return default

    if hasattr(payload, field):
        return getattr(payload, field)

    inner = getattr(payload, "cell_state", None)
    if inner is not None:
        return _get_field(inner, field, default)

    return default


def _extract_label(payload: Any) -> str | None:
    """Return normalized uppercase label string if present, else ``None``."""
    label = _get_field(payload, "label")
    if label is None:
        return None
    if hasattr(label, "value"):
        label = label.value
    return str(label).upper()


def _extract_timestamp_us(payload: Any) -> int | None:
    """Return integer ``timestamp_us`` if present on payload, else ``None``."""
    ts = _get_field(payload, "timestamp_us")
    if ts is None:
        return None
    try:
        return int(ts)
    except (TypeError, ValueError):
        return None


def _is_normal_window(payload: Any) -> bool:
    """Return True when payload is unlabeled or explicitly labeled ``GOOD``."""
    label = _extract_label(payload)
    return label is None or label == "GOOD"


class WeldingAnomalyDetector:
    """StandardScaler + IsolationForest anomaly detector over 21 window features."""

    def __init__(
        self,
        contamination: float = 0.05,
        random_state: int = 42,
        n_estimators: int = 100,
        model_version: str = MODEL_VERSION,
    ) -> None:
        self.contamination = contamination
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.model_version = model_version
        self.data_source = DATA_SOURCE
        self.feature_names: tuple[str, ...] = tuple(FEATURE_NAMES)

        self.scaler: StandardScaler | None = None
        self.model: IsolationForest | None = None
        self.raw_score_min: float | None = None
        self.raw_score_max: float | None = None
        self._is_fitted: bool = False

    def _require_fitted(self) -> tuple[StandardScaler, IsolationForest, float, float]:
        if (
            not self._is_fitted
            or self.scaler is None
            or self.model is None
            or self.raw_score_min is None
            or self.raw_score_max is None
        ):
            raise RuntimeError(
                "WeldingAnomalyDetector must be fitted before scoring."
            )
        return self.scaler, self.model, self.raw_score_min, self.raw_score_max

    def _normalize_score(self, raw_score: float) -> float:
        """Map IsolationForest decision score to deterministic [0.0, 1.0].

        Lower raw decision scores indicate more anomalous points, so the
        mapping is inverted: 0.0 = most normal, 1.0 = most anomalous.
        """
        assert self.raw_score_min is not None and self.raw_score_max is not None
        span = self.raw_score_max - self.raw_score_min
        if span <= 0.0:
            return 1.0 if raw_score < self.raw_score_min else 0.0
        scaled = (self.raw_score_max - raw_score) / span
        return float(np.clip(scaled, 0.0, 1.0))

    def _window_to_vector(self, window: Any) -> np.ndarray:
        """Validate/normalize a window and convert to a (21,) float64 vector."""
        _ = normalize_window(window)
        feats = extract_features(window)
        return features_to_vector(feats)

    def fit_normal_windows(self, windows: Iterable[Any]) -> "WeldingAnomalyDetector":
        """Fit scaler and IsolationForest on normal (``GOOD`` or unlabeled) windows."""
        normal_vectors: list[np.ndarray] = []
        for window in windows:
            if not _is_normal_window(window):
                continue
            normal_vectors.append(self._window_to_vector(window))

        if not normal_vectors:
            raise ValueError(
                "No normal windows available to fit WeldingAnomalyDetector."
            )

        matrix = np.vstack(normal_vectors)
        scaler = StandardScaler()
        matrix_scaled = scaler.fit_transform(matrix)

        model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
        )
        model.fit(matrix_scaled)

        raw_scores = model.decision_function(matrix_scaled)
        self.scaler = scaler
        self.model = model
        self.raw_score_min = float(np.min(raw_scores))
        self.raw_score_max = float(np.max(raw_scores))
        self._is_fitted = True
        return self

    def score_window(self, window: Any) -> dict[str, Any]:
        """Score a single welding window and measure inference latency."""
        scaler, model, _, _ = self._require_fitted()
        t_start = time.perf_counter()

        vec = self._window_to_vector(window).reshape(1, -1)
        vec_scaled = scaler.transform(vec)
        raw_score = float(model.decision_function(vec_scaled)[0])
        pred = int(model.predict(vec_scaled)[0])
        anomaly_score = self._normalize_score(raw_score)
        anomaly_flag = bool(pred == -1)

        latency_ms = float((time.perf_counter() - t_start) * 1000.0)

        return {
            "timestamp_us": _extract_timestamp_us(window),
            "anomaly_flag": anomaly_flag,
            "anomaly_score": anomaly_score,
            "raw_decision_score": raw_score,
            "latency_ms": latency_ms,
            "model_version": self.model_version,
            "data_source": self.data_source,
        }

    def score_batch(self, windows: Sequence[Any]) -> dict[str, Any]:
        """Score a batch of windows and return per-window results plus summary."""
        self._require_fitted()
        results = [self.score_window(window) for window in windows]

        if not results:
            summary: dict[str, Any] = {
                "total_windows": 0,
                "anomaly_count": 0,
                "normal_count": 0,
                "anomaly_rate": 0.0,
                "mean_anomaly_score": 0.0,
                "max_anomaly_score": 0.0,
                "mean_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "model_version": self.model_version,
                "data_source": self.data_source,
            }
            return {"results": results, "summary": summary}

        scores = np.asarray([r["anomaly_score"] for r in results], dtype=np.float64)
        latencies = np.asarray([r["latency_ms"] for r in results], dtype=np.float64)
        anomaly_count = sum(1 for r in results if r["anomaly_flag"])
        total = len(results)

        summary = {
            "total_windows": total,
            "anomaly_count": anomaly_count,
            "normal_count": total - anomaly_count,
            "anomaly_rate": float(anomaly_count / total),
            "mean_anomaly_score": float(np.mean(scores)),
            "max_anomaly_score": float(np.max(scores)),
            "mean_latency_ms": float(np.mean(latencies)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "model_version": self.model_version,
            "data_source": self.data_source,
        }
        return {"results": results, "summary": summary}

    def save(self, path: str | Path) -> Path:
        """Persist fitted detector state to disk using joblib."""
        scaler, model, raw_min, raw_max = self._require_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "model_version": self.model_version,
            "data_source": self.data_source,
            "contamination": self.contamination,
            "random_state": self.random_state,
            "n_estimators": self.n_estimators,
            "feature_names": self.feature_names,
            "raw_score_min": raw_min,
            "raw_score_max": raw_max,
            "scaler": scaler,
            "model": model,
        }
        joblib.dump(artifact, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "WeldingAnomalyDetector":
        """Load a persisted detector created with :meth:`save`."""
        artifact = joblib.load(Path(path))
        saved_features = tuple(artifact.get("feature_names", ()))
        if saved_features != tuple(FEATURE_NAMES):
            raise ValueError(
                "Saved feature schema does not match current FEATURE_NAMES."
            )

        detector = cls(
            contamination=artifact["contamination"],
            random_state=artifact["random_state"],
            n_estimators=artifact["n_estimators"],
            model_version=artifact.get("model_version", MODEL_VERSION),
        )
        detector.data_source = artifact.get("data_source", DATA_SOURCE)
        detector.scaler = artifact["scaler"]
        detector.model = artifact["model"]
        detector.raw_score_min = float(artifact["raw_score_min"])
        detector.raw_score_max = float(artifact["raw_score_max"])
        detector._is_fitted = True
        return detector


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[3]
    jsonl_path = repo_root / "data" / "mock" / "team3_welding_windows.jsonl"

    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    detector = WeldingAnomalyDetector(
        contamination=0.05, random_state=42, n_estimators=100
    )
    detector.fit_normal_windows(records)

    batch = detector.score_batch(records)
    results = batch["results"]
    summary = batch["summary"]

    normal_total = 0
    normal_flagged = 0
    defect_total = 0
    defect_flagged = 0
    by_label: dict[str, list[int]] = {}

    for rec, res in zip(records, results):
        label = _extract_label(rec) or "UNKNOWN"
        counts = by_label.setdefault(label, [0, 0])
        counts[0] += 1
        if res["anomaly_flag"]:
            counts[1] += 1

        if label == "GOOD":
            normal_total += 1
            if res["anomaly_flag"]:
                normal_flagged += 1
        else:
            defect_total += 1
            if res["anomaly_flag"]:
                defect_flagged += 1

    print(f"JSONL file: {jsonl_path}")
    print(f"Total windows: {summary['total_windows']}")
    print(f"Normal (GOOD): {normal_total} | flagged: {normal_flagged}")
    print(f"Defect: {defect_total} | flagged: {defect_flagged}")
    print("Per-label flagged counts:")
    for label, (total, flagged) in sorted(by_label.items()):
        print(f"  {label}: {flagged}/{total}")
    print(
        f"Latency ms -> mean: {summary['mean_latency_ms']:.3f}, "
        f"p95: {summary['p95_latency_ms']:.3f}"
    )
