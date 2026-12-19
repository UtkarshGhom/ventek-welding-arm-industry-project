#!/usr/bin/env python3
"""Windowed feature extraction for Team 3 (Member 2) welding telemetry.

Matches Member 1's ``CellState`` contract from ``tests/team3/schemas.py``:
- ``current_samples_a``: sequence of ``SAMPLES_PER_WINDOW`` (50) finite floats
- ``voltage_samples_v``: sequence of ``SAMPLES_PER_WINDOW`` (50) finite floats
- ``gap_width_mm``: scalar float (``ge=0``)
- Optional context fields: ``temperature_c``, ``wire_feed_speed_mpm``,
  ``linear_velocity_mms``, ``tracking_error_mm``
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from .schemas import SAMPLES_PER_WINDOW
except ImportError:
    try:
        from schemas import SAMPLES_PER_WINDOW
    except ImportError:
        SAMPLES_PER_WINDOW = 50


DEFAULT_WINDOW_LEN: int = SAMPLES_PER_WINDOW
DEFAULT_DT_S: float = 0.001

CHANNELS: tuple[str, ...] = ("current", "voltage", "gap")
STAT_NAMES: tuple[str, ...] = ("mean", "std", "min", "max", "range", "rms", "roc")

FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{channel}_{stat}" for channel in CHANNELS for stat in STAT_NAMES
)

CONTEXT_FIELDS: tuple[str, ...] = (
    "temperature_c",
    "wire_feed_speed_mpm",
    "linear_velocity_mms",
    "tracking_error_mm",
)


def _to_mapping(payload: Any) -> dict[str, Any]:
    """Convert a CellState, MockWeldingRecord, or mapping into a plain dict.

    If the payload uses the ``cell_state`` wrapper form of
    ``MockWeldingRecord``, unwrap it so downstream logic sees the flat
    ``CellState`` fields.
    """
    if hasattr(payload, "model_dump"):
        data: dict[str, Any] = payload.model_dump()
    elif hasattr(payload, "dict") and callable(payload.dict):
        data = payload.dict()
    elif isinstance(payload, Mapping):
        data = dict(payload)
    else:
        raise TypeError(
            f"Unsupported payload type: {type(payload).__name__}. "
            "Expected CellState, MockWeldingRecord, or mapping."
        )

    while "cell_state" in data and data["cell_state"] is not None:
        inner = data["cell_state"]
        if hasattr(inner, "model_dump"):
            data = inner.model_dump()
        elif hasattr(inner, "dict") and callable(inner.dict):
            data = inner.dict()
        elif isinstance(inner, Mapping):
            data = dict(inner)
        else:
            break

    return data


def _coerce_series(
    value: Any,
    window_len: int,
    *,
    non_negative: bool = False,
) -> np.ndarray:
    """Coerce a scalar or sequence into a finite float64 array of ``window_len``."""
    if isinstance(value, bool):
        raise ValueError("Sensor value must be numeric, not bool.")

    if isinstance(value, (int, float, np.number)):
        scalar = float(value)
        if not math.isfinite(scalar):
            scalar = 0.0
        if non_negative and scalar < 0.0:
            scalar = 0.0
        return np.full(window_len, scalar, dtype=np.float64)

    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(
        value, (str, bytes)
    ):
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    else:
        raise ValueError(
            f"Expected a numeric scalar or sequence, got {type(value).__name__}."
        )

    if arr.size == 0:
        return np.zeros(window_len, dtype=np.float64)

    finite_mask = np.isfinite(arr)
    if not np.all(finite_mask):
        fill_value = float(np.mean(arr[finite_mask])) if np.any(finite_mask) else 0.0
        arr = np.where(finite_mask, arr, fill_value)

    if non_negative:
        arr = np.maximum(arr, 0.0)

    if arr.size < window_len:
        pad_width = window_len - arr.size
        arr = np.pad(arr, (0, pad_width), mode="edge")
    elif arr.size > window_len:
        arr = arr[-window_len:]

    return np.ascontiguousarray(arr, dtype=np.float64)


def _coerce_optional_float(value: Any) -> float | None:
    """Convert an optional context value to a finite float or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def normalize_window(
    payload: Any,
    window_len: int = DEFAULT_WINDOW_LEN,
) -> dict[str, Any]:
    """Normalize a welding telemetry payload into aligned window arrays.

    Supports:
    - ``CellState`` Pydantic objects
    - ``MockWeldingRecord`` objects (both flat subclass and ``cell_state`` wrapper)
    - Plain ``dict`` / mapping payloads matching either shape

    Converts scalar ``gap_width_mm`` into a constant array of length
    ``window_len`` and safely pads short arrays, truncates long arrays to the
    most recent ``window_len`` samples, and replaces non-finite values.
    """
    if window_len <= 0:
        raise ValueError(f"window_len must be positive, got {window_len}.")

    data = _to_mapping(payload)

    required_fields = ("current_samples_a", "voltage_samples_v", "gap_width_mm")
    missing = [field for field in required_fields if field not in data]
    if missing:
        raise KeyError(f"Missing required CellState field(s): {', '.join(missing)}")

    current = _coerce_series(data["current_samples_a"], window_len)
    voltage = _coerce_series(data["voltage_samples_v"], window_len)
    gap = _coerce_series(data["gap_width_mm"], window_len, non_negative=True)

    context = {
        field: _coerce_optional_float(data.get(field)) for field in CONTEXT_FIELDS
    }

    return {
        "current": current,
        "voltage": voltage,
        "gap": gap,
        "context": context,
    }


def _compute_channel_stats(values: np.ndarray, dt_s: float) -> dict[str, float]:
    """Compute the 7 summary statistics for one normalized channel array."""
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    if values.size > 1:
        roc = float((values[-1] - values[0]) / ((values.size - 1) * dt_s))
    else:
        roc = 0.0

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": v_min,
        "max": v_max,
        "range": v_max - v_min,
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "roc": roc,
    }


def extract_features(
    payload: Any,
    window_len: int = DEFAULT_WINDOW_LEN,
    dt_s: float = DEFAULT_DT_S,
) -> dict[str, float]:
    """Extract the 21 fixed features from one welding telemetry window."""
    if dt_s <= 0:
        raise ValueError(f"dt_s must be positive, got {dt_s}.")

    window = normalize_window(payload, window_len=window_len)
    features: dict[str, float] = {}

    for channel in CHANNELS:
        stats = _compute_channel_stats(window[channel], dt_s=dt_s)
        for stat in STAT_NAMES:
            features[f"{channel}_{stat}"] = stats[stat]

    return features


def features_to_vector(feat_dict: Mapping[str, float]) -> np.ndarray:
    """Convert a feature dictionary into a float64 vector ordered by FEATURE_NAMES."""
    missing = [name for name in FEATURE_NAMES if name not in feat_dict]
    if missing:
        raise KeyError(f"Missing feature(s): {', '.join(missing)}")

    return np.asarray(
        [float(feat_dict[name]) for name in FEATURE_NAMES],
        dtype=np.float64,
    )


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[2]
    sample_path = repo_root / "data" / "mock" / "team3_cell_state_sample.json"
    jsonl_path = repo_root / "data" / "mock" / "team3_welding_windows.jsonl"

    with sample_path.open("r", encoding="utf-8") as f:
        sample_payload = json.load(f)

    sample_feats = extract_features(sample_payload)
    sample_vec = features_to_vector(sample_feats)
    assert len(FEATURE_NAMES) == 21
    assert sample_vec.shape == (21,)
    assert np.all(np.isfinite(sample_vec))

    print(f"Sample file: {sample_path}")
    print(f"Feature count: {len(sample_feats)} | vector shape: {sample_vec.shape}")
    print(f"All finite: {bool(np.all(np.isfinite(sample_vec)))}")
    for name in FEATURE_NAMES:
        print(f"  {name}: {sample_feats[name]:.4f}")

    vectors = []
    label_counts: dict[str, int] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            feat = extract_features(record)
            vec = features_to_vector(feat)
            assert vec.shape == (21,)
            assert np.all(np.isfinite(vec))
            vectors.append(vec)
            label = str(record.get("label", "UNKNOWN"))
            label_counts[label] = label_counts.get(label, 0) + 1

    matrix = np.vstack(vectors)
    print(f"\nJSONL file: {jsonl_path}")
    print(f"Processed windows: {matrix.shape[0]} | matrix shape: {matrix.shape}")
    print(f"All finite: {bool(np.all(np.isfinite(matrix)))}")
    print(f"Label counts: {label_counts}")
