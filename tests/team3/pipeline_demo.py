#!/usr/bin/env python3
"""End-to-end mock CellState to validated ProcessFeedback demo."""

import argparse
import json
import time
from datetime import datetime, timezone
from typing import Any

from sklearn.ensemble import IsolationForest

try:
    from .defect_lgbm import (
        DEFAULT_DATASET_PATH,
        DEFAULT_SAMPLE_PATH,
        FEATURE_COLUMNS,
        DefectClassifier,
        extract_features,
        load_jsonl_dataset,
    )
    from .schemas import CellState, ProcessFeedback
except ImportError:
    from defect_lgbm import (
        DEFAULT_DATASET_PATH,
        DEFAULT_SAMPLE_PATH,
        FEATURE_COLUMNS,
        DefectClassifier,
        extract_features,
        load_jsonl_dataset,
    )
    from schemas import CellState, ProcessFeedback


def fit_fallback_iforest() -> IsolationForest:
    """Fit the provisional anomaly detector only on GOOD mock windows."""
    rows: list[dict[str, float]] = []
    with DEFAULT_DATASET_PATH.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record["label"] == "GOOD":
                rows.append(extract_features(record))
    if not rows:
        raise ValueError("No GOOD windows available to fit IsolationForest")

    detector = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42,
    )
    detector.fit([[row[column] for column in FEATURE_COLUMNS] for row in rows])
    return detector


def build_models() -> tuple[IsolationForest, DefectClassifier]:
    """Load shared mock training data and fit both demo models."""
    features, labels = load_jsonl_dataset()
    detector = fit_fallback_iforest()
    classifier = DefectClassifier(features, labels)
    return detector, classifier


def run_window(
    cell_state: CellState,
    iforest: IsolationForest,
    clf: DefectClassifier,
) -> ProcessFeedback:
    """Run a single validated mock state through anomaly and defect models."""
    started = time.perf_counter()
    feature_values = extract_features(cell_state.model_dump())
    feature_row = [[feature_values[column] for column in FEATURE_COLUMNS]]
    anomaly_prediction = int(iforest.predict(feature_row)[0])
    anomaly_score = float(iforest.decision_function(feature_row)[0])
    classification = clf.predict_one(feature_values)
    defect_class = classification["defect_classification"]
    is_anomaly = anomaly_prediction == -1

    if not is_anomaly:
        recommended_action = "MAINTAIN"
        root_cause = "No anomaly detected"
        suggested_trims: dict[str, float] = {
            "current_pct": 0.0,
            "travel_speed_pct": 0.0,
        }
    elif defect_class == "BURN_THROUGH":
        recommended_action = "TRIM_CURRENT"
        root_cause = "Current-spike signature"
        suggested_trims = {"current_pct": 5.0, "travel_speed_pct": 0.0}
    elif defect_class in ("POROSITY", "UNDERCUT"):
        recommended_action = "PAUSE_ECHO"
        root_cause = f"{defect_class.lower().replace('_', ' ')} signature"
        suggested_trims = {"current_pct": 0.0, "travel_speed_pct": 0.0}
    else:
        recommended_action = "PAUSE_ECHO"
        root_cause = "Unclassified process anomaly"
        suggested_trims = {"current_pct": 0.0, "travel_speed_pct": 0.0}

    timestamp = datetime.fromtimestamp(
        cell_state.timestamp_us / 1_000_000, tz=timezone.utc
    ).isoformat(timespec="microseconds").replace("+00:00", "Z")
    path_deviation = (
        [0.0, round(cell_state.tracking_error_mm / 1000.0, 6), 0.0]
        if is_anomaly
        else [0.0, 0.0, 0.0]
    )
    feedback = ProcessFeedback(
        timestamp=timestamp,
        seq=cell_state.sequence_id,
        frame_id="tcp",
        valid=True,
        data_quality={
            "status": "OK",
            "current_sample_count": len(cell_state.current_samples_a),
            "voltage_sample_count": len(cell_state.voltage_samples_v),
        },
        features=feature_values,
        anomaly={
            "status": "ANOMALY" if is_anomaly else "NORMAL",
            "detector": "IsolationForest_fallback",
            "score": -anomaly_score,
            "inference_latency_ms": 0.0,
        },
        predictions={
            "defect_classification": defect_class,
            "confidence": classification["confidence"],
            "class_probabilities": classification["class_probabilities"],
        },
        advisory_team4={
            "anomaly_flag": defect_class != "GOOD" or is_anomaly,
            "confidence": classification["confidence"],
            "root_cause": root_cause,
            "recommended_action": recommended_action,
            "suggested_trims": suggested_trims,
        },
        supervisory_team1={
            "quality_score": classification["quality_score"],
            "predicted_strength_pct": classification["predicted_strength_pct"],
            "defect_probability_pct": classification["defect_probability_pct"],
            "defect_classification": defect_class,
            "explainability": classification["explainability"],
        },
        model={
            "defect_classifier": "LightGBM",
            "anomaly_detector": "IsolationForest_fallback",
        },
        path_deviation_vector=path_deviation,
    )
    feedback.anomaly["inference_latency_ms"] = (
        time.perf_counter() - started
    ) * 1000.0
    return feedback


def _read_cell_state(raw: dict[str, Any]) -> CellState:
    raw.pop("label", None)
    return CellState.model_validate(raw)


def _load_records() -> list[dict[str, Any]]:
    with DEFAULT_DATASET_PATH.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _status_line(feedback: ProcessFeedback) -> str:
    return (
        f"seq={feedback.seq:03d} "
        f"class={feedback.supervisory_team1['defect_classification']} "
        f"anomaly={feedback.advisory_team4['anomaly_flag']} "
        f"latency_ms={feedback.anomaly['inference_latency_ms']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("sample", "good", "bad", "demo"),
        default="demo",
    )
    args = parser.parse_args()
    detector, classifier = build_models()

    if args.mode == "sample":
        with DEFAULT_SAMPLE_PATH.open(encoding="utf-8") as source:
            state = _read_cell_state(json.load(source))
        print(run_window(state, detector, classifier).model_dump_json(indent=2))
        return

    records = _load_records()
    if args.mode == "good":
        selected = [record for record in records if record["label"] == "GOOD"][:5]
    elif args.mode == "bad":
        selected = [record for record in records if record["label"] != "GOOD"][:5]
    else:
        good = [record for record in records if record["label"] == "GOOD"]
        bad = [record for record in records if record["label"] != "GOOD"]
        selected = good[:5] + bad[:5] + good[5:10]

    for record in selected:
        state = _read_cell_state(record)
        feedback = run_window(state, detector, classifier)
        print(_status_line(feedback))


if __name__ == "__main__":
    main()
