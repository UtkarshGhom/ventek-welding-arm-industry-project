"""Tests for Member 3's mock defect classifier and feedback pipeline."""

import json

import pytest

try:
    from .defect_lgbm import (
        DEFAULT_DATASET_PATH,
        DEFAULT_SAMPLE_PATH,
        FEATURE_COLUMNS,
        DefectClassifier,
        load_jsonl_dataset,
    )
    from .pipeline_demo import build_models, run_window
    from .schemas import CellState, DefectLabel, ProcessFeedback
except ImportError:
    from defect_lgbm import (
        DEFAULT_DATASET_PATH,
        DEFAULT_SAMPLE_PATH,
        FEATURE_COLUMNS,
        DefectClassifier,
        load_jsonl_dataset,
    )
    from pipeline_demo import build_models, run_window
    from schemas import CellState, DefectLabel, ProcessFeedback


@pytest.fixture(scope="module")
def fitted_models():
    return build_models()


def test_dataset_has_100_rows_and_14_features():
    features, labels = load_jsonl_dataset()

    assert features.shape == (100, 14)
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(labels) == 100


def test_classifier_prediction_has_label_probabilities_and_shap(fitted_models):
    _, classifier = fitted_models
    features, _ = load_jsonl_dataset()
    prediction = classifier.predict_one(features.iloc[0].to_dict())

    assert prediction["defect_classification"] in {
        label.value for label in DefectLabel
    }
    assert 0.0 <= prediction["confidence"] <= 1.0
    assert all(
        0.0 <= probability <= 1.0
        for probability in prediction["class_probabilities"].values()
    )
    assert prediction["explainability"]["primary_contributing_feature"]


def test_pipeline_validates_sample_and_faulty_window(fitted_models):
    detector, classifier = fitted_models
    sample = CellState.model_validate_json(
        DEFAULT_SAMPLE_PATH.read_text(encoding="utf-8")
    )
    sample_feedback = run_window(sample, detector, classifier)

    with DEFAULT_DATASET_PATH.open(encoding="utf-8") as source:
        faulty = next(
            record
            for record in (json.loads(line) for line in source)
            if record["label"] != "GOOD"
        )
    faulty.pop("label")
    faulty_state = CellState.model_validate(faulty)
    faulty_feedback = run_window(faulty_state, detector, classifier)

    assert isinstance(sample_feedback, ProcessFeedback)
    assert isinstance(faulty_feedback, ProcessFeedback)
    assert sample_feedback.frame_id == faulty_feedback.frame_id == "tcp"
    assert faulty_feedback.advisory_team4["anomaly_flag"] is True
    assert 0.0 <= faulty_feedback.supervisory_team1["quality_score"] <= 1.0


def test_pipeline_records_non_negative_inference_latency(fitted_models):
    detector, classifier = fitted_models
    sample = CellState.model_validate_json(
        DEFAULT_SAMPLE_PATH.read_text(encoding="utf-8")
    )

    feedback = run_window(sample, detector, classifier)

    assert feedback.anomaly["inference_latency_ms"] >= 0.0
