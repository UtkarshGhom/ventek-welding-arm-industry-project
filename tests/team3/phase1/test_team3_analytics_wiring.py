#!/usr/bin/env python3
"""Tests for Team 3 Track A Person 2: analytics wiring, disagreement marker, YAML topics, and throttle."""

import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from jsonschema import FormatChecker, validate

from src.team3_multimodal import MultimodalAnalytics, ProcessFeedback

_PHASE1_DIR = str(Path(__file__).resolve().parent)
try:
    from tests.team3.phase1.ros2_node import (
        FALLBACK_TOPICS,
        Team3PipelineRunner,
        load_ros2_topics,
    )
except ModuleNotFoundError:
    if _PHASE1_DIR not in sys.path:
        sys.path.insert(0, _PHASE1_DIR)
    from ros2_node import (
        FALLBACK_TOPICS,
        Team3PipelineRunner,
        load_ros2_topics,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _make_sample(seq: int, base_ts: datetime, current_a: float = 180.0, voltage_v: float = 22.5) -> dict:
    ts = (base_ts + timedelta(milliseconds=seq)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return {
        "schema_version": "0.1",
        "producer": "team2",
        "timestamp": ts,
        "seq": seq,
        "frame_id": "robot_base",
        "valid": True,
        "process": {
            "welding_active": True,
            "current_A": current_a,
            "voltage_V": voltage_v,
            "travel_speed_m_s": 0.008,
        },
    }


def test_analytics_ingest_message_rolling_buffer_and_schema():
    schema = json.loads((PROJECT_ROOT / "integration/schemas/process_feedback.schema.json").read_text())
    analytics = MultimodalAnalytics()
    base_ts = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)

    for seq in range(1, 50):
        assert analytics.ingest_message(_make_sample(seq, base_ts)) is None

    feedback = analytics.ingest_message(_make_sample(50, base_ts))
    assert isinstance(feedback, ProcessFeedback)
    assert feedback.frame_id == "robot_base"
    assert "synthetic-unvalidated" in feedback.model.version
    assert "SYNTHETIC_UNVALIDATED" in feedback.supervisory_team1.reason_code
    assert "[SYNTHETIC_UNVALIDATED]" in feedback.advisory_team4.reason

    validate(instance=feedback.model_dump(mode="json"), schema=schema, format_checker=FormatChecker())

    # 51st sample slides window by 1 and emits immediately
    feedback_51 = analytics.ingest_message(_make_sample(51, base_ts))
    assert isinstance(feedback_51, ProcessFeedback)
    assert feedback_51.seq == 2


def test_if_normal_vs_lgbm_undercut_disagreement_logged_and_flagged(monkeypatch, caplog):
    analytics = MultimodalAnalytics()
    base_ts = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
    for seq in range(1, 50):
        analytics.ingest_message(_make_sample(seq, base_ts))

    pipeline = analytics._get_phase1_pipeline()
    monkeypatch.setattr(pipeline, "_score_iforest", lambda vec: ("OK", 0.42))
    monkeypatch.setattr(
        pipeline,
        "_predict_lgbm_shap",
        lambda feats: ("UNDERCUT", 0.99, 0.99, "tracking_error_mm", 6.5),
    )

    with caplog.at_level(logging.WARNING):
        feedback = analytics.ingest_message(_make_sample(50, base_ts))

    assert feedback is not None
    assert feedback.anomaly.status == "OK"
    assert feedback.supervisory_team1.alert is False  # No hardcoded tie-breaker
    assert feedback.advisory_team4.recommendation == "NO_ADVISORY"
    assert "SYNTHETIC_UNVALIDATED" in feedback.supervisory_team1.reason_code
    assert "MODEL_DISAGREEMENT" in feedback.supervisory_team1.reason_code
    assert any("Model disagreement" in rec.message and "UNDERCUT" in rec.message for rec in caplog.records)


def test_load_ros2_topics_dynamic_and_fallback(tmp_path):
    topics = load_ros2_topics()
    assert topics["input"]["name"] == "/ventek/sensors/welding_signal"
    assert topics["input"]["msg_type"] == "ventek_msgs/msg/WeldingSignal"
    assert topics["output"]["name"] == "/ventek/analytics/quality_score"
    assert topics["output"]["msg_type"] == "ventek_msgs/msg/QualityScore"
    assert topics["alert"]["name"] == "/ventek/analytics/anomaly_alert"
    assert topics["alert"]["msg_type"] == "ventek_msgs/msg/AnomalyAlert"

    missing = load_ros2_topics(tmp_path / "does_not_exist.yaml")
    assert missing == FALLBACK_TOPICS


def test_ros2_runner_publish_throttle():
    runner_default = Team3PipelineRunner(publish_every_n=1)
    runner_throttled = Team3PipelineRunner(publish_every_n=3)
    base_ts = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)

    pub_default = []
    pub_throttled = []
    for seq in range(1, 56):
        raw = json.dumps(_make_sample(seq, base_ts))
        r1 = runner_default.process_sample_json(raw)
        r3 = runner_throttled.process_sample_json(raw)
        if r1 is not None and r1[2]:
            pub_default.append(r1[0].seq)
        if r3 is not None and r3[2]:
            pub_throttled.append(r3[0].seq)

    assert pub_default == [1, 2, 3, 4, 5, 6]
    assert pub_throttled == [3, 6]
    assert runner_throttled.window_count == 6
    assert runner_throttled.published_count == 2
