#!/usr/bin/env python3
"""
Team 3 - Multimodal AI and Predictive Analytics
Data quality gates, rule/statistical anomaly baseline, and advisory feedback.
Follows VENTEK Consolidated Architecture Baseline v0.1.
"""

import datetime
from typing import Dict, Any, List, Optional

from .adapter import RollingWindowAdapter
from .contracts import ProcessFeedback, WeldingWindow


class MultimodalAnalytics:
    """
    Ingests synchronized telemetry and produces advisory feedback.
    - analyze(cell_state): baseline single-message rule path (predictions remain NOT_AVAILABLE).
    - ingest_message(cell_state) / analyze_window(window): Phase 1 rolling 50-sample ML+SHAP pipeline.
    """

    def __init__(
        self,
        max_stale_seconds: float = 5.0,
        max_inter_sample_gap_seconds: Optional[float] = None,
    ):
        self.seq = 0
        self.max_stale_seconds = max_stale_seconds
        self.adapter = RollingWindowAdapter(
            max_inter_sample_gap_seconds=max_inter_sample_gap_seconds
        )
        self._phase1_pipeline: Optional[Any] = None

    def _get_phase1_pipeline(self) -> Any:
        if self._phase1_pipeline is None:
            from .phase1_pipeline import Phase1WeldingPipeline

            self._phase1_pipeline = Phase1WeldingPipeline()
        return self._phase1_pipeline

    def analyze_window(
        self,
        window: WeldingWindow,
        context: Optional[Dict[str, float]] = None,
    ) -> ProcessFeedback:
        """Run Phase 1 ML + SHAP pipeline on a 50-sample WeldingWindow."""
        self.seq += 1
        pipeline = self._get_phase1_pipeline()
        return pipeline.evaluate_window(window, seq=self.seq, context=context)

    def ingest_message(
        self,
        cell_state: Dict[str, Any],
        context: Optional[Dict[str, float]] = None,
    ) -> Optional[ProcessFeedback]:
        """Push one Team 2 message into RollingWindowAdapter; analyze once 50 samples exist."""
        window = self.adapter.add_message(cell_state)
        if window is None:
            return None
        return self.analyze_window(window, context=context)

    def get_timestamp_utc(self) -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def analyze(self, cell_state: Dict[str, Any]) -> Dict[str, Any]:
        self.seq += 1
        now = datetime.datetime.now(datetime.timezone.utc)
        
        # Data freshness check
        missing_channels: List[str] = []
        stale_channels: List[str] = []
        data_status = "OK"

        raw_ts = cell_state.get("timestamp")
        if raw_ts:
            if self.max_stale_seconds is not None:
                try:
                    ts_clean = raw_ts.replace("Z", "+00:00")
                    parsed_ts = datetime.datetime.fromisoformat(ts_clean)
                    delta_s = abs((now - parsed_ts).total_seconds())
                    if delta_s > self.max_stale_seconds:
                        stale_channels.append("cell_state_telemetry")
                        data_status = "STALE"
                except Exception:
                    stale_channels.append("cell_state_timestamp_corrupted")
                    data_status = "INVALID"
        else:
            missing_channels.append("timestamp")
            data_status = "INVALID"

        # Check process channels
        proc = cell_state.get("process", {})
        curr = proc.get("current_A")
        volt = proc.get("voltage_V")
        spd = proc.get("travel_speed_m_s")

        # Feature calculation
        features = {
            "current_mean_A": float(curr) if curr is not None else None,
            "voltage_mean_V": float(volt) if volt is not None else None,
            "travel_speed_mean_m_s": float(spd) if spd is not None else None,
            "tracking_error_mean_m": None
        }

        # Anomaly detection (transparent statistical/rule baseline)
        anomaly_status = "NOT_AVAILABLE"
        anomaly_score = None
        anomaly_label = None
        method = "rule_baseline"

        if curr is not None and volt is not None:
            # Rule: check within nominal welding envelope
            if curr > 300.0 or curr < 50.0:
                anomaly_status = "ANOMALY"
                anomaly_score = 0.95
                anomaly_label = "CURRENT_OUT_OF_NOMINAL_RANGE"
            else:
                anomaly_status = "OK"
                anomaly_score = 0.05
                anomaly_label = "NOMINAL_PROCESS"

        # Predictions: STRICTLY null/NOT_AVAILABLE in simulation baseline
        predictions = {
            "quality_score": None,
            "defect_probability": None,
            "seam_offset_m": None,
            "uncertainty": None,
            "status": "NOT_AVAILABLE"
        }

        advisory_team4 = {
            "recommendation": "NO_ADVISORY" if anomaly_status != "ANOMALY" else "ADVISE_PROCESS_CHECK",
            "reason": "NO_VALIDATED_MODEL_OR_SIGNAL" if anomaly_status == "NOT_AVAILABLE" else f"Rule evaluation: {anomaly_label}"
        }

        supervisory_team1 = {
            "alert": (anomaly_status == "ANOMALY" or data_status in ["STALE", "INVALID"]),
            "reason_code": "DATA_STALE" if data_status == "STALE" else ("ANOMALY_FLAGGED" if anomaly_status == "ANOMALY" else "NO_VALIDATED_ALERT")
        }

        window_str = now.isoformat(timespec="milliseconds").replace("+00:00", "Z")

        return {
            "schema_version": "0.1",
            "producer": "team3",
            "timestamp": window_str,
            "seq": self.seq,
            "frame_id": "robot_base",
            "valid": True,
            "data_quality": {
                "status": data_status,
                "missing_channels": missing_channels,
                "stale_channels": stale_channels,
                "window_start": window_str,
                "window_end": window_str
            },
            "features": features,
            "anomaly": {
                "status": anomaly_status,
                "score": anomaly_score,
                "label": anomaly_label,
                "method": method
            },
            "predictions": predictions,
            "advisory_team4": advisory_team4,
            "supervisory_team1": supervisory_team1,
            "model": {
                "name": "rule_baseline",
                "version": "0.1"
            }
        }
