#!/usr/bin/env python3
"""
Team 3 Phase 1 ML Pipeline (Feature Extraction + Isolation Forest + LightGBM + SHAP).
Lives in src/team3_multimodal/ with zero cross-imports from tests/.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .contracts import (
    AdvisoryTeam4,
    Anomaly,
    DataQuality,
    Features,
    ModelInfo,
    Predictions,
    ProcessFeedback,
    SupervisoryTeam1,
    WeldingWindow,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOCK_DATASET = REPO_ROOT / "data" / "mock" / "team3_welding_windows.jsonl"

IF_FEATURE_NAMES: Tuple[str, ...] = (
    "current_mean",
    "current_std",
    "current_min",
    "current_max",
    "current_range",
    "current_rms",
    "current_roc",
    "voltage_mean",
    "voltage_std",
    "voltage_min",
    "voltage_max",
    "voltage_range",
    "voltage_rms",
    "voltage_roc",
    "gap_mean",
    "gap_std",
    "gap_min",
    "gap_max",
    "gap_range",
    "gap_rms",
    "gap_roc",
)

LGBM_FEATURE_COLUMNS: List[str] = [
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


def _channel_stats(values: Sequence[Optional[float]], default_val: float = 0.0, dt_s: float = 0.001) -> Dict[str, float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        clean = [default_val]
    arr = np.asarray(clean, dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    rms_v = float(np.sqrt(np.mean(np.square(arr))))
    roc_v = float(np.mean(np.abs(np.diff(arr))) / dt_s) if arr.size >= 2 else 0.0
    return {
        "mean": mean_v,
        "std": std_v,
        "min": min_v,
        "max": max_v,
        "range": max_v - min_v,
        "rms": rms_v,
        "roc": roc_v,
    }


def extract_if_vector(
    current_samples: Sequence[Optional[float]],
    voltage_samples: Sequence[Optional[float]],
    gap_width_mm: float = 2.0,
) -> np.ndarray:
    c_stats = _channel_stats(current_samples)
    v_stats = _channel_stats(voltage_samples)
    g_stats = _channel_stats([gap_width_mm] * max(len(current_samples), 1), default_val=gap_width_mm)
    feats = {
        **{f"current_{k}": val for k, val in c_stats.items()},
        **{f"voltage_{k}": val for k, val in v_stats.items()},
        **{f"gap_{k}": val for k, val in g_stats.items()},
    }
    return np.asarray([feats[name] for name in IF_FEATURE_NAMES], dtype=np.float64)


def extract_lgbm_features(
    current_samples: Sequence[Optional[float]],
    voltage_samples: Sequence[Optional[float]],
    gap_width_mm: float = 2.0,
    temperature_c: float = 185.0,
    wire_feed_speed_mpm: float = 5.5,
    linear_velocity_mms: float = 8.0,
    tracking_error_mm: float = 0.0,
) -> Dict[str, float]:
    c_stats = _channel_stats(current_samples)
    v_stats = _channel_stats(voltage_samples)
    return {
        "current_mean": c_stats["mean"],
        "current_std": c_stats["std"],
        "current_min": c_stats["min"],
        "current_max": c_stats["max"],
        "current_rms": c_stats["rms"],
        "voltage_mean": v_stats["mean"],
        "voltage_std": v_stats["std"],
        "voltage_min": v_stats["min"],
        "voltage_max": v_stats["max"],
        "gap_width_mm": float(gap_width_mm),
        "temperature_c": float(temperature_c),
        "wire_feed_speed_mpm": float(wire_feed_speed_mpm),
        "linear_velocity_mms": float(linear_velocity_mms),
        "tracking_error_mm": float(tracking_error_mm),
    }


class Phase1WeldingPipeline:
    """
    Phase 1 multimodal pipeline: Isolation Forest + LightGBM + SHAP.
    Emits ProcessFeedback validated against integration/schemas/process_feedback.schema.json.
    """

    def __init__(self, dataset_path: Path = DEFAULT_MOCK_DATASET) -> None:
        import lightgbm as lgb
        import shap

        records: List[Dict[str, Any]] = []
        with Path(dataset_path).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))

        if not records:
            raise ValueError(f"Empty training dataset: {dataset_path}")

        # 1. Fit Isolation Forest on normal ("GOOD") windows
        normal_vecs = [
            extract_if_vector(
                r["current_samples_a"],
                r["voltage_samples_v"],
                r.get("gap_width_mm", 2.0),
            )
            for r in records
            if str(r.get("label", "GOOD")).upper() == "GOOD"
        ]
        if not normal_vecs:
            raise ValueError("No normal ('GOOD') windows found to fit IsolationForest")

        x_norm = np.vstack(normal_vecs)
        self.scaler = StandardScaler()
        x_scaled = self.scaler.fit_transform(x_norm)
        self.iforest = IsolationForest(contamination=0.05, random_state=42, n_estimators=100)
        self.iforest.fit(x_scaled)
        raw_scores = -self.iforest.decision_function(x_scaled)
        self.raw_min = float(np.min(raw_scores))
        self.raw_max = float(np.max(raw_scores))

        # 2. Fit LightGBM + SHAP on labeled windows
        lgbm_rows: List[Dict[str, float]] = []
        labels: List[str] = []
        for r in records:
            lgbm_rows.append(
                extract_lgbm_features(
                    r["current_samples_a"],
                    r["voltage_samples_v"],
                    gap_width_mm=r.get("gap_width_mm", 2.0),
                    temperature_c=r.get("temperature_c", 185.0),
                    wire_feed_speed_mpm=r.get("wire_feed_speed_mpm", 5.5),
                    linear_velocity_mms=r.get("linear_velocity_mms", 8.0),
                    tracking_error_mm=r.get("tracking_error_mm", 0.0),
                )
            )
            labels.append(str(r.get("label", "GOOD")))

        df = pd.DataFrame(lgbm_rows, columns=LGBM_FEATURE_COLUMNS)
        unique_classes = sorted(set(labels))
        self.clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(unique_classes),
            n_estimators=100,
            n_jobs=1,
            random_state=42,
            verbosity=-1,
        )
        self.clf.fit(df, labels)
        self.classes = [str(c) for c in self.clf.classes_]
        self.explainer = shap.TreeExplainer(self.clf)

    def _score_iforest(self, vec: np.ndarray) -> Tuple[str, float]:
        scaled = self.scaler.transform(vec.reshape(1, -1))
        pred = int(self.iforest.predict(scaled)[0])
        raw = float(-self.iforest.decision_function(scaled)[0])
        denom = self.raw_max - self.raw_min
        norm_score = 0.0 if denom <= 1e-12 else float(np.clip((raw - self.raw_min) / denom, 0.0, 1.0))
        status = "ANOMALY" if pred == -1 else "OK"
        return status, norm_score

    def _predict_lgbm_shap(self, feat_dict: Dict[str, float]) -> Tuple[str, float, float, str, float]:
        row = pd.DataFrame([feat_dict], columns=LGBM_FEATURE_COLUMNS)
        probs = np.asarray(self.clf.predict_proba(row)[0], dtype=float)
        idx = int(np.argmax(probs))
        defect_class = self.classes[idx]
        confidence = float(probs[idx])
        good_prob = float(probs[self.classes.index("GOOD")]) if "GOOD" in self.classes else (1.0 if defect_class == "GOOD" else 0.0)
        defect_prob = float(np.clip(1.0 - good_prob, 0.0, 1.0))

        shap_raw: Any = self.explainer.shap_values(row)
        if isinstance(shap_raw, list):
            arr = np.asarray(shap_raw[idx], dtype=float)
            shap_vec = arr[0] if arr.ndim == 2 else arr
        else:
            arr = np.asarray(shap_raw, dtype=float)
            if arr.ndim == 2:
                shap_vec = arr[0]
            elif arr.shape == (1, len(LGBM_FEATURE_COLUMNS), len(self.classes)):
                shap_vec = arr[0, :, idx]
            elif arr.shape == (len(self.classes), 1, len(LGBM_FEATURE_COLUMNS)):
                shap_vec = arr[idx, 0, :]
            else:
                shap_vec = arr[0, idx, :]

        top_idx = int(np.argmax(np.abs(shap_vec)))
        return defect_class, confidence, defect_prob, LGBM_FEATURE_COLUMNS[top_idx], float(abs(shap_vec[top_idx]))

    def evaluate_window(
        self,
        window: WeldingWindow,
        seq: int,
        context: Optional[Dict[str, float]] = None,
    ) -> ProcessFeedback:
        """Run Phase 1 inference on a 50-sample WeldingWindow and return validated ProcessFeedback."""
        ctx = context or {}
        if not window.valid:
            dq_status = "INVALID" if window.invalid_message_sequences else "DEGRADED"
            return ProcessFeedback(
                timestamp=window.window_end,
                seq=seq,
                frame_id="robot_base",
                valid=False,
                data_quality=DataQuality(
                    status=dq_status,
                    missing_channels=list(window.missing_channels),
                    stale_channels=list(window.stale_channels),
                    window_start=window.window_start,
                    window_end=window.window_end,
                ),
                features=Features(
                    current_mean_A=None,
                    voltage_mean_V=None,
                    travel_speed_mean_m_s=None,
                    tracking_error_mean_m=None,
                ),
                anomaly=Anomaly(
                    status="NOT_AVAILABLE",
                    score=None,
                    label=None,
                    method="isolation_forest",
                ),
                predictions=Predictions(
                    quality_score=None,
                    defect_probability=None,
                    seam_offset_m=None,
                    uncertainty=None,
                    status="NOT_AVAILABLE",
                ),
                advisory_team4=AdvisoryTeam4(
                    recommendation="ADVISE_PROCESS_CHECK",
                    reason="[SYNTHETIC_UNVALIDATED] Window degraded or incomplete; skipping ML inference",
                ),
                supervisory_team1=SupervisoryTeam1(
                    alert=True,
                    reason_code="DATA_QUALITY_DEGRADED_SYNTHETIC_UNVALIDATED",
                ),
                model=ModelInfo(
                    name="iforest+lightgbm+shap",
                    version="0.1-synthetic-unvalidated",
                ),
            )

        curr_vals = [float(v) for v in window.current_samples_a if v is not None]
        volt_vals = [float(v) for v in window.voltage_samples_v if v is not None]
        spd_vals = [float(v) for v in window.travel_speed_samples_m_s if v is not None]

        curr_mean = float(np.mean(curr_vals))
        volt_mean = float(np.mean(volt_vals))
        spd_mean = float(np.mean(spd_vals))
        gap_width_mm = float(ctx.get("gap_width_mm", 2.0))
        temperature_c = float(ctx.get("temperature_c", 185.0))
        wire_feed_speed_mpm = float(ctx.get("wire_feed_speed_mpm", 5.5))
        linear_velocity_mms = float(ctx.get("linear_velocity_mms", spd_mean * 1000.0))
        tracking_error_mm = float(ctx.get("tracking_error_mm", 0.0))
        defaulted_ctx = [
            key
            for key in ("gap_width_mm", "temperature_c", "wire_feed_speed_mpm", "tracking_error_mm")
            if key not in ctx
        ]

        if_vec = extract_if_vector(curr_vals, volt_vals, gap_width_mm=gap_width_mm)
        anomaly_status, anomaly_score = self._score_iforest(if_vec)

        lgbm_feats = extract_lgbm_features(
            curr_vals,
            volt_vals,
            gap_width_mm=gap_width_mm,
            temperature_c=temperature_c,
            wire_feed_speed_mpm=wire_feed_speed_mpm,
            linear_velocity_mms=linear_velocity_mms,
            tracking_error_mm=tracking_error_mm,
        )
        defect_class, confidence, defect_prob, top_feat, shap_val = self._predict_lgbm_shap(lgbm_feats)
        quality_score = float(np.clip(1.0 - defect_prob, 0.0, 1.0))

        # Step 3: Detect IF (OK/NORMAL) vs LightGBM (UNDERCUT / defect) disagreement without tie-breaker
        disagreement = (anomaly_status == "OK" and defect_class != "GOOD") or (
            anomaly_status == "ANOMALY" and defect_class == "GOOD"
        )
        if disagreement:
            logger.warning(
                "Model disagreement on seq=%d: IsolationForest=%s (score=%.3f) vs LightGBM=%s (prob=%.3f)",
                seq,
                anomaly_status,
                anomaly_score,
                defect_class,
                defect_prob,
            )

        if disagreement:
            reason_code = "SYNTHETIC_UNVALIDATED_MODEL_DISAGREEMENT"
        elif anomaly_status == "ANOMALY":
            reason_code = "SYNTHETIC_UNVALIDATED_ANOMALY"
        else:
            reason_code = "SYNTHETIC_UNVALIDATED"

        recommendation = "ADVISE_PROCESS_CHECK" if anomaly_status == "ANOMALY" else "NO_ADVISORY"
        advisory_reason = (
            f"[SYNTHETIC_UNVALIDATED] IF={anomaly_status} (score={anomaly_score:.3f}), "
            f"LightGBM={defect_class} (p_defect={defect_prob:.3f}), "
            f"top_shap={top_feat} ({shap_val:.3f})"
        )
        if defaulted_ctx:
            advisory_reason += f"; defaulted_context={','.join(defaulted_ctx)}"

        return ProcessFeedback(
            timestamp=window.window_end,
            seq=seq,
            frame_id="robot_base",
            valid=True,
            data_quality=DataQuality(
                status="OK",
                missing_channels=[],
                stale_channels=[],
                window_start=window.window_start,
                window_end=window.window_end,
            ),
            features=Features(
                current_mean_A=curr_mean,
                voltage_mean_V=volt_mean,
                travel_speed_mean_m_s=spd_mean,
                tracking_error_mean_m=tracking_error_mm / 1000.0 if "tracking_error_mm" in ctx else None,
            ),
            anomaly=Anomaly(
                status=anomaly_status,
                score=round(anomaly_score, 4),
                label=defect_class if anomaly_status == "ANOMALY" else "NOMINAL_PROCESS",
                method="isolation_forest",
            ),
            predictions=Predictions(
                quality_score=round(quality_score, 4),
                defect_probability=round(defect_prob, 4),
                seam_offset_m=None,
                uncertainty=round(1.0 - confidence, 4),
                status="PREDICTED",
            ),
            advisory_team4=AdvisoryTeam4(
                recommendation=recommendation,
                reason=advisory_reason,
            ),
            supervisory_team1=SupervisoryTeam1(
                alert=(anomaly_status == "ANOMALY"),
                reason_code=reason_code,
            ),
            model=ModelInfo(
                name="iforest+lightgbm+shap",
                version="0.1-synthetic-unvalidated",
            ),
        )
