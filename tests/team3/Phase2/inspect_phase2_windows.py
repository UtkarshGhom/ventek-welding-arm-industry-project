#!/usr/bin/env python3
"""Read-only per-window diagnostics for Team 3 Phase 2 models."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


sys.dont_write_bytecode = True

CLASS_NAMES = ("GOOD", "BURN_THROUGH", "POROSITY", "UNDERCUT")


class VAE(nn.Module):
    """VAE architecture matching the Phase 2 training notebook."""

    def __init__(self, in_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, in_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.enc(x)
        return self.fc_mu(hidden), self.fc_logvar(hidden)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Expected an object on JSONL line {line_number}.")
                records.append(record)
    if not records:
        raise ValueError(f"No records found in {path}.")
    return records


def cell_state(record: dict[str, Any]) -> dict[str, Any]:
    nested = record.get("cell_state")
    return nested if isinstance(nested, dict) else record


def field(record: dict[str, Any], name: str) -> Any:
    return record.get(name, cell_state(record).get(name))


def numeric_series(record: dict[str, Any], name: str) -> np.ndarray:
    value = field(record, name)
    if value is None:
        raise KeyError(f"Missing required window field: {name}")
    values = np.asarray(value, dtype=np.float32).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"Window field {name} must contain finite values.")
    return values


def load_state(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def import_cnn_definition(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("phase2_cnn_lstm_inspector", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import model definition from {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_models(
    phase2_dir: Path,
) -> tuple[
    Any,
    VAE,
    dict[str, Any],
    float,
    float | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    int,
]:
    vae_metrics = json.loads(
        (phase2_dir / "vae_metrics.json").read_text(encoding="utf-8")
    )
    cnn_metrics = json.loads(
        (phase2_dir / "cnn_lstm_metrics.json").read_text(encoding="utf-8")
    )
    vae_state = load_state(phase2_dir / "vae_phase2.pt")
    cnn_checkpoint = load_state(phase2_dir / "cnn_lstm_phase2.pt")

    seq_len = int(vae_metrics["seq_len"])
    latent_dim = int(vae_metrics["latent_dim"])
    vae = VAE(in_dim=2 * seq_len, latent_dim=latent_dim)
    vae.load_state_dict(vae_state)
    vae.eval()

    cnn_class_names = tuple(cnn_checkpoint["class_names"])
    if cnn_class_names != CLASS_NAMES:
        raise ValueError(
            f"Unexpected CNN class order in checkpoint: {cnn_class_names!r}"
        )
    if cnn_metrics.get("rnn_type") != cnn_checkpoint.get("rnn_type"):
        raise ValueError("CNN metrics and checkpoint specify different RNN types.")

    module = import_cnn_definition(phase2_dir / "phase2_cnn_lstm.py")
    cnn = module.DualBranchCNNRNN(
        num_classes=len(cnn_class_names),
        rnn_type=str(cnn_checkpoint["rnn_type"]),
        use_geometry=bool(cnn_checkpoint["use_geometry"]),
    )
    cnn.load_state_dict(cnn_checkpoint["model_state_dict"])
    cnn.eval()

    norm_mean = np.asarray(vae_metrics["norm_mean"], dtype=np.float32)
    norm_std = np.asarray(vae_metrics["norm_std"], dtype=np.float32)
    if norm_mean.shape != (2,) or norm_std.shape != (2,):
        raise ValueError("VAE norm_mean and norm_std must contain current and voltage stats.")
    if np.any(norm_std <= 0):
        raise ValueError("VAE normalization standard deviations must be positive.")

    threshold = float(vae_metrics["threshold_good_p95_mse"])
    geometry_z_threshold = vae_metrics.get("geometry_z_threshold")
    geometry_mean = vae_metrics.get("geometry_mean")
    geometry_std = vae_metrics.get("geometry_std")
    if geometry_z_threshold is not None and geometry_mean is not None and geometry_std is not None:
        geometry_z_threshold = float(geometry_z_threshold)
        vae_geometry_mean = np.asarray(geometry_mean, dtype=np.float32)
        vae_geometry_std = np.asarray(geometry_std, dtype=np.float32)
        if (
            vae_geometry_mean.shape != (2,)
            or vae_geometry_std.shape != (2,)
            or np.any(vae_geometry_std <= 0)
        ):
            geometry_z_threshold = None
            vae_geometry_mean = None
            vae_geometry_std = None
    else:
        geometry_z_threshold = None
        vae_geometry_mean = None
        vae_geometry_std = None
    return (
        cnn,
        vae,
        cnn_checkpoint,
        threshold,
        geometry_z_threshold,
        vae_geometry_mean,
        vae_geometry_std,
        norm_mean,
        norm_std,
        seq_len,
    )


def score_records(
    records: list[dict[str, Any]],
    phase2_dir: Path,
) -> tuple[list[dict[str, Any]], str, bool]:
    (
        cnn,
        vae,
        checkpoint,
        threshold,
        geometry_z_threshold,
        vae_geometry_mean,
        vae_geometry_std,
        vae_mean,
        vae_std,
        vae_seq_len,
    ) = load_models(phase2_dir)
    seq_len = int(checkpoint.get("window_len", 50))
    if seq_len != vae_seq_len:
        raise ValueError(
            f"CNN window length ({seq_len}) differs from VAE sequence length "
            f"({vae_seq_len})."
        )

    current_mean = float(checkpoint["current_mean"])
    current_std = float(checkpoint["current_std"])
    voltage_mean = float(checkpoint["voltage_mean"])
    voltage_std = float(checkpoint["voltage_std"])
    geometry_mean = np.asarray(checkpoint["geometry_mean"], dtype=np.float32)
    geometry_std = np.asarray(checkpoint["geometry_std"], dtype=np.float32)
    if np.any(geometry_std <= 0):
        raise ValueError("CNN geometry normalization standard deviations must be positive.")

    scored: list[dict[str, Any]] = []
    consecutive_low_conf_windows = 0
    confidence_threshold = 0.70
    low_conf_escalate_windows = 3
    severe_geometry_z_threshold = 5.0
    with torch.no_grad():
        for index, record in enumerate(records):
            current = numeric_series(record, "current_samples_a")
            voltage = numeric_series(record, "voltage_samples_v")
            if current.size != seq_len or voltage.size != seq_len:
                raise ValueError(
                    f"Window {index} must have {seq_len} samples per channel; "
                    f"got current={current.size}, voltage={voltage.size}."
                )

            raw_channels = np.stack((current, voltage), axis=0)
            normalized = (raw_channels - vae_mean[:, None]) / vae_std[:, None]
            vae_input = torch.from_numpy(normalized.reshape(1, -1).copy())
            mu, _ = vae.encode(vae_input)
            reconstruction = vae.dec(mu)
            channel_mse = (
                (reconstruction - vae_input)
                .reshape(1, 2, seq_len)
                .pow(2)
                .mean(dim=2)[0]
            )
            current_mse = float(channel_mse[0].item())
            voltage_mse = float(channel_mse[1].item())
            total_mse = (current_mse + voltage_mse) / 2.0
            gap = numeric_series(record, "gap_width_mm")
            tracking = numeric_series(record, "tracking_error_mm")
            geometry = np.asarray(
                [float(np.mean(gap)), float(np.mean(tracking))],
                dtype=np.float32,
            )
            max_geometry_z = 0.0
            if geometry_z_threshold is not None:
                geometry_z = np.abs(
                    (geometry - vae_geometry_mean) / vae_geometry_std
                )
                max_geometry_z = float(np.max(geometry_z))
            vae_anomaly = (
                total_mse > threshold
                or (
                    geometry_z_threshold is not None
                    and max_geometry_z > geometry_z_threshold
                )
            )
            normalized_current = (current - current_mean) / current_std
            normalized_voltage = (voltage - voltage_mean) / voltage_std
            normalized_geometry = (geometry - geometry_mean) / geometry_std

            current_tensor = torch.from_numpy(normalized_current.reshape(1, -1).copy())
            voltage_tensor = torch.from_numpy(normalized_voltage.reshape(1, -1).copy())
            geometry_tensor = torch.from_numpy(normalized_geometry.reshape(1, -1).copy())
            logits = cnn(
                current_tensor,
                voltage_tensor,
                geometry_tensor if bool(checkpoint["use_geometry"]) else None,
            )
            probabilities = torch.softmax(logits, dim=1)[0]
            predicted_index = int(torch.argmax(probabilities).item())
            prediction = CLASS_NAMES[predicted_index]
            confidence = float(probabilities[predicted_index].item())

            low_confidence = (
                vae_anomaly and confidence < confidence_threshold
            )
            if not vae_anomaly:
                consecutive_low_conf_windows = 0
                effective_class = "NORMAL"
                action_hint = "CONTINUE"
            elif not low_confidence:
                consecutive_low_conf_windows = 0
                effective_class = prediction
                action_hint = (
                    "CONTINUE"
                    if prediction == "NORMAL"
                    else f"COMPENSATE_{prediction}"
                )
            else:
                consecutive_low_conf_windows += 1
                effective_class = "LOW_CONFIDENCE"
                if (
                    consecutive_low_conf_windows >= low_conf_escalate_windows
                    or max_geometry_z >= severe_geometry_z_threshold
                ):
                    action_hint = "SAFE_STOP_REVIEW"
                else:
                    action_hint = "HOLD_AND_MONITOR"

            true_label = str(field(record, "label") or "UNKNOWN").upper()
            cnn_defect = prediction != "GOOD"
            disagreement = vae_anomaly != cnn_defect
            flagged = (
                true_label != "GOOD"
                or vae_anomaly
                or cnn_defect
                or disagreement
                or effective_class == "LOW_CONFIDENCE"
            )
            scored.append(
                {
                    "index": index,
                    "id": record.get("sequence_id", record.get("timestamp_us", index)),
                    "label": true_label,
                    "prediction": prediction,
                    "confidence": confidence,
                    "low_confidence": low_confidence,
                    "effective_class": effective_class,
                    "action_hint": action_hint,
                    "consecutive_low_conf_windows": consecutive_low_conf_windows,
                    "vae_anomaly": vae_anomaly,
                    "total_mse": total_mse,
                    "current_mse": current_mse,
                    "voltage_mse": voltage_mse,
                    "threshold": threshold,
                    "geometry_z_threshold": geometry_z_threshold,
                    "max_geometry_z": max_geometry_z,
                    "gap_mean": float(np.mean(gap)),
                    "gap_max": float(np.max(gap)),
                    "tracking_mean": float(np.mean(tracking)),
                    "tracking_max": float(np.max(tracking)),
                    "geometry_z": normalized_geometry.tolist(),
                    "disagreement": disagreement,
                    "flagged": flagged,
                }
            )
    return scored, str(checkpoint["rnn_type"]).upper(), bool(checkpoint["use_geometry"])


def select_items(
    scored: list[dict[str, Any]],
    limit: int,
    only_flagged: bool,
) -> list[dict[str, Any]]:
    candidates = [
        item for item in scored
        if not only_flagged or item["flagged"]
    ]
    prioritized: list[dict[str, Any]] = []

    def add(item: dict[str, Any]) -> None:
        if item not in prioritized:
            prioritized.append(item)

    if only_flagged:
        high_confidence = next(
            (
                item for item in candidates
                if item["action_hint"].startswith("COMPENSATE_")
            ),
            None,
        )
        if high_confidence is not None:
            add(high_confidence)
        for item in candidates:
            if item["effective_class"] == "LOW_CONFIDENCE":
                add(item)
    else:
        for item in scored:
            if item.get("source_tag") == "[DEMO_LOW_CONF]":
                add(item)
        high_confidence = next(
            (
                item for item in candidates
                if item["action_hint"].startswith("COMPENSATE_")
            ),
            None,
        )
        if high_confidence is not None:
            add(high_confidence)

    for item in candidates:
        if len(prioritized) >= limit:
            break
        add(item)

    return sorted(prioritized[:limit], key=lambda item: item["index"])


def explain(item: dict[str, Any], uses_geometry: bool) -> str:
    reasons: list[str] = []
    if item["vae_anomaly"]:
        dominant = (
            "current"
            if item["current_mse"] >= item["voltage_mse"]
            else "voltage"
        )
        reasons.append(
            f"VAE flagged the window because total reconstruction MSE "
            f"{item['total_mse']:.4f} exceeds threshold "
            f"{item['threshold']:.4f}; {dominant} contributes the larger "
            f"channel error."
        )
    if item["prediction"] != "GOOD":
        reasons.append(
            f"CNN+LSTM predicts {item['prediction']} "
            f"({item['confidence'] * 100:.1f}% confidence)."
        )
    if item["label"] == "UNDERCUT" or item["prediction"] == "UNDERCUT":
        geometry_note = (
            f"geometry z-scores (gap, tracking) are "
            f"{item['geometry_z'][0]:+.2f}, {item['geometry_z'][1]:+.2f}"
            if uses_geometry
            else "the classifier checkpoint has no geometry branch"
        )
        if item["vae_anomaly"]:
            vae_note = (
                "The VAE flagged the sensor signals; it has no geometry input."
            )
        else:
            vae_note = (
                "The VAE remains NORMAL because its current/voltage-only inputs "
                "cannot detect a geometry-only defect."
            )
        reasons.append(f"UNDERCUT depends on geometry: {geometry_note}. {vae_note}")
    if item["disagreement"]:
        cnn_status = "DEFECT" if item["prediction"] != "GOOD" else "GOOD"
        vae_status = "ANOMALY" if item["vae_anomaly"] else "NORMAL"
        reasons.append(
            f"Model disagreement: VAE says {vae_status}, while CNN+LSTM says "
            f"{cnn_status}."
        )
    if item["label"] != "GOOD" and not item["vae_anomaly"] and item["prediction"] == "GOOD":
        reasons.append(
            f"Ground truth is {item['label']}, but neither model flags this window."
        )
    if not reasons:
        reasons.append(
            "Included because the ground-truth label is a defect even though "
            "both model outputs are normal."
        )
    return " ".join(reasons)


def print_item(item: dict[str, Any], uses_geometry: bool) -> None:
    vae_status = "ANOMALY" if item["vae_anomaly"] else "NORMAL"
    print(
        f"Window {item['index']:03d} | ID {item['id']} | "
        f"true={item['label']}"
    )
    print(
        f"  CNN+LSTM: {item['prediction']} "
        f"({item['confidence'] * 100:.2f}% confidence)"
    )
    print(
        f"  VAE: {vae_status} | MSE={item['total_mse']:.5f} "
        f"(threshold={item['threshold']:.5f}) | "
        f"current={item['current_mse']:.5f}, "
        f"voltage={item['voltage_mse']:.5f} | "
        f"max_geometry_z={item['max_geometry_z']:.3f}"
    )
    print(
        f"  Safety: effective_class={item['effective_class']} | "
        f"action_hint={item['action_hint']} | "
        f"low_confidence={item['low_confidence']} | "
        f"consecutive_low_conf_windows="
        f"{item['consecutive_low_conf_windows']}"
    )
    print(
        f"  Geometry: gap_width_mm mean/max="
        f"{item['gap_mean']:.3f}/{item['gap_max']:.3f}; "
        f"tracking_error_mm mean/max="
        f"{item['tracking_mean']:.3f}/{item['tracking_max']:.3f}"
    )
    print(f"  Reason: {explain(item, uses_geometry)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect saved Phase 2 predictions without training or writing files."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=15,
        help="Maximum number of windows to print (default: 15).",
    )
    parser.add_argument(
        "--only-flagged",
        action="store_true",
        help=(
            "Show labeled defects, model flags, VAE/CNN disagreements, "
            "and low-confidence fail-safe windows."
        ),
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    root = repository_root()
    phase2_dir = root / "tests" / "team3" / "phase2"
    primary_records = load_records(
        root / "data" / "mock" / "team3_welding_windows.jsonl"
    )
    demo_records = load_records(
        root / "data" / "mock" / "team3_demo_low_conf_windows.jsonl"
    )
    demo_start_index = len(primary_records)
    records = primary_records + demo_records
    scored, model_name, uses_geometry = score_records(records, phase2_dir)
    for item in scored[demo_start_index:]:
        item["source_tag"] = "[DEMO_LOW_CONF]"

    if args.only_flagged:
        selected = select_items(scored, args.limit, only_flagged=True)
        description = "flagged windows"
    else:
        selected = select_items(scored, args.limit, only_flagged=False)
        description = "windows"

    print(
        f"Phase 2 diagnostic | CNN+{model_name} | "
        f"scored {len(scored)} windows | showing {len(selected)} {description}"
    )
    if not selected:
        print("No matching windows.")
        return
    print()
    for item in selected:
        print_item(item, uses_geometry)
        print()
        print("-" * 80)


if __name__ == "__main__":
    main()
