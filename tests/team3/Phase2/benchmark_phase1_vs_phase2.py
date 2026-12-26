#!/usr/bin/env python3
"""Benchmark Phase 1 and Phase 2 models on the Team 3 mock dataset."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)


CLASS_NAMES = ("GOOD", "BURN_THROUGH", "POROSITY", "UNDERCUT")
LATENCY_BUDGET_MS = 50.0


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                records.append(json.loads(line))
    return records


def latency_summary(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)) if arr.size else 0.0,
        "p95_ms": float(np.percentile(arr, 95)) if arr.size else 0.0,
        "max_ms": float(np.max(arr)) if arr.size else 0.0,
    }


def binary_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    positive = labels != "GOOD"
    predicted_positive = predictions != "GOOD"
    precision, recall, f1, _ = precision_recall_fscore_support(
        positive, predicted_positive, average="binary", zero_division=0
    )
    good_mask = labels == "GOOD"
    false_positive = (
        float(np.sum(predicted_positive[good_mask])) / float(np.sum(good_mask))
        if np.any(good_mask)
        else 0.0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(false_positive),
    }


def classification_metrics(
    labels: np.ndarray, predictions: np.ndarray
) -> dict[str, Any]:
    _, _, per_class_f1, supports = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(CLASS_NAMES),
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "per_class_f1": {
            name: float(per_class_f1[idx])
            for idx, name in enumerate(CLASS_NAMES)
        },
        "per_class_support": {
            name: int(supports[idx])
            for idx, name in enumerate(CLASS_NAMES)
        },
    }


def import_phase1(team3_dir: Path) -> tuple[Any, Any, Any | None]:
    sys.path.insert(0, str(team3_dir))
    from anomaly_iforest import WeldingAnomalyDetector
    from defect_lgbm import DefectClassifier, extract_features, load_jsonl_dataset

    lgbm_module = DefectClassifier
    lgbm_helpers = (extract_features, load_jsonl_dataset)
    return WeldingAnomalyDetector, lgbm_module, lgbm_helpers


def evaluate_phase1_iforest(
    team3_dir: Path, records: list[dict[str, Any]]
) -> dict[str, Any]:
    detector_class, _, _ = import_phase1(team3_dir)
    detector = detector_class(contamination=0.05, random_state=42, n_estimators=100)
    detector.fit_normal_windows(records)

    labels = np.asarray([str(record.get("label", "GOOD")).upper() for record in records])
    predictions: list[str] = []
    latencies: list[float] = []
    for record in records:
        result = detector.score_window(record)
        predictions.append("DEFECT" if result["anomaly_flag"] else "GOOD")
        latencies.append(result["latency_ms"])
    prediction_array = np.asarray(predictions)
    metrics = binary_metrics(labels, prediction_array)
    metrics["latency"] = latency_summary(latencies)
    return metrics


def evaluate_phase1_lgbm(
    team3_dir: Path, data_path: Path, records: list[dict[str, Any]]
) -> dict[str, Any] | None:
    _, _, helpers = import_phase1(team3_dir)
    if helpers is None:
        return None
    extract_features, load_jsonl_dataset = helpers
    features, labels = load_jsonl_dataset(data_path)
    _, classifier_class, _ = import_phase1(team3_dir)
    classifier = classifier_class(features, labels)

    predictions: list[str] = []
    latencies: list[float] = []
    for record in records:
        row = features.iloc[[0]].copy()
        row_features = extract_features(record)
        for column in features.columns:
            row.iloc[0, row.columns.get_loc(column)] = row_features[column]
        start = time.perf_counter()
        predicted = str(classifier.model.predict(row)[0])
        latencies.append((time.perf_counter() - start) * 1000.0)
        predictions.append(predicted)

    expected = np.asarray(labels)
    actual = np.asarray(
        [str(record.get("label", "UNKNOWN")).upper() for record in records]
    )
    metrics = classification_metrics(actual, np.asarray(predictions))
    metrics["latency"] = latency_summary(latencies)
    return metrics


def load_module(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def torch_load(path: Path, torch: Any) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def evaluate_vae(
    phase2_dir: Path, records: list[dict[str, Any]]
) -> dict[str, Any]:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to benchmark Phase 2") from exc

    metrics_path = phase2_dir / "vae_metrics.json"
    checkpoint_path = phase2_dir / "vae_phase2.pt"
    notebook_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    class VAE(nn.Module):
        def __init__(self, in_dim: int, latent_dim: int = 8) -> None:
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

        def encode(self, x: Any) -> tuple[Any, Any]:
            h = self.enc(x)
            return self.fc_mu(h), self.fc_logvar(h)

    seq_len = int(notebook_metrics["seq_len"])
    latent_dim = int(notebook_metrics["latent_dim"])
    model = VAE(2 * seq_len, latent_dim)
    model.load_state_dict(torch_load(checkpoint_path, torch))
    model.cpu().eval()

    mean = np.asarray(notebook_metrics["norm_mean"], dtype=np.float32)
    std = np.asarray(notebook_metrics["norm_std"], dtype=np.float32)
    threshold = float(notebook_metrics["threshold_good_p95_mse"])
    geometry_z_threshold = notebook_metrics.get("geometry_z_threshold")
    geometry_mean = notebook_metrics.get("geometry_mean")
    geometry_std = notebook_metrics.get("geometry_std")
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
    labels: list[str] = []
    predictions: list[str] = []
    latencies: list[float] = []
    missed_under_cut: list[int] = []

    with torch.no_grad():
        for index, record in enumerate(records):
            current = np.asarray(record["current_samples_a"], dtype=np.float32)
            voltage = np.asarray(record["voltage_samples_v"], dtype=np.float32)
            if len(current) < seq_len:
                current = np.pad(current, (0, seq_len - len(current)), mode="edge")
            if len(voltage) < seq_len:
                voltage = np.pad(voltage, (0, seq_len - len(voltage)), mode="edge")
            window = np.stack(
                [current[-seq_len:], voltage[-seq_len:]], axis=0
            )
            normalized = (window - mean[:, None]) / std[:, None]
            x = torch.from_numpy(normalized.reshape(1, -1).copy())

            start = time.perf_counter()
            mu, _ = model.encode(x)
            recon = model.dec(mu)
            mse = torch.mean((recon - x).pow(2), dim=1).item()
            latencies.append((time.perf_counter() - start) * 1000.0)

            label = str(record.get("label", "UNKNOWN")).upper()
            labels.append(label)
            max_geometry_z = 0.0
            if geometry_z_threshold is not None:
                geometry_values = np.asarray(
                    [
                        record.get("gap_width_mm", 0.0),
                        record.get("tracking_error_mm", 0.0),
                    ],
                    dtype=np.float32,
                )
                geometry_z = np.abs(
                    (geometry_values - vae_geometry_mean) / vae_geometry_std
                )
                max_geometry_z = float(np.max(geometry_z))
            predicted = (
                "DEFECT"
                if mse > threshold
                or (
                    geometry_z_threshold is not None
                    and max_geometry_z > geometry_z_threshold
                )
                else "GOOD"
            )
            predictions.append(predicted)
            if label == "UNDERCUT" and predicted == "GOOD":
                missed_under_cut.append(index)

    label_array = np.asarray(labels)
    pred_array = np.asarray(predictions)
    result = binary_metrics(label_array, pred_array)
    result["latency"] = latency_summary(latencies)
    result["pt_file_kb"] = round(checkpoint_path.stat().st_size / 1024.0, 2)
    result["missed_under_cut_windows"] = missed_under_cut
    result["threshold"] = threshold
    result["_latency_samples_ms"] = latencies
    return result


def evaluate_cnn_lstm(
    phase2_dir: Path, records: list[dict[str, Any]]
) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to benchmark Phase 2") from exc

    module = load_module(
        "phase2_cnn_lstm_benchmark",
        phase2_dir / "phase2_cnn_lstm.py",
    )
    checkpoint_path = phase2_dir / "cnn_lstm_phase2.pt"
    metrics_path = phase2_dir / "cnn_lstm_metrics.json"
    checkpoint = torch_load(checkpoint_path, torch)
    metrics_json = json.loads(metrics_path.read_text(encoding="utf-8"))

    model = module.DualBranchCNNRNN(
        num_classes=len(CLASS_NAMES),
        rnn_type=str(checkpoint["rnn_type"]),
        use_geometry=bool(checkpoint["use_geometry"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.cpu().eval()

    current_mean = float(checkpoint["current_mean"])
    current_std = float(checkpoint["current_std"])
    voltage_mean = float(checkpoint["voltage_mean"])
    voltage_std = float(checkpoint["voltage_std"])
    geometry_mean = np.asarray(checkpoint["geometry_mean"], dtype=np.float32)
    geometry_std = np.asarray(checkpoint["geometry_std"], dtype=np.float32)

    labels: list[str] = []
    predictions: list[str] = []
    latencies: list[float] = []
    with torch.no_grad():
        for record in records:
            current = (np.asarray(record["current_samples_a"], dtype=np.float32)
                       - current_mean) / current_std
            voltage = (np.asarray(record["voltage_samples_v"], dtype=np.float32)
                       - voltage_mean) / voltage_std
            geometry = (
                np.asarray(
                    [record.get("gap_width_mm", 0.0),
                     record.get("tracking_error_mm", 0.0)],
                    dtype=np.float32,
                )
                - geometry_mean
            ) / geometry_std

            current_tensor = torch.from_numpy(current.reshape(1, -1).copy())
            voltage_tensor = torch.from_numpy(voltage.reshape(1, -1).copy())
            geometry_tensor = torch.from_numpy(geometry.reshape(1, -1).copy())
            start = time.perf_counter()
            logits = model(current_tensor, voltage_tensor, geometry_tensor)
            predicted_idx = int(torch.argmax(logits, dim=1).item())
            latencies.append((time.perf_counter() - start) * 1000.0)
            labels.append(str(record["label"]).upper())
            predictions.append(CLASS_NAMES[predicted_idx])

    result = classification_metrics(
        np.asarray(labels), np.asarray(predictions)
    )
    result["latency"] = latency_summary(latencies)
    result["pt_file_kb"] = round(checkpoint_path.stat().st_size / 1024.0, 2)
    result["reported_metrics"] = {
        "accuracy": metrics_json.get("accuracy"),
        "macro_f1": metrics_json.get("macro_f1"),
    }
    result["_latency_samples_ms"] = latencies
    return result


def markdown_table(results: dict[str, Any]) -> str:
    rows = [
        "| Model | Task | Accuracy/Precision | Recall/Macro-F1 | F1 | FPR | Latency mean/p95/max ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    p1 = results["phase1"]["isolation_forest"]
    rows.append(
        "| Phase 1 Isolation Forest | Binary anomaly | "
        f"{p1['precision']:.4f} | {p1['recall']:.4f} | {p1['f1']:.4f} | "
        f"{p1['fpr']:.4f} | "
        f"{p1['latency']['mean_ms']:.3f}/{p1['latency']['p95_ms']:.3f}/"
        f"{p1['latency']['max_ms']:.3f} |"
    )
    lgbm = results["phase1"]["lightgbm"]
    if lgbm is None:
        rows.append(
            "| Phase 1 LightGBM | 4-class | unavailable | unavailable | unavailable | "
            "unavailable | unavailable |"
        )
    else:
        rows.append(
            "| Phase 1 LightGBM | 4-class | "
            f"{lgbm['accuracy']:.4f} | {lgbm['macro_f1']:.4f} | "
            f"per-class available | n/a | "
            f"{lgbm['latency']['mean_ms']:.3f}/{lgbm['latency']['p95_ms']:.3f}/"
            f"{lgbm['latency']['max_ms']:.3f} |"
        )

    vae = results["phase2"]["vae"]
    if "latency" not in vae:
        rows.append(
            "| Phase 2 VAE | Binary anomaly | unavailable | unavailable | "
            "unavailable | unavailable | unavailable |"
        )
    else:
        rows.append(
            "| Phase 2 VAE | Binary anomaly | "
            f"{vae['precision']:.4f} | {vae['recall']:.4f} | {vae['f1']:.4f} | "
            f"{vae['fpr']:.4f} | "
            f"{vae['latency']['mean_ms']:.3f}/{vae['latency']['p95_ms']:.3f}/"
            f"{vae['latency']['max_ms']:.3f} |"
        )
    cnn = results["phase2"]["cnn_lstm"]
    if "latency" not in cnn:
        rows.append(
            "| Phase 2 CNN+LSTM | 4-class | unavailable | unavailable | "
            "unavailable | n/a | unavailable |"
        )
    else:
        rows.append(
            "| Phase 2 CNN+LSTM | 4-class | "
            f"{cnn['accuracy']:.4f} | {cnn['macro_f1']:.4f} | "
            "per-class available | n/a | "
            f"{cnn['latency']['mean_ms']:.3f}/{cnn['latency']['p95_ms']:.3f}/"
            f"{cnn['latency']['max_ms']:.3f} |"
        )
    combined = results["combined_phase2"]["latency"]
    if "mean_ms" not in combined:
        rows.append(
            "| Phase 2 Combined | End-to-end | n/a | n/a | n/a | n/a | "
            f"{combined.get('status', 'unavailable')} |"
        )
    else:
        rows.append(
            "| Phase 2 Combined | End-to-end | n/a | n/a | n/a | n/a | "
            f"{combined['mean_ms']:.3f}/{combined['p95_ms']:.3f}/"
            f"{combined['max_ms']:.3f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Team 3 Phase 1 and Phase 2 models."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Number of single-window latency samples (default: 100).",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    root = repo_root()
    team3_dir = root / "tests" / "team3" / "phase1"
    phase2_dir = root / "tests" / "team3" / "Phase2"
    data_path = root / "data" / "mock" / "team3_welding_windows.jsonl"
    records = load_records(data_path)

    try:
        vae = evaluate_vae(phase2_dir, records)
        cnn = evaluate_cnn_lstm(phase2_dir, records)
        combined_samples = [
            vae_latency + cnn_latency
            for vae_latency, cnn_latency in zip(
                vae["_latency_samples_ms"],
                cnn["_latency_samples_ms"],
            )
        ]
        combined_latency_stats = latency_summary(combined_samples)
        combined_latency = {
            "mean_ms": combined_latency_stats["mean_ms"],
            "p95_ms": combined_latency_stats["p95_ms"],
            "max_ms": combined_latency_stats["max_ms"],
            "target_ms": LATENCY_BUDGET_MS,
            "mean_pass": combined_latency_stats["mean_ms"] < LATENCY_BUDGET_MS,
            "p95_pass": combined_latency_stats["p95_ms"] < LATENCY_BUDGET_MS,
            "status": "PASS"
            if combined_latency_stats["p95_ms"] < LATENCY_BUDGET_MS
            else "FAIL",
        }
    except RuntimeError as exc:
        vae = {"status": "unavailable", "reason": str(exc)}
        cnn = {"status": "unavailable", "reason": str(exc)}
        combined_latency = {
            "status": "UNAVAILABLE",
            "target_ms": LATENCY_BUDGET_MS,
            "reason": str(exc),
        }

    # Run Torch before loading LightGBM's native runtime to avoid OpenMP
    # runtime conflicts on some CPU environments.
    phase1_iforest = evaluate_phase1_iforest(team3_dir, records)
    try:
        phase1_lgbm = evaluate_phase1_lgbm(team3_dir, data_path, records)
    except (ImportError, RuntimeError) as exc:
        phase1_lgbm = {"status": "unavailable", "reason": str(exc)}

    results: dict[str, Any] = {
        "dataset": str(data_path.relative_to(root)),
        "window_count": len(records),
        "cpu_only": True,
        "phase1": {
            "isolation_forest": phase1_iforest,
            "lightgbm": phase1_lgbm,
        },
        "phase2": {
            "vae": vae,
            "cnn_lstm": cnn,
        },
        "combined_phase2": {
            "latency": combined_latency,
        },
    }

    output_path = phase2_dir / "benchmark_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(markdown_table(results))
    print(f"\nStructured results: {output_path.relative_to(root)}")


if __name__ == "__main__":
    main()
