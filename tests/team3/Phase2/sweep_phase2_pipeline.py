#!/usr/bin/env python3
"""Multi-seed Gaussian-noise sweep for the complete Team 3 Phase 2 pipeline."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

try:
    import torch
except ImportError as exc:
    raise RuntimeError("PyTorch is required for the Phase 2 noise sweep.") from exc


CLASS_NAMES = ("GOOD", "BURN_THROUGH", "POROSITY", "UNDERCUT")
DEFAULT_SIGMAS = (0.0, 0.05, 0.10, 0.15, 0.25, 0.50)
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_pipeline_module() -> Any:
    repo_root = repository_root()
    path = repo_root / "src" / "team3_multimodal" / "phase2_pipeline.py"
    spec = importlib.util.spec_from_file_location("phase2_pipeline_sweep", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import Phase 2 pipeline from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def extract_field(record: dict[str, Any], name: str) -> Any:
    if name in record:
        return record[name]
    cell_state = record.get("cell_state")
    if isinstance(cell_state, dict) and name in cell_state:
        return cell_state[name]
    return None


def binary_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    positive = labels != "GOOD"
    predicted_positive = predictions != "GOOD"
    precision, recall, f1, _ = precision_recall_fscore_support(
        positive,
        predicted_positive,
        average="binary",
        zero_division=0,
    )
    good_mask = labels == "GOOD"
    false_positive = (
        float(np.sum(predicted_positive[good_mask])) / float(np.sum(good_mask))
        if np.any(good_mask)
        else 0.0
    )
    undercut_mask = labels == "UNDERCUT"
    undercut_recall = (
        float(np.sum(predictions[undercut_mask] != "GOOD"))
        / float(np.sum(undercut_mask))
        if np.any(undercut_mask)
        else 0.0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": false_positive,
        "undercut_recall": undercut_recall,
    }


def cnn_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    undercut_mask = labels == "UNDERCUT"
    undercut_recall = (
        float(np.sum(predictions[undercut_mask] == "UNDERCUT"))
        / float(np.sum(undercut_mask))
        if np.any(undercut_mask)
        else 0.0
    )
    return {
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "undercut_recall": undercut_recall,
    }


def latency_summary(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(np.max(arr)),
    }


def aggregate_seed_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in (
        "stage1_precision",
        "stage1_recall",
        "stage1_f1",
        "stage1_fpr",
        "stage1_undercut_recall",
        "stage2_macro_f1",
        "stage2_undercut_recall",
    ):
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        result[f"{key}_mean"] = float(np.mean(values))
        result[f"{key}_std"] = float(np.std(values))
    return result


def run_one_seed(
    pipeline: Any,
    records: list[dict[str, Any]],
    noise_std: float,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    stage1_labels: list[str] = []
    stage1_predictions: list[str] = []
    stage2_labels: list[str] = []
    stage2_predictions: list[str] = []
    latencies: list[float] = []

    vae_std = pipeline.vae_std
    vae_geometry_std = pipeline.vae_geometry_std

    with torch.inference_mode():
        for record in records:
            current = np.asarray(
                extract_field(record, "current_samples_a"),
                dtype=np.float32,
            )
            voltage = np.asarray(
                extract_field(record, "voltage_samples_v"),
                dtype=np.float32,
            )
            gap = float(extract_field(record, "gap_width_mm") or 0.0)
            tracking = float(extract_field(record, "tracking_error_mm") or 0.0)

            if noise_std > 0.0:
                current = (
                    current
                    + rng.normal(0.0, noise_std * float(vae_std[0]), current.shape)
                ).astype(np.float32)
                voltage = (
                    voltage
                    + rng.normal(0.0, noise_std * float(vae_std[1]), voltage.shape)
                ).astype(np.float32)
                if vae_geometry_std is not None:
                    geometry_noise = rng.normal(
                        0.0,
                        noise_std * vae_geometry_std,
                        size=2,
                    )
                    gap += float(geometry_noise[0])
                    tracking += float(geometry_noise[1])

            label = str(extract_field(record, "label") or "UNKNOWN").upper()
            if label not in CLASS_NAMES:
                continue

            started = time.perf_counter()
            prediction = pipeline.predict(
                current_samples=current,
                voltage_samples=voltage,
                geometry={
                    "gap_width_mm": gap,
                    "tracking_error_mm": tracking,
                },
            )
            latencies.append((time.perf_counter() - started) * 1000.0)

            stage1_labels.append(label)
            stage1_predictions.append(
                "DEFECT" if prediction["is_anomaly"] else "GOOD"
            )
            stage2_labels.append(label)
            stage2_predictions.append(str(prediction["defect_class"]).upper())

    stage1_label_array = np.asarray(stage1_labels)
    stage1_prediction_array = np.asarray(stage1_predictions)
    stage1 = binary_metrics(stage1_label_array, stage1_prediction_array)

    stage2_label_array = np.asarray(stage2_labels)
    stage2_prediction_array = np.asarray(stage2_predictions)
    stage2 = cnn_metrics(stage2_label_array, stage2_prediction_array)

    return {
        "stage1_precision": stage1["precision"],
        "stage1_recall": stage1["recall"],
        "stage1_f1": stage1["f1"],
        "stage1_fpr": stage1["fpr"],
        "stage1_undercut_recall": stage1["undercut_recall"],
        "stage2_macro_f1": stage2["macro_f1"],
        "stage2_undercut_recall": stage2["undercut_recall"],
        "latencies_ms": latencies,
    }


def run_checkpoint_sweep(
    pipeline_module: Any,
    phase2_dir: Path,
    records: list[dict[str, Any]],
    checkpoint_name: str,
    sigmas: list[float],
    seeds: list[int],
) -> dict[str, Any]:
    pipeline = pipeline_module.Phase2InferencePipeline(
        model_dir=phase2_dir,
        device="cpu",
        cnn_checkpoint_name=checkpoint_name,
    )
    pipeline.cnn_lstm.eval()

    sweep: list[dict[str, Any]] = []
    for sigma in sigmas:
        seed_rows: list[dict[str, Any]] = []
        latency_samples: list[float] = []
        for seed in seeds:
            row = run_one_seed(pipeline, records, sigma, seed)
            seed_rows.append(row)
            latency_samples.extend(row["latencies_ms"])

        aggregate = aggregate_seed_metrics(seed_rows)
        aggregate.update(
            {
                "sigma": sigma,
                "latency": latency_summary(latency_samples),
            }
        )
        sweep.append(aggregate)

    return {
        "checkpoint": checkpoint_name,
        "rnn_type": "lstm",
        "use_geometry": True,
        "data_source": "MOCK_SIMULATED",
        "n_windows": len(records),
        "sigmas": sigmas,
        "seeds": seeds,
        "noise_sweep": sweep,
    }


def save_plot(
    results: dict[str, Any],
    output_path: Path,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping noise-sweep PNG.")
        return False

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    checkpoint_rows = [
        (name, result)
        for name, result in results["checkpoints"].items()
    ]

    metric_specs = (
        (
            axes[0, 0],
            "stage1_f1_mean",
            "stage1_f1_std",
            "Stage 1 VAE F1",
        ),
        (
            axes[0, 1],
            "stage1_undercut_recall_mean",
            "stage1_undercut_recall_std",
            "Stage 1 UNDERCUT Recall",
        ),
        (
            axes[1, 0],
            "stage2_macro_f1_mean",
            "stage2_macro_f1_std",
            "Stage 2 CNN+LSTM Macro-F1",
        ),
        (
            axes[1, 1],
            "latency_mean_ms",
            None,
            "End-to-end Mean Latency",
        ),
    )

    for ax, mean_key, std_key, title in metric_specs:
        for name, result in checkpoint_rows:
            sweep = result["noise_sweep"]
            sigmas = [row["sigma"] for row in sweep]
            if mean_key == "latency_mean_ms":
                values = [row["latency"]["mean_ms"] for row in sweep]
                ax.plot(sigmas, values, marker="o", label=name)
            else:
                values = np.asarray([row[mean_key] for row in sweep])
                stds = (
                    np.asarray([row[std_key] for row in sweep])
                    if std_key is not None
                    else None
                )
                ax.plot(sigmas, values, marker="o", label=name)
                if stds is not None:
                    ax.fill_between(
                        sigmas,
                        np.maximum(values - stds, 0.0),
                        np.minimum(values + stds, 1.0),
                        alpha=0.15,
                    )
        ax.set_title(title)
        ax.set_xlabel("Gaussian Noise Sigma")
        if mean_key == "latency_mean_ms":
            ax.set_ylabel("Milliseconds")
        else:
            ax.set_ylabel("Score")
            ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved noise-sweep plot: {output_path}")
    return True


def print_markdown(results: dict[str, Any]) -> None:
    for name, result in results["checkpoints"].items():
        print(f"\n### {name}")
        print(
            "| Sigma | Stage 1 Precision | Stage 1 Recall | Stage 1 F1 | "
            "Stage 1 FPR | Stage 1 UNDERCUT | Stage 2 Macro-F1 | "
            "Stage 2 UNDERCUT | Latency mean/p95/max ms |"
        )
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in result["noise_sweep"]:
            latency = row["latency"]
            print(
                f"| {row['sigma']:.2f} "
                f"| {row['stage1_precision_mean']:.4f}"
                f"| {row['stage1_recall_mean']:.4f}"
                f"| {row['stage1_f1_mean']:.4f}"
                f"| {row['stage1_fpr_mean']:.4f}"
                f"| {row['stage1_undercut_recall_mean']:.4f}"
                f"| {row['stage2_macro_f1_mean']:.4f}"
                f"| {row['stage2_undercut_recall_mean']:.4f}"
                f"| {latency['mean_ms']:.3f}/{latency['p95_ms']:.3f}/"
                f"{latency['max_ms']:.3f} |"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a multi-seed full-pipeline Phase 2 noise sweep."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Mock JSONL dataset (defaults to data/mock/team3_welding_windows.jsonl).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Baseline CNN+LSTM checkpoint.",
    )
    parser.add_argument(
        "--compare-checkpoint",
        type=Path,
        default=None,
        help="Optional augmented CNN+LSTM checkpoint.",
    )
    parser.add_argument(
        "--sigmas",
        type=float,
        nargs="+",
        default=list(DEFAULT_SIGMAS),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Structured JSON output path.",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Plot output path.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    phase2_dir = Path(__file__).resolve().parent
    repo_root = repository_root()
    data_path = (
        args.data
        if args.data is not None
        else repo_root / "data" / "mock" / "team3_welding_windows.jsonl"
    )
    baseline_checkpoint = (
        args.checkpoint
        if args.checkpoint is not None
        else phase2_dir / "cnn_lstm_phase2.pt"
    )
    compare_checkpoint = args.compare_checkpoint
    if compare_checkpoint is None:
        optional_aug = phase2_dir / "cnn_lstm_phase2_aug.pt"
        if optional_aug.is_file():
            compare_checkpoint = optional_aug

    if not all(sigma >= 0.0 for sigma in args.sigmas):
        raise ValueError("Noise sigma values must be non-negative.")
    if not args.seeds:
        raise ValueError("At least one seed is required.")

    records = load_records(data_path)
    pipeline_module = load_pipeline_module()
    checkpoints: dict[str, Any] = {}

    baseline_name = "baseline"
    checkpoints[baseline_name] = run_checkpoint_sweep(
        pipeline_module,
        phase2_dir,
        records,
        baseline_checkpoint.name,
        list(args.sigmas),
        list(args.seeds),
    )

    if compare_checkpoint is not None:
        compare_name = "augmented"
        checkpoints[compare_name] = run_checkpoint_sweep(
            pipeline_module,
            phase2_dir,
            records,
            compare_checkpoint.name,
            list(args.sigmas),
            list(args.seeds),
        )

    results = {
        "dataset": str(data_path.relative_to(repo_root))
        if data_path.is_relative_to(repo_root)
        else str(data_path),
        "window_count": len(records),
        "cpu_only": True,
        "noise_model": (
            "Gaussian sensor and geometry noise scaled by each active "
            "Phase 2 normalization standard deviation"
        ),
        "seeds": list(args.seeds),
        "checkpoints": checkpoints,
    }

    output_path = args.output or phase2_dir / "phase2_noise_sweep.json"
    plot_path = args.plot or phase2_dir / "phase2_noise_sweep.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved structured noise sweep: {output_path}")

    save_plot(results, plot_path)
    print_markdown(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
