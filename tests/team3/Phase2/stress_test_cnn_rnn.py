#!/usr/bin/env python3
"""Stress & robustness tests for Phase 2 Dual-Branch CNN + LSTM/GRU checkpoints.

Evaluates a trained checkpoint (default: ``tests/team3/Phase2/cnn_lstm_phase2.pt``)
on ``data/mock/team3_welding_windows.jsonl`` across:
1. Multi-seed Gaussian noise sweep on normalized inputs.
2. Sensor channel dropout tests (zeroing out current, voltage, or geometry).
3. CPU per-window (``batch_size=1``) inference latency vs. ``< 50 ms`` budget.

Saves ``tests/team3/Phase2/stress_test_metrics.json`` and (if ``matplotlib`` is
installed) ``tests/team3/Phase2/stress_test_noise_curve.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch

try:
    from .phase2_cnn_lstm import (
        CLASS_NAMES,
        GEOMETRY_DIM,
        SAMPLES_PER_WINDOW,
        DualBranchCNNRNN,
        benchmark_cpu_latency,
        load_welding_jsonl,
        standardize_channel,
        standardize_vector,
    )
except ImportError:
    from phase2_cnn_lstm import (
        CLASS_NAMES,
        GEOMETRY_DIM,
        SAMPLES_PER_WINDOW,
        DualBranchCNNRNN,
        benchmark_cpu_latency,
        load_welding_jsonl,
        standardize_channel,
        standardize_vector,
    )


DEFAULT_SIGMAS: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
DEFAULT_NUM_SEEDS: int = 5
UNDERCUT_IDX: int = CLASS_NAMES.index("UNDERCUT")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute Accuracy, Macro-F1, and UNDERCUT recall."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    undercut_mask = y_true == UNDERCUT_IDX
    denom = int(np.sum(undercut_mask))
    if denom > 0:
        undercut_recall = float(np.sum(y_pred[undercut_mask] == UNDERCUT_IDX) / denom)
    else:
        undercut_recall = 0.0

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "undercut_recall": undercut_recall,
    }


@torch.no_grad()
def evaluate_tensors(
    model: DualBranchCNNRNN,
    cur_norm: np.ndarray,
    vol_norm: np.ndarray,
    geom_norm: np.ndarray | None,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Run CPU forward pass on normalized numpy arrays and return metrics."""
    model.eval()
    cur_t = torch.from_numpy(cur_norm.astype(np.float32))
    vol_t = torch.from_numpy(vol_norm.astype(np.float32))
    geom_t = (
        torch.from_numpy(geom_norm.astype(np.float32))
        if geom_norm is not None
        else None
    )
    logits = model(cur_t, vol_t, geom_t)
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    return compute_metrics(y_true, preds)


def load_checkpoint_model(
    weights_path: Path,
    rnn_type_override: str | None = None,
) -> tuple[DualBranchCNNRNN, dict[str, Any]]:
    """Load DualBranchCNNRNN and metadata from a Phase 2 checkpoint."""
    checkpoint: dict[str, Any] = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict: dict[str, torch.Tensor] = checkpoint["model_state_dict"]
    rnn_type = str(rnn_type_override or checkpoint.get("rnn_type", "lstm")).lower()
    class_names = tuple(checkpoint.get("class_names", CLASS_NAMES))

    has_geom_keys = any(k.startswith("geometry_branch.") for k in state_dict.keys())
    use_geometry = bool(checkpoint.get("use_geometry", has_geom_keys))

    model = DualBranchCNNRNN(
        num_classes=len(class_names),
        rnn_type=rnn_type,
        use_geometry=use_geometry,
    )
    model.load_state_dict(state_dict)
    model.eval()

    meta = {
        "rnn_type": rnn_type,
        "use_geometry": use_geometry,
        "class_names": list(class_names),
        "window_len": int(checkpoint.get("window_len", SAMPLES_PER_WINDOW)),
        "current_mean": float(checkpoint.get("current_mean", 0.0)),
        "current_std": float(checkpoint.get("current_std", 1.0)),
        "voltage_mean": float(checkpoint.get("voltage_mean", 0.0)),
        "voltage_std": float(checkpoint.get("voltage_std", 1.0)),
        "geometry_mean": np.asarray(
            checkpoint.get("geometry_mean", [0.0] * GEOMETRY_DIM),
            dtype=np.float32,
        ),
        "geometry_std": np.asarray(
            checkpoint.get("geometry_std", [1.0] * GEOMETRY_DIM),
            dtype=np.float32,
        ),
    }
    return model, meta


def run_noise_sweep(
    model: DualBranchCNNRNN,
    cur_norm: np.ndarray,
    vol_norm: np.ndarray,
    geom_norm: np.ndarray | None,
    y_true: np.ndarray,
    sigmas: list[float],
    seeds: list[int],
) -> list[dict[str, Any]]:
    """Run multi-seed Gaussian noise sweep on normalized model inputs."""
    sweep_results: list[dict[str, Any]] = []
    for sigma in sigmas:
        per_seed: list[dict[str, float]] = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            if sigma > 0.0:
                cur_noisy = cur_norm + rng.normal(
                    0.0, sigma, size=cur_norm.shape
                ).astype(np.float32)
                vol_noisy = vol_norm + rng.normal(
                    0.0, sigma, size=vol_norm.shape
                ).astype(np.float32)
                geom_noisy = (
                    geom_norm
                    + rng.normal(0.0, sigma, size=geom_norm.shape).astype(np.float32)
                    if geom_norm is not None
                    else None
                )
            else:
                cur_noisy = cur_norm
                vol_noisy = vol_norm
                geom_noisy = geom_norm

            per_seed.append(
                evaluate_tensors(model, cur_noisy, vol_noisy, geom_noisy, y_true)
            )

        accs = np.asarray([m["accuracy"] for m in per_seed], dtype=np.float64)
        f1s = np.asarray([m["macro_f1"] for m in per_seed], dtype=np.float64)
        und = np.asarray([m["undercut_recall"] for m in per_seed], dtype=np.float64)

        sweep_results.append(
            {
                "sigma": float(sigma),
                "n_seeds": len(seeds),
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_std": float(np.std(accs)),
                "macro_f1_mean": float(np.mean(f1s)),
                "macro_f1_std": float(np.std(f1s)),
                "undercut_recall_mean": float(np.mean(und)),
                "undercut_recall_std": float(np.std(und)),
                "per_seed": per_seed,
            }
        )
    return sweep_results


def run_channel_dropout_tests(
    model: DualBranchCNNRNN,
    cur_norm: np.ndarray,
    vol_norm: np.ndarray,
    geom_norm: np.ndarray | None,
    y_true: np.ndarray,
) -> dict[str, Any]:
    """Evaluate robustness when each normalized sensor channel is zeroed out."""
    zeros_cur = np.zeros_like(cur_norm, dtype=np.float32)
    zeros_vol = np.zeros_like(vol_norm, dtype=np.float32)

    results: dict[str, Any] = {
        "baseline": evaluate_tensors(model, cur_norm, vol_norm, geom_norm, y_true),
        "drop_current": evaluate_tensors(
            model, zeros_cur, vol_norm, geom_norm, y_true
        ),
        "drop_voltage": evaluate_tensors(
            model, cur_norm, zeros_vol, geom_norm, y_true
        ),
    }

    if geom_norm is not None:
        zeros_geom = np.zeros_like(geom_norm, dtype=np.float32)
        results["drop_geometry"] = evaluate_tensors(
            model, cur_norm, vol_norm, zeros_geom, y_true
        )
    else:
        results["drop_geometry"] = {
            "skipped": True,
            "reason": "Checkpoint has use_geometry=False.",
        }

    return results


def save_noise_curve_plot(
    sweep_results: list[dict[str, Any]],
    out_path: Path,
    title: str,
) -> bool:
    """Save Gaussian noise robustness curve if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping stress test noise curve PNG.")
        return False

    sigmas = np.asarray([r["sigma"] for r in sweep_results], dtype=np.float64)
    acc_mean = np.asarray([r["accuracy_mean"] for r in sweep_results], dtype=np.float64)
    acc_std = np.asarray([r["accuracy_std"] for r in sweep_results], dtype=np.float64)
    f1_mean = np.asarray([r["macro_f1_mean"] for r in sweep_results], dtype=np.float64)
    f1_std = np.asarray([r["macro_f1_std"] for r in sweep_results], dtype=np.float64)
    und_mean = np.asarray(
        [r["undercut_recall_mean"] for r in sweep_results], dtype=np.float64
    )
    und_std = np.asarray(
        [r["undercut_recall_std"] for r in sweep_results], dtype=np.float64
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sigmas, acc_mean, marker="o", label="Accuracy")
    ax.fill_between(sigmas, acc_mean - acc_std, acc_mean + acc_std, alpha=0.15)

    ax.plot(sigmas, f1_mean, marker="s", label="Macro-F1")
    ax.fill_between(sigmas, f1_mean - f1_std, f1_mean + f1_std, alpha=0.15)

    ax.plot(sigmas, und_mean, marker="^", label="UNDERCUT Recall")
    ax.fill_between(sigmas, und_mean - und_std, und_mean + und_std, alpha=0.15)

    ax.set_xlabel("Gaussian Noise Sigma (normalized units)")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved robustness curve: {out_path}")
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Gaussian noise and channel-dropout stress tests on a locked "
            "Phase 2 Dual-Branch CNN + LSTM/GRU checkpoint."
        )
    )
    parser.add_argument(
        "--weights",
        "--checkpoint",
        dest="weights",
        type=Path,
        default=None,
        help="Path to checkpoint (defaults to tests/team3/Phase2/cnn_lstm_phase2.pt).",
    )
    parser.add_argument(
        "--compare-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional second (augmented) checkpoint to compare side-by-side "
            "against --checkpoint and save stress_test_baseline_vs_aug.png."
        ),
    )
    parser.add_argument(
        "--rnn-type",
        choices=("lstm", "gru"),
        default=None,
        help="Optional override for RNN backbone type (defaults to checkpoint metadata).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to team3_welding_windows.jsonl (defaults to repo data/mock/).",
    )
    parser.add_argument(
        "--sigmas",
        type=float,
        nargs="+",
        default=list(DEFAULT_SIGMAS),
        help="Gaussian noise sigma values on normalized inputs.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=DEFAULT_NUM_SEEDS,
        help="Number of random seeds per sigma level.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=42,
        help="Starting seed for multi-seed Gaussian noise sweep.",
    )
    return parser


def save_comparison_plot(
    baseline_sweep: list[dict[str, Any]],
    aug_sweep: list[dict[str, Any]],
    baseline_dropout: dict[str, Any],
    aug_dropout: dict[str, Any],
    out_path: Path,
    baseline_label: str = "Baseline",
    aug_label: str = "Augmented",
) -> bool:
    """Save side-by-side baseline vs. augmented robustness comparison figure."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping comparison PNG.")
        return False

    sigmas = np.asarray([r["sigma"] for r in baseline_sweep], dtype=np.float64)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    metrics_spec = (
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("undercut_recall", "UNDERCUT Recall"),
    )
    for ax, (key, label) in zip(axes[:2], metrics_spec[:2]):
        b_mean = np.asarray([r[f"{key}_mean"] for r in baseline_sweep])
        b_std = np.asarray([r[f"{key}_std"] for r in baseline_sweep])
        a_mean = np.asarray([r[f"{key}_mean"] for r in aug_sweep])
        a_std = np.asarray([r[f"{key}_std"] for r in aug_sweep])

        ax.plot(sigmas, b_mean, marker="o", label=baseline_label)
        ax.fill_between(sigmas, b_mean - b_std, b_mean + b_std, alpha=0.15)
        ax.plot(sigmas, a_mean, marker="s", label=aug_label)
        ax.fill_between(sigmas, a_mean - a_std, a_mean + a_std, alpha=0.15)
        ax.set_title(f"{label} vs. Noise Sigma")
        ax.set_xlabel("Gaussian Noise Sigma")
        ax.set_ylabel(label)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best")

    ax_drop = axes[2]
    drop_keys = ["baseline", "drop_current", "drop_voltage", "drop_geometry"]
    drop_labels = ["Clean", "Drop I", "Drop V", "Drop Geom"]
    x = np.arange(len(drop_keys))
    width = 0.35
    b_vals = [
        0.0 if baseline_dropout[k].get("skipped") else baseline_dropout[k]["macro_f1"]
        for k in drop_keys
    ]
    a_vals = [
        0.0 if aug_dropout[k].get("skipped") else aug_dropout[k]["macro_f1"]
        for k in drop_keys
    ]
    ax_drop.bar(x - width / 2, b_vals, width, label=baseline_label)
    ax_drop.bar(x + width / 2, a_vals, width, label=aug_label)
    ax_drop.set_xticks(x)
    ax_drop.set_xticklabels(drop_labels)
    ax_drop.set_ylabel("Macro-F1")
    ax_drop.set_ylim(0.0, 1.05)
    ax_drop.set_title("Channel Dropout (Macro-F1)")
    ax_drop.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax_drop.legend(loc="best")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot: {out_path}")
    return True


def _evaluate_checkpoint(
    weights_path: Path,
    data_path: Path,
    rnn_type_override: str | None,
    sigmas: list[float],
    seeds: list[int],
) -> dict[str, Any]:
    model, meta = load_checkpoint_model(
        weights_path, rnn_type_override=rnn_type_override
    )
    cur_raw, vol_raw, geom_raw, y_true = load_welding_jsonl(
        data_path, window_len=meta["window_len"]
    )
    cur_norm = standardize_channel(
        cur_raw, meta["current_mean"], meta["current_std"]
    )
    vol_norm = standardize_channel(
        vol_raw, meta["voltage_mean"], meta["voltage_std"]
    )
    geom_norm = (
        standardize_vector(geom_raw, meta["geometry_mean"], meta["geometry_std"])
        if meta["use_geometry"]
        else None
    )

    noise_sweep = run_noise_sweep(
        model, cur_norm, vol_norm, geom_norm, y_true, sigmas=sigmas, seeds=seeds
    )
    dropout_results = run_channel_dropout_tests(
        model, cur_norm, vol_norm, geom_norm, y_true
    )
    latency = benchmark_cpu_latency(
        model,
        use_geometry=meta["use_geometry"],
        window_len=meta["window_len"],
    )
    return {
        "checkpoint": str(weights_path.name),
        "rnn_type": meta["rnn_type"],
        "use_geometry": meta["use_geometry"],
        "data_file": str(data_path.name),
        "n_windows": int(len(y_true)),
        "sigmas": [float(s) for s in sigmas],
        "seeds": seeds,
        "noise_sweep": noise_sweep,
        "channel_dropout": dropout_results,
        "cpu_latency_ms": latency,
        "data_source": "MOCK_SIMULATED",
    }


def _print_result_summary(result: dict[str, Any], header: str) -> None:
    print(f"\n=== {header} ({result['checkpoint']}) ===")
    print(
        f"Model: DualBranchCNN+{result['rnn_type'].upper()} | "
        f"use_geometry={result['use_geometry']} | n_windows={result['n_windows']}"
    )
    print(
        f"{'sigma':>6} | {'Accuracy':>16} | {'Macro-F1':>16} | {'UNDERCUT Recall':>16}"
    )
    for row in result["noise_sweep"]:
        print(
            f"{row['sigma']:6.2f} | "
            f"{row['accuracy_mean']:.4f} +/- {row['accuracy_std']:.4f} | "
            f"{row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f} | "
            f"{row['undercut_recall_mean']:.4f} +/- {row['undercut_recall_std']:.4f}"
        )
    print("Channel Dropout:")
    for name, res in result["channel_dropout"].items():
        if res.get("skipped"):
            print(f"  {name:14s}: SKIPPED ({res['reason']})")
        else:
            print(
                f"  {name:14s}: acc={res['accuracy']:.4f} | "
                f"macro_f1={res['macro_f1']:.4f} | "
                f"undercut_recall={res['undercut_recall']:.4f}"
            )
    lat = result["cpu_latency_ms"]
    budget_status = "PASS" if lat["within_budget"] else "FAIL"
    print(
        f"Latency: mean={lat['mean_ms']:.3f} ms | p95={lat['p95_ms']:.3f} ms | "
        f"max={lat['max_ms']:.3f} ms | budget<{lat['budget_ms']:.1f} ms [{budget_status}]"
    )


def main() -> None:
    args = build_arg_parser().parse_args()

    phase2_dir = Path(__file__).resolve().parent
    repo_root = phase2_dir.parents[2]
    data_path = (
        args.data
        if args.data is not None
        else repo_root / "data" / "mock" / "team3_welding_windows.jsonl"
    )
    weights_path = (
        args.weights
        if args.weights is not None
        else phase2_dir / (
            f"cnn_{args.rnn_type}_phase2.pt"
            if args.rnn_type is not None
            else "cnn_lstm_phase2.pt"
        )
    )
    metrics_path = phase2_dir / "stress_test_metrics.json"
    plot_path = phase2_dir / "stress_test_noise_curve.png"
    compare_plot_path = phase2_dir / "stress_test_baseline_vs_aug.png"
    compare_metrics_path = phase2_dir / "stress_test_baseline_vs_aug.json"

    seeds = [args.base_seed + i for i in range(args.num_seeds)]
    sigmas = list(args.sigmas)

    base_result = _evaluate_checkpoint(
        weights_path,
        data_path,
        rnn_type_override=args.rnn_type,
        sigmas=sigmas,
        seeds=seeds,
    )
    _print_result_summary(base_result, "Baseline Stress Test")

    if args.compare_checkpoint is not None:
        aug_result = _evaluate_checkpoint(
            args.compare_checkpoint,
            data_path,
            rnn_type_override=args.rnn_type,
            sigmas=sigmas,
            seeds=seeds,
        )
        _print_result_summary(aug_result, "Augmented Stress Test")

        comparison = {
            "baseline": base_result,
            "augmented": aug_result,
            "data_source": "MOCK_SIMULATED",
        }
        with compare_metrics_path.open("w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)
            f.write("\n")
        print(f"\nSaved comparison metrics: {compare_metrics_path}")

        save_comparison_plot(
            base_result["noise_sweep"],
            aug_result["noise_sweep"],
            base_result["channel_dropout"],
            aug_result["channel_dropout"],
            compare_plot_path,
            baseline_label=f"Baseline ({weights_path.stem})",
            aug_label=f"Augmented ({args.compare_checkpoint.stem})",
        )
    else:
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(base_result, f, indent=2)
            f.write("\n")
        print(f"\nSaved stress test metrics: {metrics_path}")

        title = (
            f"CNN+{base_result['rnn_type'].upper()} Noise Robustness "
            f"(use_geometry={base_result['use_geometry']})"
        )
        save_noise_curve_plot(base_result["noise_sweep"], plot_path, title=title)


if __name__ == "__main__":
    main()
