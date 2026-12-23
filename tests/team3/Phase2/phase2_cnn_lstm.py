#!/usr/bin/env python3
"""Phase 2 Dual-Branch CNN + LSTM/GRU 4-class welding defect classifier.

Reads synthetic welding telemetry windows from
``data/mock/team3_welding_windows.jsonl`` and trains a PyTorch model with:
- Branch 1: 1D CNN over raw 50-sample ``current_samples_a``
- Branch 2: 1D CNN over raw 50-sample ``voltage_samples_v``
- Optional Branch 3 (``--use-geometry``, default True): MLP over scalar
  ``gap_width_mm`` and ``tracking_error_mm`` (normalized on train split only)
  so ``UNDERCUT`` is separable from ``GOOD``.
- Fusion: sequence concatenation -> LSTM or GRU, concatenated with optional
  geometry embedding -> 4-class head.

Classes: ``GOOD``, ``BURN_THROUGH``, ``POROSITY``, ``UNDERCUT``.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


CLASS_NAMES: tuple[str, ...] = (
    "GOOD",
    "BURN_THROUGH",
    "POROSITY",
    "UNDERCUT",
)
LABEL_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
SAMPLES_PER_WINDOW: int = 50
GEOMETRY_DIM: int = 2  # (gap_width_mm, tracking_error_mm)
LATENCY_BUDGET_MS: float = 50.0


def set_seed(seed: int) -> None:
    """Set RNG seeds for reproducible splits, initialization, and training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_welding_jsonl(
    path: Path,
    window_len: int = SAMPLES_PER_WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load current/voltage windows, geometry scalars, and labels from JSONL."""
    currents: list[list[float]] = []
    voltages: list[list[float]] = []
    geometries: list[list[float]] = []
    labels: list[int] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record: dict[str, Any] = json.loads(line)
            if "cell_state" in record and isinstance(record["cell_state"], dict):
                cs = record["cell_state"]
            else:
                cs = record

            label_raw = record.get("label")
            if label_raw is None:
                continue
            label_str = str(label_raw).upper()
            if label_str not in LABEL_TO_IDX:
                raise ValueError(
                    f"Unknown label '{label_raw}' on line {line_no} of {path}."
                )

            cur = list(cs["current_samples_a"])
            vol = list(cs["voltage_samples_v"])
            if len(cur) != window_len or len(vol) != window_len:
                raise ValueError(
                    f"Expected {window_len} samples on line {line_no}, "
                    f"got current={len(cur)}, voltage={len(vol)}."
                )

            gap_width = float(cs.get("gap_width_mm", 0.0))
            tracking_err = float(cs.get("tracking_error_mm", 0.0))

            currents.append(cur)
            voltages.append(vol)
            geometries.append([gap_width, tracking_err])
            labels.append(LABEL_TO_IDX[label_str])

    if not labels:
        raise ValueError(f"No labeled windows found in {path}.")

    cur_arr = np.asarray(currents, dtype=np.float32)
    vol_arr = np.asarray(voltages, dtype=np.float32)
    geom_arr = np.asarray(geometries, dtype=np.float32)
    y_arr = np.asarray(labels, dtype=np.int64)
    return cur_arr, vol_arr, geom_arr, y_arr


def compute_channel_stats(values: np.ndarray) -> tuple[float, float]:
    """Compute scalar mean and safe std from training-split samples."""
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std < 1e-6:
        std = 1.0
    return mean, std


def compute_vector_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and safe std from training-split matrix."""
    mean = np.mean(values, axis=0).astype(np.float32)
    std = np.std(values, axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def standardize_channel(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Apply z-score normalization with precomputed train statistics."""
    return ((values - mean) / std).astype(np.float32)


def standardize_vector(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Apply per-feature z-score normalization with precomputed train stats."""
    return ((values - mean) / std).astype(np.float32)


def compute_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights from training labels."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = np.zeros(num_classes, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = counts.sum() / (num_classes * counts[nonzero])
    return torch.tensor(weights, dtype=torch.float32)


class CNNBranch(nn.Module):
    """1D convolutional feature extractor for a single raw sensor stream."""

    def __init__(self, hidden_channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L) -> (B, T, C)
        out = self.net(x)
        return out.transpose(1, 2)


class GeometryMLP(nn.Module):
    """Small MLP branch encoding scalar (gap_width_mm, tracking_error_mm)."""

    def __init__(self, in_dim: int = GEOMETRY_DIM, out_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ReLU(),
            nn.Linear(16, out_dim),
            nn.ReLU(),
        )

    def forward(self, geom: torch.Tensor) -> torch.Tensor:
        return self.net(geom)


class DualBranchCNNRNN(nn.Module):
    """Dual-branch 1D-CNN + LSTM/GRU with optional geometry MLP fusion."""

    def __init__(
        self,
        num_classes: int = len(CLASS_NAMES),
        rnn_type: str = "lstm",
        branch_channels: int = 64,
        rnn_hidden_size: int = 64,
        use_geometry: bool = True,
        geom_dim: int = GEOMETRY_DIM,
        geom_hidden_size: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        rnn_key = rnn_type.lower()
        if rnn_key not in ("lstm", "gru"):
            raise ValueError(f"Unsupported rnn_type '{rnn_type}'. Use 'lstm' or 'gru'.")

        self.rnn_type = rnn_key
        self.use_geometry = bool(use_geometry)
        self.current_branch = CNNBranch(hidden_channels=branch_channels)
        self.voltage_branch = CNNBranch(hidden_channels=branch_channels)

        fused_dim = branch_channels * 2
        rnn_cls = nn.LSTM if rnn_key == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=fused_dim,
            hidden_size=rnn_hidden_size,
            num_layers=1,
            batch_first=True,
        )

        if self.use_geometry:
            self.geometry_branch = GeometryMLP(
                in_dim=geom_dim, out_dim=geom_hidden_size
            )
            head_in_dim = rnn_hidden_size + geom_hidden_size
        else:
            self.geometry_branch = None
            head_in_dim = rnn_hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(head_in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(
        self,
        current: torch.Tensor,
        voltage: torch.Tensor,
        geometry: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Accept (B, L) or (B, 1, L)
        if current.ndim == 2:
            current = current.unsqueeze(1)
        if voltage.ndim == 2:
            voltage = voltage.unsqueeze(1)

        cur_seq = self.current_branch(current)
        vol_seq = self.voltage_branch(voltage)
        fused = torch.cat([cur_seq, vol_seq], dim=-1)

        rnn_out, _ = self.rnn(fused)
        last_step = rnn_out[:, -1, :]

        if self.use_geometry:
            if geometry is None:
                raise ValueError(
                    "geometry tensor is required when use_geometry=True."
                )
            geom_emb = self.geometry_branch(geometry)
            combined = torch.cat([last_step, geom_emb], dim=-1)
        else:
            combined = last_step

        return self.classifier(combined)


@torch.no_grad()
def predict_dataset(
    model: DualBranchCNNRNN,
    cur_t: torch.Tensor,
    vol_t: torch.Tensor,
    geom_t: torch.Tensor | None,
    device: torch.device,
) -> np.ndarray:
    """Run evaluation on tensors and return predicted class indices."""
    model.eval()
    cur_dev = cur_t.to(device)
    vol_dev = vol_t.to(device)
    geom_dev = geom_t.to(device) if geom_t is not None else None
    logits = model(cur_dev, vol_dev, geom_dev)
    return torch.argmax(logits, dim=1).cpu().numpy()


@torch.no_grad()
def benchmark_cpu_latency(
    model: DualBranchCNNRNN,
    use_geometry: bool,
    window_len: int = SAMPLES_PER_WINDOW,
    warmup: int = 10,
    runs: int = 100,
) -> dict[str, Any]:
    """Measure CPU per-window (batch_size=1) inference latency in milliseconds."""
    cpu_model = copy.deepcopy(model).to(torch.device("cpu"))
    cpu_model.eval()
    sample_cur = torch.zeros(1, 1, window_len, dtype=torch.float32)
    sample_vol = torch.zeros(1, 1, window_len, dtype=torch.float32)
    sample_geom = (
        torch.zeros(1, GEOMETRY_DIM, dtype=torch.float32) if use_geometry else None
    )

    for _ in range(warmup):
        _ = cpu_model(sample_cur, sample_vol, sample_geom)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = cpu_model(sample_cur, sample_vol, sample_geom)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(np.max(arr)),
        "budget_ms": LATENCY_BUDGET_MS,
        "within_budget": bool(np.percentile(arr, 95) < LATENCY_BUDGET_MS),
    }


def train_one_split(
    cur_raw: np.ndarray,
    vol_raw: np.ndarray,
    geom_raw: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    rnn_type: str,
    use_geometry: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    train_noise_std: float = 0.0,
    train_drop_prob: float = 0.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train and evaluate one train/val split with leak-free normalization."""
    set_seed(seed)

    cur_mean, cur_std = compute_channel_stats(cur_raw[train_idx])
    vol_mean, vol_std = compute_channel_stats(vol_raw[train_idx])
    geom_mean, geom_std = compute_vector_stats(geom_raw[train_idx])

    cur_train = standardize_channel(cur_raw[train_idx], cur_mean, cur_std)
    vol_train = standardize_channel(vol_raw[train_idx], vol_mean, vol_std)
    geom_train = standardize_vector(geom_raw[train_idx], geom_mean, geom_std)

    cur_val = standardize_channel(cur_raw[val_idx], cur_mean, cur_std)
    vol_val = standardize_channel(vol_raw[val_idx], vol_mean, vol_std)
    geom_val = standardize_vector(geom_raw[val_idx], geom_mean, geom_std)

    y_train = y[train_idx]
    y_val = y[val_idx]

    train_ds = TensorDataset(
        torch.from_numpy(cur_train),
        torch.from_numpy(vol_train),
        torch.from_numpy(geom_train),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    cur_val_t = torch.from_numpy(cur_val)
    vol_val_t = torch.from_numpy(vol_val)
    geom_val_t = torch.from_numpy(geom_val) if use_geometry else None
    y_val_t = torch.from_numpy(y_val).to(device)

    model = DualBranchCNNRNN(
        num_classes=len(CLASS_NAMES),
        rnn_type=rnn_type,
        use_geometry=use_geometry,
    ).to(device)

    class_weights = compute_class_weights(y_train, num_classes=len(CLASS_NAMES)).to(
        device
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_cur, batch_vol, batch_geom, batch_y in train_loader:
            batch_cur = batch_cur.to(device)
            batch_vol = batch_vol.to(device)
            batch_y = batch_y.to(device)
            geom_input = batch_geom.to(device) if use_geometry else None

            if train_noise_std > 0.0:
                batch_cur = batch_cur + torch.randn_like(batch_cur) * train_noise_std
                batch_vol = batch_vol + torch.randn_like(batch_vol) * train_noise_std
                if geom_input is not None:
                    geom_input = (
                        geom_input + torch.randn_like(geom_input) * train_noise_std
                    )

            if train_drop_prob > 0.0:
                n_channels = 3 if geom_input is not None else 2
                bsz = batch_cur.size(0)
                drop_mask = torch.rand(bsz, device=device) < train_drop_prob
                if torch.any(drop_mask):
                    drop_choice = torch.randint(
                        0, n_channels, (bsz,), device=device
                    )
                    cur_drop = drop_mask & (drop_choice == 0)
                    vol_drop = drop_mask & (drop_choice == 1)
                    if torch.any(cur_drop):
                        batch_cur = batch_cur.clone()
                        batch_cur[cur_drop] = 0.0
                    if torch.any(vol_drop):
                        batch_vol = batch_vol.clone()
                        batch_vol[vol_drop] = 0.0
                    if geom_input is not None:
                        geom_drop = drop_mask & (drop_choice == 2)
                        if torch.any(geom_drop):
                            geom_input = geom_input.clone()
                            geom_input[geom_drop] = 0.0

            optimizer.zero_grad()
            logits = model(batch_cur, batch_vol, geom_input)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * batch_y.size(0)

        train_loss = running_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_logits = model(
                cur_val_t.to(device),
                vol_val_t.to(device),
                geom_val_t.to(device) if geom_val_t is not None else None,
            )
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()

        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        if (val_f1 > best_macro_f1) or (
            val_f1 == best_macro_f1 and val_loss < best_val_loss
        ):
            best_macro_f1 = val_f1
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
            val_acc = float(accuracy_score(y_val, val_preds))
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    final_preds = predict_dataset(model, cur_val_t, vol_val_t, geom_val_t, device)
    final_acc = float(accuracy_score(y_val, final_preds))
    final_macro_f1 = float(
        f1_score(y_val, final_preds, average="macro", zero_division=0)
    )
    report_dict = classification_report(
        y_val,
        final_preds,
        labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_val,
        final_preds,
        labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES),
        zero_division=0,
    )
    cm = confusion_matrix(y_val, final_preds, labels=list(range(len(CLASS_NAMES))))

    return {
        "model": model,
        "accuracy": final_acc,
        "macro_f1": final_macro_f1,
        "report_dict": report_dict,
        "report_text": report_text,
        "confusion_matrix": cm,
        "y_val": y_val,
        "preds": final_preds,
        "norm_stats": {
            "current_mean": cur_mean,
            "current_std": cur_std,
            "voltage_mean": vol_mean,
            "voltage_std": vol_std,
            "geometry_mean": geom_mean.tolist(),
            "geometry_std": geom_std.tolist(),
        },
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    out_path: Path,
    title: str,
) -> bool:
    """Save confusion matrix PNG if matplotlib is installed; skip gracefully."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping confusion matrix PNG.")
        return False

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(CLASS_NAMES))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix: {out_path}")
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train Dual-Branch CNN + LSTM/GRU 4-class welding defect classifier "
            "with optional geometry MLP fusion and StratifiedKFold CV."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to team3_welding_windows.jsonl (defaults to repo data/mock/).",
    )
    parser.add_argument(
        "--rnn-type",
        choices=("lstm", "gru"),
        default="lstm",
        help="Recurrent backbone after CNN branch fusion.",
    )
    parser.add_argument(
        "--use-geometry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable 3rd MLP branch for gap_width_mm and tracking_error_mm.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="StratifiedKFold splits when > 1 (default: 5).",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--train-noise-std",
        type=float,
        default=0.0,
        help="Std dev of zero-mean Gaussian noise applied during training only.",
    )
    parser.add_argument(
        "--train-drop-prob",
        type=float,
        default=0.0,
        help="Probability of dropping one random sensor channel per sample during training only.",
    )
    parser.add_argument(
        "--save-weights",
        type=Path,
        default=None,
        help="Output path for trained checkpoint under tests/team3/phase2/.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=None,
        help="Output path for metrics JSON under tests/team3/Phase2/.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_seed(args.seed)

    phase2_dir = Path(__file__).resolve().parent
    repo_root = phase2_dir.parents[2]
    data_path = (
        args.data
        if args.data is not None
        else repo_root / "data" / "mock" / "team3_welding_windows.jsonl"
    )
    is_aug = (args.train_noise_std > 0.0) or (args.train_drop_prob > 0.0)
    default_ckpt_name = (
        f"cnn_{args.rnn_type}_phase2_aug.pt"
        if is_aug
        else f"cnn_{args.rnn_type}_phase2.pt"
    )
    default_metrics_name = (
        f"cnn_{args.rnn_type}_aug_metrics.json"
        if is_aug
        else "cnn_lstm_metrics.json"
    )
    default_cm_name = (
        f"cnn_{args.rnn_type}_aug_confusion_matrix.png"
        if is_aug
        else "cnn_lstm_confusion_matrix.png"
    )

    save_path = (
        args.save_weights
        if args.save_weights is not None
        else phase2_dir / default_ckpt_name
    )
    metrics_path = (
        args.metrics_path
        if args.metrics_path is not None
        else phase2_dir / default_metrics_name
    )
    cm_path = phase2_dir / default_cm_name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Data: {data_path}")
    print(
        f"Model: DualBranchCNN + {args.rnn_type.upper()} | "
        f"use_geometry={args.use_geometry} | cv_folds={args.cv_folds} | "
        f"train_noise_std={args.train_noise_std} | "
        f"train_drop_prob={args.train_drop_prob} | device={device}"
    )

    cur_raw, vol_raw, geom_raw, y = load_welding_jsonl(
        data_path, window_len=SAMPLES_PER_WINDOW
    )
    indices = np.arange(len(y))

    cv_summary: dict[str, Any] | None = None
    if args.cv_folds > 1:
        skf = StratifiedKFold(
            n_splits=args.cv_folds, shuffle=True, random_state=args.seed
        )
        fold_results: list[dict[str, float]] = []
        cv_cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
        print(f"\n=== {args.cv_folds}-Fold Stratified Cross-Validation ===")
        for fold_idx, (f_train, f_val) in enumerate(skf.split(indices, y), start=1):
            fold_out = train_one_split(
                cur_raw,
                vol_raw,
                geom_raw,
                y,
                f_train,
                f_val,
                rnn_type=args.rnn_type,
                use_geometry=args.use_geometry,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed + fold_idx,
                device=device,
                train_noise_std=args.train_noise_std,
                train_drop_prob=args.train_drop_prob,
                verbose=False,
            )
            fold_results.append(
                {
                    "fold": fold_idx,
                    "accuracy": fold_out["accuracy"],
                    "macro_f1": fold_out["macro_f1"],
                }
            )
            cv_cm += fold_out["confusion_matrix"]
            print(
                f"Fold {fold_idx}/{args.cv_folds} | "
                f"acc={fold_out['accuracy']:.4f} | "
                f"macro_f1={fold_out['macro_f1']:.4f}"
            )

        accs = np.asarray([r["accuracy"] for r in fold_results], dtype=np.float64)
        f1s = np.asarray([r["macro_f1"] for r in fold_results], dtype=np.float64)
        cv_summary = {
            "n_folds": args.cv_folds,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "folds": fold_results,
            "confusion_matrix_sum": cv_cm.tolist(),
        }
        print(
            f"CV Summary -> acc={cv_summary['accuracy_mean']:.4f} "
            f"+/- {cv_summary['accuracy_std']:.4f} | "
            f"macro_f1={cv_summary['macro_f1_mean']:.4f} "
            f"+/- {cv_summary['macro_f1_std']:.4f}"
        )

    # Single stratified holdout run for final checkpointing & detailed report
    train_idx, val_idx = train_test_split(
        indices,
        test_size=args.val_size,
        stratify=y,
        random_state=args.seed,
    )
    print(f"\n=== Stratified Holdout Run (train={len(train_idx)}, val={len(val_idx)}) ===")
    holdout = train_one_split(
        cur_raw,
        vol_raw,
        geom_raw,
        y,
        train_idx,
        val_idx,
        rnn_type=args.rnn_type,
        use_geometry=args.use_geometry,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=device,
        train_noise_std=args.train_noise_std,
        train_drop_prob=args.train_drop_prob,
        verbose=True,
    )

    model: DualBranchCNNRNN = holdout["model"]
    final_acc: float = holdout["accuracy"]
    final_macro_f1: float = holdout["macro_f1"]

    print("\n=== Validation Metrics (Holdout Best Checkpoint) ===")
    print(f"Accuracy: {final_acc:.4f}")
    print(f"Macro-F1: {final_macro_f1:.4f}")
    print("\nPer-class metrics:")
    print(holdout["report_text"])

    latency = benchmark_cpu_latency(
        model,
        use_geometry=args.use_geometry,
        window_len=SAMPLES_PER_WINDOW,
    )
    budget_status = "PASS" if latency["within_budget"] else "FAIL"
    print("=== CPU Per-Window Inference Latency ===")
    print(
        f"mean={latency['mean_ms']:.3f} ms | "
        f"p95={latency['p95_ms']:.3f} ms | "
        f"max={latency['max_ms']:.3f} ms | "
        f"budget<{latency['budget_ms']:.1f} ms [{budget_status}]"
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "rnn_type": args.rnn_type,
        "use_geometry": args.use_geometry,
        "class_names": CLASS_NAMES,
        "window_len": SAMPLES_PER_WINDOW,
        "geometry_fields": ("gap_width_mm", "tracking_error_mm"),
        **holdout["norm_stats"],
        "metrics": {
            "accuracy": final_acc,
            "macro_f1": final_macro_f1,
            "latency_ms": latency,
        },
        "cv_summary": cv_summary,
        "data_source": "MOCK_SIMULATED",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_noise_std": args.train_noise_std,
        "train_drop_prob": args.train_drop_prob,
    }
    torch.save(checkpoint, save_path)
    print(f"\nSaved checkpoint: {save_path}")

    per_class_metrics = {
        name: holdout["report_dict"][name] for name in CLASS_NAMES
    }
    metrics_payload = {
        "model": f"DualBranchCNN+{args.rnn_type.upper()}",
        "rnn_type": args.rnn_type,
        "use_geometry": args.use_geometry,
        "signals": (
            [
                "current_samples_a",
                "voltage_samples_v",
                "gap_width_mm",
                "tracking_error_mm",
            ]
            if args.use_geometry
            else ["current_samples_a", "voltage_samples_v"]
        ),
        "n_windows": int(len(y)),
        "holdout_train_size": int(len(train_idx)),
        "holdout_val_size": int(len(val_idx)),
        "accuracy": final_acc,
        "macro_f1": final_macro_f1,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": holdout["confusion_matrix"].tolist(),
        "cv_summary": cv_summary,
        "cpu_latency_ms": latency,
        "checkpoint_path": str(save_path.name),
        "data_source": "MOCK_SIMULATED",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_noise_std": args.train_noise_std,
        "train_drop_prob": args.train_drop_prob,
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
        f.write("\n")
    print(f"Saved metrics JSON: {metrics_path}")

    title = (
        f"CNN+{args.rnn_type.upper()} Holdout CM "
        f"(use_geometry={args.use_geometry})"
    )
    save_confusion_matrix_plot(holdout["confusion_matrix"], cm_path, title=title)


if __name__ == "__main__":
    main()
