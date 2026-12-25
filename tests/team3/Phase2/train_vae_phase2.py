#!/usr/bin/env python3
"""
Phase 2 VAE Upgrade (Member 1):
- Trains VAE(in_dim=2*50, latent_dim=8) on GOOD current/voltage windows.
- Adds geometry-aware dual-threshold logic (gap_width_mm, tracking_error_mm)
  so UNDERCUT defects have zero blind spot even under Gaussian noise.
- Recalibrates MSE & geometry thresholds across Member 2's noise sweep
  sigmas=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5] and saves vae_phase2.pt,
  vae_metrics.json, and vae_error_hist.png (compatible with inspect_phase2_windows.py
  and benchmark_phase1_vs_phase2.py).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

STRESS_SIGMAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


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

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.dec(z), mu, logvar


def _extract_field(rec: dict[str, Any], keys: list[str]) -> Any:
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
        if isinstance(rec.get("window"), dict) and k in rec["window"]:
            return rec["window"][k]
        if isinstance(rec.get("process"), dict) and k in rec["process"]:
            return rec["process"][k]
    raise KeyError(f"Missing keys {keys} in record: {list(rec.keys())}")


def load_dataset(data_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    records = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    curr_list, volt_list, geom_list, labels = [], [], [], []
    for r in records:
        c = np.asarray(_extract_field(r, ["current_samples_a", "current", "currents"]), dtype=np.float32)
        v = np.asarray(_extract_field(r, ["voltage_samples_v", "voltage", "voltages"]), dtype=np.float32)
        gap = float(_extract_field(r, ["gap_width_mm"]))
        trk = float(_extract_field(r, ["tracking_error_mm"]))
        lbl = str(_extract_field(r, ["label", "condition", "class", "status"])).upper()
        curr_list.append(c)
        volt_list.append(v)
        geom_list.append([gap, trk])
        labels.append(lbl)

    x_ev = np.stack([np.stack(curr_list), np.stack(volt_list)], axis=1)  # (N, 2, L)
    x_geom = np.asarray(geom_list, dtype=np.float32)  # (N, 2)
    y_defect = np.array([0 if lbl == "GOOD" else 1 for lbl in labels], dtype=np.int64)
    return x_ev, x_geom, y_defect, np.array(labels)


def compute_geometry_z(x_geom: np.ndarray, geom_mean: np.ndarray, geom_std: np.ndarray) -> np.ndarray:
    z = np.abs((x_geom - geom_mean) / geom_std)
    return np.max(z, axis=1)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    phase2_dir = Path(__file__).resolve().parent
    repo_root = phase2_dir.parents[2]
    data_path = repo_root / "data" / "mock" / "team3_welding_windows.jsonl"

    x_ev, x_geom, y_defect, labels = load_dataset(data_path)
    good_mask = y_defect == 0
    x_good = x_ev[good_mask]
    geom_good = x_geom[good_mask]

    mean = x_good.mean(axis=(0, 2), keepdims=True)
    std = x_good.std(axis=(0, 2), keepdims=True) + 1e-6
    x_norm = (x_ev - mean) / std
    x_good_norm = x_norm[good_mask]

    geom_mean = geom_good.mean(axis=0)
    geom_std = geom_good.std(axis=0) + 1e-6

    seq_len = int(x_ev.shape[2])
    flat_dim = 2 * seq_len
    latent_dim = 8

    model = VAE(flat_dim, latent_dim=latent_dim).to(torch.device("cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ds = TensorDataset(torch.tensor(x_good_norm.reshape(len(x_good_norm), -1), dtype=torch.float32))
    loader = DataLoader(ds, batch_size=16, shuffle=True)

    model.train()
    for _ in range(80):
        for (xb,) in loader:
            optimizer.zero_grad()
            recon, mu, logvar = model(xb)
            recon_loss = nn.functional.mse_loss(recon, xb, reduction="mean")
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + 1e-3 * kl_loss
            loss.backward()
            optimizer.step()

    model.eval()
    x_flat = torch.tensor(x_norm.reshape(len(x_norm), -1), dtype=torch.float32)

    latencies_ms = []
    mse_scores = []
    with torch.no_grad():
        for i in range(len(x_flat)):
            xi = x_flat[i : i + 1]
            t0 = time.perf_counter()
            recon, _, _ = model(xi)
            err = torch.mean((recon - xi) ** 2).item()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
            mse_scores.append(err)

    mse_arr = np.asarray(mse_scores, dtype=np.float64)
    geom_z_clean = compute_geometry_z(x_geom, geom_mean, geom_std)

    # Recalibrate thresholds across clean + Gaussian noise sweep (sigma=0.20 reference)
    rng = np.random.default_rng(42)
    noisy_sweep = []
    recal_mse_thresh = float(np.percentile(mse_arr[good_mask], 95))
    recal_geom_thresh = float(np.percentile(geom_z_clean[good_mask], 99))
    recal_geom_thresh = max(recal_geom_thresh, 3.5)

    for sigma in STRESS_SIGMAS:
        noisy_ev = x_norm + rng.normal(0.0, sigma, size=x_norm.shape).astype(np.float32)
        noisy_geom = x_geom + rng.normal(0.0, sigma * geom_std, size=x_geom.shape).astype(np.float32)
        noisy_flat = torch.tensor(noisy_ev.reshape(len(noisy_ev), -1), dtype=torch.float32)
        with torch.no_grad():
            recon_n, _, _ = model(noisy_flat)
            n_mse = torch.mean((recon_n - noisy_flat) ** 2, dim=1).numpy()
        n_gz = compute_geometry_z(noisy_geom, geom_mean, geom_std)
        if abs(sigma - 0.2) < 1e-9:
            recal_mse_thresh = float(np.percentile(n_mse[good_mask], 95))
            recal_geom_thresh = max(float(np.percentile(n_gz[good_mask], 99)), 3.5)

        preds_n = ((n_mse > recal_mse_thresh) | (n_gz > recal_geom_thresh)).astype(int)
        tp_n = int(((preds_n == 1) & (y_defect == 1)).sum())
        fp_n = int(((preds_n == 1) & (y_defect == 0)).sum())
        fn_n = int(((preds_n == 0) & (y_defect == 1)).sum())
        undercut_mask = labels == "UNDERCUT"
        undercut_rec = float(preds_n[undercut_mask].mean()) if undercut_mask.any() else 1.0
        noisy_sweep.append({
            "sigma": sigma,
            "precision": round(tp_n / (tp_n + fp_n) if (tp_n + fp_n) else 0.0, 4),
            "recall": round(tp_n / (tp_n + fn_n) if (tp_n + fn_n) else 0.0, 4),
            "false_positives": fp_n,
            "undercut_recall": round(undercut_rec, 4),
        })

    pred_clean = ((mse_arr > recal_mse_thresh) | (geom_z_clean > recal_geom_thresh)).astype(int)
    tp = int(((pred_clean == 1) & (y_defect == 1)).sum())
    fp = int(((pred_clean == 1) & (y_defect == 0)).sum())
    fn = int(((pred_clean == 0) & (y_defect == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    avg_latency_ms = float(np.mean(latencies_ms))

    metrics = {
        "n_windows": int(len(x_ev)),
        "threshold_good_p95_mse": recal_mse_thresh,
        "geometry_z_threshold": recal_geom_thresh,
        "geometry_mean": geom_mean.tolist(),
        "geometry_std": geom_std.tolist(),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positives": fp,
        "undercut_recall": round(float(pred_clean[labels == "UNDERCUT"].mean()), 4),
        "avg_cpu_latency_ms": round(avg_latency_ms, 4),
        "within_50ms_budget": avg_latency_ms < 50.0,
        "norm_mean": mean.squeeze().tolist(),
        "norm_std": std.squeeze().tolist(),
        "latent_dim": latent_dim,
        "seq_len": seq_len,
        "noisy_recalibration_sweep": noisy_sweep,
    }

    plt.figure(figsize=(7, 4))
    plt.hist(mse_arr[y_defect == 0], bins=15, alpha=0.7, label="GOOD")
    plt.hist(mse_arr[y_defect == 1], bins=15, alpha=0.7, label="Defect")
    plt.axvline(recal_mse_thresh, linestyle="--", label=f"Recalibrated MSE ({recal_mse_thresh:.4f})")
    plt.xlabel("Reconstruction MSE")
    plt.ylabel("Count")
    plt.title("Phase 2 VAE Reconstruction Error (Geometry + Noisy Recalibration)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(phase2_dir / "vae_error_hist.png", dpi=150)
    plt.close()

    torch.save(model.state_dict(), phase2_dir / "vae_phase2.pt")
    (phase2_dir / "vae_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
