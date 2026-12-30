"""Phase 2 VAE + CNN-LSTM inference for welding telemetry."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class VAE(nn.Module):
    """VAE matching the Phase 2 training notebook."""

    def __init__(self, in_dim: int, latent_dim: int = 8):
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

    def forward(self, x):
        h = self.enc(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        return self.dec(z), mu, logvar


class CNNBranch(nn.Module):
    """1D convolutional feature extractor."""

    def __init__(self, hidden_channels: int = 64):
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

    def forward(self, x):
        return self.net(x).transpose(1, 2)


class GeometryMLP(nn.Module):
    """MLP for gap width and tracking error."""

    def __init__(self, in_dim: int = 2, out_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ReLU(),
            nn.Linear(16, out_dim),
            nn.ReLU(),
        )

    def forward(self, geometry):
        return self.net(geometry)

class DualBranchCNNRNN(nn.Module):
    """Dual CNN + GRU/LSTM model matching the Phase 2 trainer."""

    def __init__(
        self,
        num_classes=4,
        rnn_type="gru",
        branch_channels=64,
        rnn_hidden_size=64,
        use_geometry=True,
        geom_dim=2,
        geom_hidden_size=16,
        dropout=0.2,
    ):
        super().__init__()

        rnn_type = rnn_type.lower()
        if rnn_type not in ("gru", "lstm"):
            raise ValueError(f"Unsupported recurrent model: {rnn_type}")

        self.use_geometry = use_geometry
        self.current_branch = CNNBranch(branch_channels)
        self.voltage_branch = CNNBranch(branch_channels)

        rnn_cls = nn.GRU if rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=branch_channels * 2,
            hidden_size=rnn_hidden_size,
            num_layers=1,
            batch_first=True,
        )

        if use_geometry:
            self.geometry_branch = GeometryMLP(
                in_dim=geom_dim,
                out_dim=geom_hidden_size,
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

    def forward(self, current, voltage, geometry=None):
        if current.ndim == 2:
            current = current.unsqueeze(1)
        if voltage.ndim == 2:
            voltage = voltage.unsqueeze(1)

        current_features = self.current_branch(current)
        voltage_features = self.voltage_branch(voltage)

        fused = torch.cat(
            [current_features, voltage_features],
            dim=-1,
        )

        rnn_out, _ = self.rnn(fused)
        last_step = rnn_out[:, -1, :]

        if self.use_geometry:
            if geometry is None:
                raise ValueError("Geometry input is required.")

            geometry_features = self.geometry_branch(geometry)
            last_step = torch.cat(
                [last_step, geometry_features],
                dim=-1,
            )

        return self.classifier(last_step)


class Phase2InferencePipeline:
    """VAE anomaly detection followed by CNN-LSTM classification."""

    def __init__(
        self,
        model_dir=None,
        device="cpu",
        cnn_checkpoint_name="cnn_lstm_phase2.pt",
        confidence_threshold: float = 0.70,
        low_conf_escalate_windows: int = 3,
        severe_geometry_z_threshold: float = 5.0,
    ):
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if (
            isinstance(low_conf_escalate_windows, bool)
            or not isinstance(low_conf_escalate_windows, int)
            or low_conf_escalate_windows < 1
        ):
            raise ValueError("low_conf_escalate_windows must be >= 1.")
        if severe_geometry_z_threshold < 0.0:
            raise ValueError("severe_geometry_z_threshold must be >= 0.")

        self.confidence_threshold = confidence_threshold
        self.low_conf_escalate_windows = low_conf_escalate_windows
        self.severe_geometry_z_threshold = severe_geometry_z_threshold
        self.reset_safety_state()

        default_dir = (
            Path(__file__).resolve().parents[2]
            / "tests"
            / "team3"
            / "Phase2"
        )

        self.model_dir = Path(model_dir) if model_dir else default_dir
        self.device = torch.device(device)

        if self.device.type != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        vae_metrics_path = self.model_dir / "vae_metrics.json"
        vae_checkpoint_path = self.model_dir / "vae_phase2.pt"
        cnn_checkpoint_path = self.model_dir / cnn_checkpoint_name

        for path in (
            vae_metrics_path,
            vae_checkpoint_path,
            cnn_checkpoint_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Model file not found: {path}")

        # Load VAE normalization and anomaly threshold.
        with vae_metrics_path.open("r", encoding="utf-8") as file:
            self.vae_metrics = json.load(file)

        self.vae_threshold = float(
            self.vae_metrics["threshold_good_p95_mse"]
        )

        vae_geometry_mean = self.vae_metrics.get("geometry_mean")
        vae_geometry_std = self.vae_metrics.get("geometry_std")
        if vae_geometry_mean is not None and vae_geometry_std is not None:
            self.vae_geometry_mean = np.asarray(
                vae_geometry_mean,
                dtype=np.float32,
            )
            self.vae_geometry_std = np.asarray(
                vae_geometry_std,
                dtype=np.float32,
            )
        else:
            self.vae_geometry_mean = None
            self.vae_geometry_std = None

        if "geometry_z_threshold" in self.vae_metrics:
            self.vae_geometry_threshold = float(
                self.vae_metrics["geometry_z_threshold"]
            )
        else:
            self.vae_geometry_threshold = float("inf")

        if (
            self.vae_geometry_mean is not None
            and (
                self.vae_geometry_mean.shape != (2,)
                or self.vae_geometry_std is None
                or self.vae_geometry_std.shape != (2,)
                or np.any(self.vae_geometry_std <= 0)
            )
        ):
            self.vae_geometry_mean = None
            self.vae_geometry_std = None
            self.vae_geometry_threshold = float("inf")

        self.vae_mean = np.asarray(
            self.vae_metrics["norm_mean"],
            dtype=np.float32,
        )
        self.vae_std = np.asarray(
            self.vae_metrics["norm_std"],
            dtype=np.float32,
        )

        if (
            self.vae_mean.shape != (2,)
            or self.vae_std.shape != (2,)
            or np.any(self.vae_std <= 0)
        ):
            raise ValueError("Invalid VAE normalization metadata.")

        # Load VAE checkpoint.
        self.vae = VAE(in_dim=100, latent_dim=8).to(self.device)

        vae_state = torch.load(
            vae_checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        self.vae.load_state_dict(vae_state)
        self.vae.eval()

        # Load CNN-LSTM checkpoint.
        checkpoint = torch.load(
            cnn_checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        self.class_names = list(checkpoint["class_names"])
        self.geometry_fields = list(checkpoint["geometry_fields"])
        self.window_len = int(checkpoint["window_len"])

        if self.window_len != 50:
            raise ValueError("Expected a 50-sample CNN-LSTM checkpoint.")
        if str(checkpoint["rnn_type"]).lower() != "lstm":
            raise ValueError("Expected a locked LSTM Phase 2 checkpoint.")
        if self.geometry_fields != ["gap_width_mm", "tracking_error_mm"]:
            raise ValueError(
                "Expected geometry_fields gap_width_mm and tracking_error_mm."
            )

        self.current_mean = float(checkpoint["current_mean"])
        self.current_std = float(checkpoint["current_std"])

        self.voltage_mean = float(checkpoint["voltage_mean"])
        self.voltage_std = float(checkpoint["voltage_std"])

        self.geometry_mean = np.asarray(
            checkpoint["geometry_mean"],
            dtype=np.float32,
        )

        self.geometry_std = np.asarray(
            checkpoint["geometry_std"],
            dtype=np.float32,
        )

        if len(self.geometry_fields) != 2:
            raise ValueError("Expected two geometry fields.")

        if (
            self.geometry_mean.shape != (2,)
            or self.geometry_std.shape != (2,)
            or np.any(self.geometry_std <= 0)
            or self.current_std <= 0
            or self.voltage_std <= 0
        ):
            raise ValueError("Invalid CNN-LSTM normalization metadata.")

        self.cnn_lstm = DualBranchCNNRNN(
            num_classes=len(self.class_names),
            rnn_type=checkpoint["rnn_type"],
            use_geometry=bool(checkpoint["use_geometry"]),
        ).to(self.device)

        self.cnn_lstm.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.cnn_lstm.eval()

    def reset_safety_state(self):
        """Reset the consecutive low-confidence anomaly counter."""
        self.consecutive_low_conf_windows = 0

    def _resolve_safety_state(
        self,
        is_anomaly,
        predicted_class,
        confidence,
        max_geometry_z,
    ):
        low_confidence = bool(
            is_anomaly and confidence < self.confidence_threshold
        )

        if not is_anomaly:
            self.consecutive_low_conf_windows = 0
            effective_class = "NORMAL"
            action_hint = "CONTINUE"
        elif not low_confidence:
            self.consecutive_low_conf_windows = 0
            effective_class = predicted_class
            action_hint = (
                "CONTINUE"
                if predicted_class == "NORMAL"
                else f"COMPENSATE_{predicted_class}"
            )
        else:
            self.consecutive_low_conf_windows += 1
            effective_class = "LOW_CONFIDENCE"
            if (
                self.consecutive_low_conf_windows
                >= self.low_conf_escalate_windows
                or max_geometry_z >= self.severe_geometry_z_threshold
            ):
                action_hint = "SAFE_STOP_REVIEW"
            else:
                action_hint = "HOLD_AND_MONITOR"

        return low_confidence, effective_class, action_hint

    @staticmethod
    def _validate_vector(values, name):
        array = np.asarray(values, dtype=np.float32)

        if array.shape != (50,):
            raise ValueError(
                f"{name} must contain exactly 50 samples."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"{name} contains missing or invalid samples."
            )

        return array

    @torch.inference_mode()
    def predict(
        self,
        current_samples,
        voltage_samples,
        geometry,
    ):
        """Run VAE anomaly detection and CNN-LSTM classification.

        geometry must contain:
            gap_width_mm
            tracking_error_mm
        """

        current = self._validate_vector(
            current_samples,
            "current_samples",
        )

        voltage = self._validate_vector(
            voltage_samples,
            "voltage_samples",
        )

        if not isinstance(geometry, dict):
            raise ValueError("geometry must be a dictionary.")

        try:
            geometry_values = np.asarray(
                [
                    geometry[name]
                    for name in self.geometry_fields
                ],
                dtype=np.float32,
            )
        except KeyError as exc:
            raise ValueError(
                f"Missing geometry field: {exc.args[0]}"
            ) from exc

        if not np.all(np.isfinite(geometry_values)):
            raise ValueError("Geometry contains invalid values.")

        started = time.perf_counter()

        # Stage 1: VAE anomaly detection.
        vae_input = np.stack(
            [current, voltage],
            axis=0,
        )

        vae_input = (
            vae_input - self.vae_mean[:, None]
        ) / self.vae_std[:, None]

        vae_tensor = torch.from_numpy(
            vae_input.reshape(1, 100).astype(np.float32)
        ).to(self.device)

        reconstruction, _, _ = self.vae(vae_tensor)

        anomaly_score = float(
            torch.mean(
                (reconstruction - vae_tensor) ** 2
            ).item()
        )

        max_geometry_z = 0.0
        if (
            self.vae_geometry_mean is not None
            and self.vae_geometry_std is not None
            and np.isfinite(self.vae_geometry_threshold)
        ):
            geometry_for_z = np.asarray(
                [
                    geometry["gap_width_mm"],
                    geometry["tracking_error_mm"],
                ],
                dtype=np.float32,
            )
            geometry_z = np.abs(
                (geometry_for_z - self.vae_geometry_mean)
                / self.vae_geometry_std
            )
            max_geometry_z = float(np.max(geometry_z))

        is_anomaly = (
            anomaly_score > self.vae_threshold
            or max_geometry_z > self.vae_geometry_threshold
        )

        # Stage 2: CNN-LSTM classification.
        current_norm = (
            (current - self.current_mean) / self.current_std
        ).astype(np.float32)

        voltage_norm = (
            (voltage - self.voltage_mean) / self.voltage_std
        ).astype(np.float32)

        geometry_norm = (
            (geometry_values - self.geometry_mean)
            / self.geometry_std
        ).astype(np.float32)

        current_tensor = torch.from_numpy(
            current_norm[None, :]
        ).to(self.device)

        voltage_tensor = torch.from_numpy(
            voltage_norm[None, :]
        ).to(self.device)

        geometry_tensor = torch.from_numpy(
            geometry_norm[None, :]
        ).to(self.device)

        logits = self.cnn_lstm(
            current_tensor,
            voltage_tensor,
            geometry_tensor,
        )

        probabilities = torch.softmax(logits, dim=1)[0]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )
        predicted_class = self.class_names[predicted_index]
        confidence = float(probabilities[predicted_index].item())
        (
            low_confidence,
            effective_class,
            action_hint,
        ) = self._resolve_safety_state(
            is_anomaly=bool(is_anomaly),
            predicted_class=predicted_class,
            confidence=confidence,
            max_geometry_z=max_geometry_z,
        )

        latency_ms = (
            time.perf_counter() - started
        ) * 1000.0

        return {
            "anomaly_score": anomaly_score,
            "anomaly_threshold": self.vae_threshold,
            "geometry_z_threshold": (
                self.vae_geometry_threshold
                if np.isfinite(self.vae_geometry_threshold)
                else None
            ),
            "max_geometry_z": max_geometry_z,
            "is_anomaly": bool(is_anomaly),
            "predicted_class": predicted_class,
            "defect_class": predicted_class,
            "confidence": confidence,
            "low_confidence": low_confidence,
            "effective_class": effective_class,
            "action_hint": action_hint,
            "confidence_threshold": self.confidence_threshold,
            "consecutive_low_conf_windows": (
                self.consecutive_low_conf_windows
            ),
            "probabilities": {
                name: float(probabilities[i].item())
                for i, name in enumerate(self.class_names)
            },
            "latency_ms": latency_ms,
            "model_source": "MOCK_SIMULATED",
        }
