
"""Phase 2 rolling telemetry inference runner for Team 3."""

import json
import math
import sys
import time
from collections import deque
from typing import Optional

from .adapter import RollingWindowAdapter


class Phase2PipelineRunner:
    """Connect rolling telemetry windows to the Phase 2 VAE + CNN-GRU model."""

    GEOMETRY_FIELDS = ("gap_width_mm", "tracking_error_mm")

    def __init__(
        self,
        pipeline=None,
        publish_every_n: int = 1,
        adapter: Optional[RollingWindowAdapter] = None,
    ):
        if publish_every_n < 1:
            raise ValueError("publish_every_n must be >= 1")

        # Lazy import keeps the runner module importable without loading PyTorch.
        if pipeline is None:
            from .phase2_pipeline import Phase2InferencePipeline
            pipeline = Phase2InferencePipeline()

        self.pipeline = pipeline
        self.adapter = adapter or RollingWindowAdapter()
        self.publish_every_n = publish_every_n

        self._geometry_buffer = deque(maxlen=50)
        self._last_seq = None

        self.window_count = 0
        self.published_count = 0
        self.latencies_ms = []

    def reset(self):
        """Reset telemetry and geometry buffers together."""
        self.adapter.reset()
        self._geometry_buffer.clear()
        self._last_seq = None

    def _validate_geometry(self, payload):
        values = {}

        for field in self.GEOMETRY_FIELDS:
            value = payload.get(field)

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Missing or invalid geometry field: {field}")

            if not math.isfinite(value):
                raise ValueError(f"Non-finite geometry field: {field}")

            values[field] = float(value)

        return values

    def process_sample_json(self, raw_json: str):
        """
        Consume one Team 2 telemetry sample.

        Returns:
            None while warming up.
            (prediction, latency_ms, should_publish) when a window is ready.
        """
        if not raw_json or not raw_json.strip():
            print("[ERROR] Empty telemetry payload; skipping.", file=sys.stderr)
            return None

        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            print(f"[ERROR] Malformed JSON payload: {exc}", file=sys.stderr)
            return None

        if not isinstance(payload, dict):
            print("[ERROR] Expected a JSON object.", file=sys.stderr)
            return None

        try:
            geometry = self._validate_geometry(payload)
            seq = payload.get("seq")

            if isinstance(seq, bool) or not isinstance(seq, int):
                raise ValueError("Telemetry seq must be an integer")

            # Keep the geometry buffer aligned with the rolling adapter.
            if self._last_seq is not None and seq != self._last_seq + 1:
                self._geometry_buffer.clear()

            window = self.adapter.add_message(payload)

            self._geometry_buffer.append(geometry)
            self._last_seq = seq

            if window is None:
                return None

            if len(self._geometry_buffer) != 50:
                raise RuntimeError("Geometry and telemetry windows are misaligned")

            # Use the mean geometry over the same 50-sample window.
            geometry_window = {
                field: sum(item[field] for item in self._geometry_buffer) / 50.0
                for field in self.GEOMETRY_FIELDS
            }

            started = time.perf_counter()

            prediction = self.pipeline.predict(
                current_samples=window.current_samples_a,
                voltage_samples=window.voltage_samples_v,
                geometry=geometry_window,
            )

            latency_ms = (time.perf_counter() - started) * 1000.0

            self.window_count += 1
            should_publish = self.window_count % self.publish_every_n == 0

            if should_publish:
                self.published_count += 1

            self.latencies_ms.append(latency_ms)

            return prediction, latency_ms, should_publish

        except (ValueError, RuntimeError) as exc:
            self.reset()
            print(f"[ERROR] Phase 2 telemetry rejected: {exc}", file=sys.stderr)
            return None
