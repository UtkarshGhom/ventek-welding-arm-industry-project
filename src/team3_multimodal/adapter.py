
"""Rolling telemetry adapter for Team 3."""

from collections import deque
from datetime import datetime
from typing import Optional, Union

from pydantic import ValidationError

from .contracts import (
    CellStateMessage,
    WeldingWindow,
    SAMPLES_PER_WINDOW,
)

from math import isfinite


class RollingWindowAdapter:
    """Convert consecutive Team 2 messages into rolling 50-sample windows.

    The buffer advances by one message for every new validly parsed
    message after reaching 50 samples.

    Missing channels are retained as None, never silently replaced
    with zero. A window containing missing values is marked invalid.
    Sequence gaps and stale timestamps reset the buffer.
    """

    CHANNELS = {
        "current_A": "current_samples_a",
        "voltage_V": "voltage_samples_v",
        "travel_speed_m_s": "travel_speed_samples_m_s",
    }

    def __init__(self, max_inter_sample_gap_seconds: Optional[float] = None):
        if max_inter_sample_gap_seconds is not None:
            if (
                not isinstance(max_inter_sample_gap_seconds, (int, float))
                or not isfinite(max_inter_sample_gap_seconds)
                or max_inter_sample_gap_seconds <= 0
            ):
                raise ValueError(
                    "max_inter_sample_gap_seconds must be None or a finite positive number"
                )

        self.max_inter_sample_gap_seconds = max_inter_sample_gap_seconds
        self._buffer = deque(maxlen=SAMPLES_PER_WINDOW)
        self._last_seq = None
        self._last_timestamp = None

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)

    def reset(self) -> None:
        """Clear buffered samples after a sequence or time discontinuity."""
        self._buffer.clear()
        self._last_seq = None
        self._last_timestamp = None

    def add_message(
        self, message: Union[dict, CellStateMessage]
    ) -> Optional[WeldingWindow]:
        """Add one Team 2 message and return a window when 50 are available.

        Returns None until the buffer contains 50 messages.
        Raises ValueError for malformed messages or duplicate/out-of-order
        sequence numbers.
        """

        try:
            parsed = (
                message
                if isinstance(message, CellStateMessage)
                else CellStateMessage.model_validate(message)
            )
        except ValidationError as exc:
            raise ValueError(f"Invalid Team 2 message: {exc}") from exc

        timestamp = parsed.timestamp

        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Message timestamp must include a timezone")

        # A duplicate or backwards sequence is not safe to consume.
        if self._last_seq is not None:
            if parsed.seq <= self._last_seq:
                self.reset()
                raise ValueError("Duplicate or out-of-order sequence number")

            # A sequence gap means samples are no longer consecutive.
            if parsed.seq != self._last_seq + 1:
                self.reset()

        # A backwards timestamp or large time gap also breaks continuity.
        if self._last_timestamp is not None:
            elapsed = (timestamp - self._last_timestamp).total_seconds()

            if elapsed <= 0:
                self.reset()
                raise ValueError("Message timestamp is not increasing")

            if (
                self.max_inter_sample_gap_seconds is not None
                and elapsed > self.max_inter_sample_gap_seconds
            ):
                self.reset()

        process = parsed.process

        sample = {
            "timestamp": timestamp,
            "seq": parsed.seq,
            "valid": parsed.valid,
            "current_A": process.current_A,
            "voltage_V": process.voltage_V,
            "travel_speed_m_s": process.travel_speed_m_s,
        }

        # Retain missing values as None. Never skip or zero-fill a sample.
        self._buffer.append(sample)
        self._last_seq = parsed.seq
        self._last_timestamp = timestamp

        if len(self._buffer) < SAMPLES_PER_WINDOW:
            return None

        samples = list(self._buffer)
        missing_channels = []

        for input_name in self.CHANNELS:
            if any(item[input_name] is None for item in samples):
                missing_channels.append(input_name)

        # Track invalid messages separately from missing sensor channels.
        invalid_message_sequences = [
            item["seq"] for item in samples if not item["valid"]
        ]

        return WeldingWindow(
            window_start=samples[0]["timestamp"],
            window_end=samples[-1]["timestamp"],
            first_seq=samples[0]["seq"],
            last_seq=samples[-1]["seq"],
            current_samples_a=[
                item["current_A"] for item in samples
            ],
            voltage_samples_v=[
                item["voltage_V"] for item in samples
            ],
            travel_speed_samples_m_s=[
                item["travel_speed_m_s"] for item in samples
            ],
            missing_channels=missing_channels,
            stale_channels=[],
            invalid_message_sequences=invalid_message_sequences,
        )
