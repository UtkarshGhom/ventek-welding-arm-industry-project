
"""Shared, validated contracts for Team 3 telemetry and process feedback."""

from datetime import datetime
from math import isfinite
from typing import List, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


SAMPLES_PER_WINDOW = 50


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class ProcessValues(StrictModel):
    """Relevant process channels from one Team 2 message."""

    welding_active: bool
    current_A: Optional[float] = Field(...)
    voltage_V: Optional[float] = Field(...)
    travel_speed_m_s: Optional[float] = Field(...)

    @field_validator("current_A", "voltage_V", "travel_speed_m_s")
    @classmethod
    def values_must_be_finite(cls, value):
        if value is not None and not isfinite(value):
            raise ValueError("Process values must be finite numbers or None")
        return value

class CellStateMessage(BaseModel):
    """Validated Team 2 telemetry projection used by Team 3.

    This validates the fields Team 3 consumes. It is not a replacement
    for the complete frozen Team 2 JSON Schema.
    """

    model_config = ConfigDict(extra="allow")

    schema_version: str
    producer: str
    timestamp: datetime
    seq: int = Field(ge=0)
    frame_id: str
    valid: bool
    process: ProcessValues

    @field_validator("schema_version")
    @classmethod
    def check_version(cls, value):
        if value != "0.1":
            raise ValueError("Unsupported schema version")
        return value

    @field_validator("producer")
    @classmethod
    def check_producer(cls, value):
        if value != "team2":
            raise ValueError("Expected Team 2 producer")
        return value

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_be_timezone_aware(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timestamp must include a timezone")
        return value

class WeldingWindow(StrictModel):
    """A rolling window of 50 consecutive Team 2 telemetry messages."""

    window_start: datetime
    window_end: datetime
    first_seq: int = Field(ge=0)
    last_seq: int = Field(ge=0)

    current_samples_a: List[Optional[float]] = Field(
        min_length=SAMPLES_PER_WINDOW, max_length=SAMPLES_PER_WINDOW
    )
    voltage_samples_v: List[Optional[float]] = Field(
        min_length=SAMPLES_PER_WINDOW, max_length=SAMPLES_PER_WINDOW
    )
    travel_speed_samples_m_s: List[Optional[float]] = Field(
        min_length=SAMPLES_PER_WINDOW, max_length=SAMPLES_PER_WINDOW
    )

    missing_channels: List[str] = Field(default_factory=list)
    stale_channels: List[str] = Field(default_factory=list)
    invalid_message_sequences: List[int] = Field(default_factory=list)

    @field_validator(
        "current_samples_a",
        "voltage_samples_v",
        "travel_speed_samples_m_s",
    )
    @classmethod
    def samples_must_be_finite(cls, values):
        if any(value is not None and not isfinite(value) for value in values):
            raise ValueError("Samples must be finite numbers or None")
        return values

    @model_validator(mode="after")
    def validate_window_metadata(self):
        if self.first_seq > self.last_seq:
            raise ValueError("first_seq cannot exceed last_seq")

        if self.last_seq - self.first_seq != SAMPLES_PER_WINDOW - 1:
            raise ValueError("Window must contain 50 consecutive sequence numbers")

        if self.window_start.tzinfo is None or self.window_start.utcoffset() is None:
            raise ValueError("window_start must include a timezone")

        if self.window_end.tzinfo is None or self.window_end.utcoffset() is None:
            raise ValueError("window_end must include a timezone")

        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")

        return self

    @property
    def valid(self) -> bool:
        return (
            not self.missing_channels
            and not self.stale_channels
            and not self.invalid_message_sequences
        )


class DataQuality(StrictModel):
    status: str
    missing_channels: List[str]
    stale_channels: List[str]
    window_start: Optional[datetime]
    window_end: Optional[datetime]

    @field_validator("status")
    @classmethod
    def check_status(cls, value):
        if value not in {"OK", "DEGRADED", "STALE", "INVALID"}:
            raise ValueError("Invalid data quality status")
        return value


class Features(StrictModel):
    current_mean_A: Optional[float]
    voltage_mean_V: Optional[float]
    travel_speed_mean_m_s: Optional[float]
    tracking_error_mean_m: Optional[float]


class Anomaly(StrictModel):
    status: str
    score: Optional[float]
    label: Optional[str]
    method: str

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, value):
        if value == "NORMAL":
            return "OK"
        if value not in {"OK", "ANOMALY", "NOT_AVAILABLE"}:
            raise ValueError("Invalid anomaly status")
        return value

class Predictions(StrictModel):
    quality_score: Optional[float]
    defect_probability: Optional[float]
    seam_offset_m: Optional[float]
    uncertainty: Optional[float]
    status: str

    @field_validator("status")
    @classmethod
    def check_status(cls, value):
        if value not in {"OK", "NOT_AVAILABLE", "PREDICTED"}:
            raise ValueError("Invalid prediction status")
        return value


class AdvisoryTeam4(StrictModel):
    recommendation: str
    reason: str


class SupervisoryTeam1(StrictModel):
    alert: bool
    reason_code: str


class ModelInfo(StrictModel):
    name: str
    version: str


class ProcessFeedback(StrictModel):
    """Strict Team 3 output matching process_feedback.schema.json."""

    schema_version: str = "0.1"
    producer: str = "team3"
    timestamp: datetime
    seq: int = Field(ge=0)
    frame_id: str
    valid: bool

    data_quality: DataQuality
    features: Features
    anomaly: Anomaly
    predictions: Predictions
    advisory_team4: AdvisoryTeam4
    supervisory_team1: SupervisoryTeam1
    model: ModelInfo

    @field_validator("schema_version")
    @classmethod
    def check_version(cls, value):
        if value != "0.1":
            raise ValueError("Unsupported schema version")
        return value

    @field_validator("producer")
    @classmethod
    def check_producer(cls, value):
        if value != "team3":
            raise ValueError("Expected Team 3 producer")
        return value

    @field_validator("frame_id")
    @classmethod
    def check_frame_id(cls, value):
        if value != "robot_base":
            raise ValueError("Expected robot_base frame")
        return value

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_be_timezone_aware(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timestamp must include a timezone")
        return value
