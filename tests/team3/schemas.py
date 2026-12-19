
"""Pydantic contracts for Team 3 synthetic welding telemetry.

The mock input contract is richer than the frozen Team 2 integration
contract so that downstream feature-engineering experiments can use
50-sample sensor windows.
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


SAMPLES_PER_WINDOW = 50


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DefectLabel(str, Enum):
    GOOD = "GOOD"
    BURN_THROUGH = "BURN_THROUGH"
    POROSITY = "POROSITY"
    UNDERCUT = "UNDERCUT"


class RobotKinematics(StrictModel):
    joint_positions_rad: List[float] = Field(min_length=6, max_length=6)
    tcp_position_m: List[float] = Field(min_length=3, max_length=3)
    tcp_orientation_xyzw: List[float] = Field(min_length=4, max_length=4)


class CellState(StrictModel):
    """One timestamped 50-sample synthetic welding window."""

    schema_version: str = "0.1"
    producer: str = "team3_mock"
    timestamp_us: int = Field(ge=0)
    sequence_id: int = Field(ge=0)

    current_samples_a: List[float] = Field(
        min_length=SAMPLES_PER_WINDOW, max_length=SAMPLES_PER_WINDOW
    )
    voltage_samples_v: List[float] = Field(
        min_length=SAMPLES_PER_WINDOW, max_length=SAMPLES_PER_WINDOW
    )

    robot: RobotKinematics
    gap_width_mm: float = Field(ge=0)
    temperature_c: float
    wire_feed_speed_mpm: float = Field(ge=0)
    linear_velocity_mms: float = Field(ge=0)
    tracking_error_mm: float

    @field_validator("current_samples_a", "voltage_samples_v")
    @classmethod
    def samples_must_be_finite(cls, values):
        import math
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Sensor samples must all be finite numbers")
        return values


class ProcessFeedback(StrictModel):
    """Team 3 advisory output contract."""

    schema_version: str = "0.1"
    producer: str = "team3"
    timestamp: str
    seq: int = Field(ge=0)
    frame_id: str
    valid: bool

    data_quality: dict
    features: dict
    anomaly: dict
    predictions: dict
    advisory_team4: dict
    supervisory_team1: dict
    model: dict

    # Team 4 adaptive-control feedback. This vector is an output,
    # not an inbound cell-state field. Units: metres.
    path_deviation_vector: Optional[List[float]] = Field(
        default=None, min_length=3, max_length=3
    )


class MockWeldingRecord(StrictModel):
    """Training/demo wrapper; label is mock-only, never runtime input."""

    cell_state: CellState
    label: DefectLabel

class MockWeldingRecord(CellState):
    """Training/demo record with a mock-only defect label."""

    label: DefectLabel
