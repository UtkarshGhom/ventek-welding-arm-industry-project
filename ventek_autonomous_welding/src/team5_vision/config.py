"""Acceptance limits for Team 5 depth observations.

All values are provisional. The depth range follows ``config/camera_config.yaml``;
the coverage and transform-skew limits have not been measured on a real sensor.
The placeholder intrinsics in that file are deliberately not used here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ObservationLimits:
    min_depth_m: float = 0.2
    max_depth_m: float = 5.0
    min_valid_coverage: float = 0.5
    max_transform_skew_ns: int = 20_000_000
    world_frame: str = "assembly_world"
    # Frames with body axes in urdf/tool/welding_torch.urdf.xacro. Images labelled
    # with one of these must not be interpreted with optical axes.
    known_body_frames: tuple[str, ...] = (
        "camera_link",
        "camera_frame",
        "oak_d_lite_sensor_model/camera_sensor_link/oak_d_lite_camera",
        "ventek_welding_cell/camera_link/oak_d_lite_camera",
    )

    def __post_init__(self) -> None:
        if not (0 < self.min_depth_m < self.max_depth_m and math.isfinite(self.max_depth_m)):
            raise ValueError("depth limits must satisfy 0 < min < max < infinity")
        if not 0 < self.min_valid_coverage <= 1:
            raise ValueError("min_valid_coverage must be in (0, 1]")
        if type(self.max_transform_skew_ns) is not int or self.max_transform_skew_ns < 0:
            raise ValueError("max_transform_skew_ns must be a non-negative integer")
        if not self.world_frame:
            raise ValueError("world_frame must not be empty")
        object.__setattr__(self, "known_body_frames", tuple(self.known_body_frames))
