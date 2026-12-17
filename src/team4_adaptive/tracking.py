"""Bind external v0.1 contracts to the nominal weld stations used for tracking."""

import json
import sys
from datetime import datetime, timezone
from functools import lru_cache
from math import isclose, isfinite
from pathlib import Path

from jsonschema import Draft7Validator

from .adaptation import AdaptiveController, position, utc_time


@lru_cache(maxsize=3)
def _validator(name):
    roots = (Path(__file__).resolve().parents[2],
             Path(sys.prefix) / "share" / "ventek_autonomous_welding")
    for root in roots:
        path = root / "integration" / "schemas" / f"{name}.schema.json"
        if path.is_file():
            return Draft7Validator(json.loads(path.read_text(encoding="utf-8")),
                                   format_checker=Draft7Validator.FORMAT_CHECKER)
    raise FileNotFoundError(f"Cannot locate the shared {name} schema")


class SeamTracker:
    """One selected seam and one immutable nominal plan revision in robot_base."""

    def __init__(self, trajectory, scene, *, trajectory_revision, joint_id, controller=None):
        _validator("trajectory").validate(trajectory)
        _validator("scene").validate(scene)
        if (type(trajectory_revision) is not int or trajectory_revision < 0
                or not trajectory["trajectory_id"].strip() or not isinstance(joint_id, str)
                or not joint_id.strip()):
            raise ValueError("A trajectory ID, nonnegative revision and selected joint are required")
        if (trajectory["coordinate_frame"] != "robot_base"
                or trajectory["status"] != "VALIDATED_CANDIDATE"
                or trajectory["next_action"] != "READY_FOR_SIMULATION"
                or any(trajectory["validation"][check] != "PASS"
                       for check in ("ik", "joint_limits", "collision", "velocity_acceleration"))):
            raise ValueError("Tracking requires a validated nominal robot_base trajectory")
        if not scene["valid"] or scene["calibration_status"] != "VERIFIED":
            raise ValueError("Scene and calibration must be valid")
        matches = [j for j in scene["candidate_joints"] if j["joint_id"] == joint_id]
        if len(matches) != 1 or not matches[0]["valid"] or matches[0]["status"] in (
                "REJECTED", "REVIEW_REQUIRED"):
            raise ValueError("Selected joint is unavailable in the calibrated scene")
        self._stations = {i: position(wp["tcp_position_m"])
                          for i, wp in enumerate(trajectory["waypoints"]) if wp["phase"] == "WELD"}
        if not self._stations or None in self._stations.values():
            raise ValueError("A finite nominal weld station is required")
        self._times = {i: trajectory["waypoints"][i]["time_from_start_s"] for i in self._stations}
        if not all(isfinite(t) for t in self._times.values()) or any(
                self._times[i] >= self._times[i + 1] for i in self._times if i + 1 in self._times):
            raise ValueError("Adjacent weld stations require increasing finite times")
        self.trajectory_id = trajectory["trajectory_id"]
        self.revision = trajectory_revision
        self.joint_id = joint_id
        self.controller = controller if controller is not None else AdaptiveController()

    def _nominal_point(self, index, at_s):
        """Interpolate only between adjacent WELD stations of the selected plan."""
        if type(index) is not int or index not in self._stations:
            raise ValueError("Selected station is unavailable or outside the WELD phase")
        start = self._stations[index]
        if at_s is None:
            return start
        if type(at_s) not in (int, float) or not isfinite(at_s):
            raise ValueError("Selected station time must be finite seconds")
        if at_s == self._times[index]:
            return start
        if index + 1 not in self._stations or not self._times[index] < at_s <= self._times[index + 1]:
            raise ValueError("Selected time falls outside this weld segment")
        fraction = (at_s - self._times[index]) / (self._times[index + 1] - self._times[index])
        return tuple(a + fraction * (b - a) for a, b in zip(start, self._stations[index + 1]))

    def update(self, waypoint_index, observation, *, received_at=None, process_feedback=None,
               time_from_start_s=None):
        """Match a timestamped observation to the independently selected nominal station."""
        try:
            now = utc_time(received_at) if received_at is not None else datetime.now(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            return self.controller.process_deviation(
                self.trajectory_id, self.revision, self.joint_id, None, None,
                measured_at=None, waypoint_index=waypoint_index, rejection_reason="Invalid receipt clock",
            )
        sample = observation if isinstance(observation, dict) else {}
        reason = None
        try:
            nominal = self._nominal_point(waypoint_index, time_from_start_s)
        except (ValueError, OverflowError) as exc:
            nominal, reason = None, str(exc)
        if (sample.get("trajectory_id") != self.trajectory_id
              or type(sample.get("trajectory_revision")) is not int
              or sample["trajectory_revision"] != self.revision
              or sample.get("joint_id") != self.joint_id):
            reason = "Observation does not identify the active trajectory, revision and joint"
        elif type(sample.get("waypoint_index")) is not int or sample["waypoint_index"] != waypoint_index:
            reason = "Observation refers to a different nominal station"
        elif (sample.get("time_from_start_s") != time_from_start_s
              or type(sample.get("time_from_start_s")) is bool):
            reason = "Observation refers to a different time along the weld segment"
        elif sample.get("position_unit") != "m":
            reason = "Observation must use metres"

        # In this baseline the sensor supplies Y and Z at the nominal X station.
        observed = position(sample.get("position_m"))
        if reason is None and observed is not None:
            if isclose(observed[0], nominal[0], rel_tol=0, abs_tol=1e-12):
                observed = (nominal[0], observed[1], observed[2])
            else:
                reason = "Measured X does not match the nominal station"

        advisory = self._advisory(process_feedback, now) if process_feedback is not None else None
        return self.controller.process_deviation(
            self.trajectory_id, self.revision, self.joint_id,
            nominal, observed,
            measured_at=sample.get("timestamp"), received_at=now, frame_id=sample.get("frame_id"),
            valid=sample.get("valid"), waypoint_index=waypoint_index, rejection_reason=reason,
            process_advisory=advisory, time_from_start_s=time_from_start_s if nominal is not None else None,
        )

    def ready_for_revalidation(self, correction, *, now=None):
        """Check a queued local proposal against this stream before handing it to Team 6."""
        if (correction.get("action_requested") != "CORRECT_WITH_REVALIDATION"
                or correction.get("valid") is not True or correction.get("within_limits") is not True
                or correction.get("trajectory_id") != self.trajectory_id
                or correction.get("trajectory_revision") != self.revision
                or correction.get("joint_id") != self.joint_id or correction.get("seq") != self.controller.seq):
            return False
        try:
            check_time = utc_time(now) if now is not None else datetime.now(timezone.utc)
            return utc_time(correction.get("timestamp")) <= check_time <= utc_time(correction.get("expires_at"))
        except (TypeError, ValueError, OverflowError):
            return False

    def _advisory(self, feedback, now):
        """A process advisory supplies context only when its source window is fresh."""
        if (not _validator("process_feedback").is_valid(feedback) or not feedback["valid"]
                or feedback["frame_id"] != "robot_base" or feedback["data_quality"]["status"] != "OK"
                or feedback["data_quality"]["missing_channels"] or feedback["data_quality"]["stale_channels"]):
            return None
        try:
            window_start = utc_time(feedback["data_quality"]["window_start"])
            window_end = utc_time(feedback["data_quality"]["window_end"])
            published = utc_time(feedback["timestamp"])
        except (ValueError, TypeError, OverflowError):
            return None
        if (window_start <= window_end <= published <= now
                and (now - window_end).total_seconds() <= self.controller.timeout_s):
            return dict(feedback["advisory_team4"])
        return None
