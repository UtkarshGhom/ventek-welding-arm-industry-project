"""Revision-bound absolute seam corrections for the simulation baseline."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from math import dist, hypot, isclose, isfinite
from numbers import Real

ZERO = (0.0, 0.0, 0.0)
_LOCAL_SAMPLE = object()


def utc_time(value):
    """Parse a clock reading without guessing a timezone."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Expected a timestamp with a UTC offset")
    return value.astimezone(timezone.utc)


def utc_text(value):
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def position(value):
    """Read exactly three finite coordinates without broadcasting or coercing strings."""
    try:
        coords = tuple(value)
        if len(coords) == 3 and all(isinstance(v, Real) and not isinstance(v, bool)
                                    and isfinite(v) for v in coords):
            return tuple(map(float, coords))
    except (TypeError, OverflowError):
        pass
    return None


class AdaptiveController:
    """One ordered stream of synchronized observations, processed serially."""

    def __init__(self, deadband_m=0.00005, max_correction_m=0.001, alpha_filter=0.8,
                 max_rate_m_s=0.00025, timeout_s=0.3, sample_period_s=0.1):
        settings = (deadband_m, max_correction_m, alpha_filter, max_rate_m_s,
                    timeout_s, sample_period_s)
        if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)
                   for v in settings):
            raise ValueError("Controller settings must be finite numbers")
        if not (0 <= deadband_m < max_correction_m and 0 < alpha_filter <= 1
                and max_rate_m_s > 0 and 0 < sample_period_s <= timeout_s):
            raise ValueError("Invalid deadband, envelope, filter, slew rate or timing")
        self.deadband_m = deadband_m
        self.max_correction_m = max_correction_m
        self.alpha_filter = alpha_filter
        self.max_rate_m_s = max_rate_m_s
        self.timeout_s = timeout_s
        self.sample_period_s = sample_period_s
        self.seq = 0
        self._key = None
        self._latest_revision = {}
        self._retired_keys = set()
        self._filtered = ZERO
        self._proposal = ZERO
        self._sample_time = None
        self._watermark = None
        self._last_request = None
        self._last_result = None

    def get_timestamp_utc(self):
        return utc_text(datetime.now(timezone.utc))

    def process_deviation(self, trajectory_id, trajectory_revision, joint_id,
                          planned_position_m, observed_position_m, *,
                          measured_at=_LOCAL_SAMPLE, received_at=None,
                          frame_id="robot_base", valid=True, waypoint_index=None,
                          rejection_reason=None, process_advisory=None, time_from_start_s=None):
        """Compare a pair at the same station. The five-argument form is a local sample."""
        now = utc_time(received_at) if received_at is not None else datetime.now(timezone.utc)
        plan = position(planned_position_m)
        observed = position(observed_position_m)
        delta = None
        if plan is not None and observed is not None and frame_id == "robot_base":
            delta = position(tuple(b - a for a, b in zip(plan, observed)))
        try:
            stamp = now if measured_at is _LOCAL_SAMPLE else utc_time(measured_at)
        except (TypeError, ValueError, OverflowError):
            stamp = None
        key = (trajectory_id, trajectory_revision, joint_id)
        good_id = isinstance(trajectory_id, str) and bool(trajectory_id.strip())
        good_joint = isinstance(joint_id, str) and bool(joint_id.strip())
        good_revision = type(trajectory_revision) is int and trajectory_revision >= 0
        problem = rejection_reason
        if not (good_id and good_joint and good_revision):
            problem = "Missing or invalid trajectory identity, revision or joint"
        elif key in self._retired_keys or trajectory_revision < self._latest_revision.get(trajectory_id, 0):
            problem = "Superseded trajectory, revision or joint"
        elif valid is not True or frame_id != "robot_base":
            problem = problem or "Observation is invalid or outside robot_base"
        elif delta is None:
            problem = problem or "Planned and observed positions must contain three finite metres"
        elif stamp is None or not 0 <= (now - stamp).total_seconds() <= self.timeout_s:
            problem = problem or "Observation timestamp is missing, invalid, stale or in the future"

        signature = (key, waypoint_index, time_from_start_s, plan, observed, stamp)
        if not problem and self._watermark is not None:
            if stamp < self._watermark:
                problem = "Out-of-order observation"
            elif stamp == self._watermark and key == self._key:
                if self._last_request == signature:
                    return deepcopy(self._last_result)
                problem = "Conflicting or superseded observation at this timestamp"

        filtered, proposal = ZERO, ZERO
        if problem:
            action, reason = "REQUEST_PAUSE", problem
            self._last_request = None
            if (key == self._key and stamp is not None and 0 <= (now - stamp).total_seconds() <= self.timeout_s
                    and (self._watermark is None or stamp > self._watermark)):
                self._watermark = stamp
        else:
            self._watermark = stamp
            if key != self._key:
                if self._key is not None:
                    self._retired_keys.add(self._key)
                self._key = key
                self._latest_revision[trajectory_id] = trajectory_revision
                self._filtered = self._proposal = ZERO
                self._sample_time = None
            dt = (stamp - self._sample_time).total_seconds() if self._sample_time else self.sample_period_s
            if dt > self.timeout_s:
                dt = self.sample_period_s  # Do not bank unused slew budget across a dropout.
            self._sample_time = stamp
            action, reason, filtered, proposal = self._evaluate_offset(delta, dt)

        self.seq += 1
        # v0.1 requires numeric triplets even on invalid packets. Mark unavailable
        # geometry explicitly so a consumer can discard the wire-format padding.
        geometry_ok = delta is not None
        result = {
            "schema_version": "0.1", "producer": "team4", "seq": self.seq,
            "timestamp": utc_text(now), "frame_id": "robot_base",
            "valid": not bool(problem),
            "trajectory_id": trajectory_id if good_id else "",
            "trajectory_revision": trajectory_revision if good_revision else 0,
            "joint_id": joint_id if good_joint else "",
            "measurement": {
                "planned_position_m": list(plan or ZERO),
                "observed_position_m": list(observed if geometry_ok else ZERO),
                "deviation_m": list(delta or ZERO),
            },
            "measurement_status": "AVAILABLE" if geometry_ok and not problem else "UNUSABLE",
            "source_timestamp": utc_text(stamp) if stamp else None,
            "waypoint_index": waypoint_index if type(waypoint_index) is int else None,
            "time_from_start_s": time_from_start_s,
            "filtered_offset_m": list(filtered),
            "proposed_absolute_offset_m": list(proposal),
            "within_limits": action in ("CORRECT_WITH_REVALIDATION", "NO_CORRECTION"),
            "action_requested": action, "speed_proposal_m_s": None, "confidence": None,
            "process_advisory": deepcopy(process_advisory),
            "reason": reason, "limits_profile": "SIMULATION_ASSUMPTIONS_ONLY",
        }
        if result["within_limits"]:
            result["expires_at"] = utc_text(stamp + timedelta(seconds=self.timeout_s))
        if not problem:
            self._last_request = signature
            self._last_result = deepcopy(result)
        return result

    def _evaluate_offset(self, delta, dt):
        magnitude = hypot(*delta)
        if magnitude > self.max_correction_m and not isclose(magnitude, self.max_correction_m, rel_tol=1e-12):
            return ("REQUEST_REPLAN", "Measured deviation exceeds maximum allowable limit before filtering",
                    ZERO, ZERO)

        filtered = ZERO
        if magnitude > self.deadband_m and not isclose(magnitude, self.deadband_m, rel_tol=1e-12):
            # Suppress subtraction roundoff at the exact envelope boundary.
            if magnitude > self.max_correction_m:
                delta = tuple(value * (self.max_correction_m / magnitude) for value in delta)
            weight = 1 - (1 - self.alpha_filter) ** (dt / self.sample_period_s)
            filtered = tuple(old + weight * (new - old) for old, new in zip(self._filtered, delta))
        self._filtered = filtered

        previous = self._proposal
        step = dist(previous, filtered)
        budget = self.max_rate_m_s * dt
        if step > budget:
            self._proposal = tuple(old + (new - old) * (budget / step)
                                   for old, new in zip(previous, filtered))
        else:
            self._proposal = filtered
        # Returning from a nonzero offset to nominal requires revalidation too.
        if self._proposal == ZERO and previous == ZERO:
            return "NO_CORRECTION", "Measurement is inside the deadband", filtered, ZERO
        return ("CORRECT_WITH_REVALIDATION", "Bounded absolute offset requires Team 6 revalidation",
                filtered, self._proposal)
