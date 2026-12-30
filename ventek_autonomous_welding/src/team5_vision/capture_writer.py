"""Writes a live observation as a ``team5-capture/1`` directory.

    <capture>/manifest.json, depth.npy      the capture, read by ReplayCaptureSource
    <capture>/rgb.npy, points.npy           optional, for people and evaluation
    <capture>/recording.json                how it was recorded; not used by perception

A capture appears only when it is complete and replays to the same observation.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from .observation import (
    CalibrationRecord,
    CaptureError,
    CaptureTime,
    ClockDomain,
    DepthObservation,
    Frame,
    ReasonCode,
    SourceType,
)
from .sources.replay import (
    MANIFEST_NAME,
    MANIFEST_VERSION,
    ReplayCaptureSource,
    manifest_digest,
)

_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", re.ASCII)


def _time(time: CaptureTime) -> dict:
    return {"clock_domain": time.clock_domain.value, "stamp_ns": time.stamp_ns}


def _frame(frame: Frame) -> dict:
    return {"frame_id": frame.frame_id, "convention": frame.convention.value}


def _calibration(record: CalibrationRecord) -> dict:
    value = {
        "calibration_id": record.calibration_id, "status": record.status.value,
        "provenance": record.provenance.value,
    }
    if record.evidence_ref is not None:
        value["evidence_ref"] = record.evidence_ref
    return value


def _npy(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def build_manifest(observation: DepthObservation, depth_bytes: bytes) -> dict:
    camera, pose = observation.intrinsics, observation.world_from_sensor
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "capture_id": observation.capture_id,
        "source_type": observation.source_type.value,
        "capture_time": _time(observation.time),
        "sensor_frame": _frame(observation.sensor_frame),
        "depth": {
            "file": "depth.npy", "sha256": hashlib.sha256(depth_bytes).hexdigest(),
            "dtype": "float32", "shape": [camera.height, camera.width], "units": "m",
            "semantics": "optical_axis_z",
        },
        "intrinsics": {
            "model": "pinhole_rectified",
            **{k: getattr(camera, k) for k in ("width", "height", "fx", "fy", "cx", "cy")},
            "calibration": _calibration(camera.calibration),
        },
        "world_from_sensor": {
            "parent": _frame(pose.parent), "child": _frame(pose.child),
            "matrix": pose.parent_from_child.tolist(), "time": _time(pose.time),
            "calibration": _calibration(pose.calibration),
        },
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    return manifest


def write_capture(
    observation: DepthObservation,
    raw_depth_m: np.ndarray,
    root: "str | Path",
    extras: Optional[Mapping[str, np.ndarray]] = None,
    details: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Store one simulated observation under ``root``. Never overwrites a capture."""
    if (
        observation.source_type is not SourceType.SIMULATION
        or observation.time.clock_domain is not ClockDomain.SIMULATION
    ):
        raise CaptureError(ReasonCode.MALFORMED_MANIFEST, "only simulation can be recorded")
    if not _SAFE_NAME.fullmatch(observation.capture_id):
        raise CaptureError(
            ReasonCode.UNSAFE_PATH, f"{observation.capture_id!r} is not a plain directory name"
        )
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / observation.capture_id
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    depth_bytes = _npy(raw_depth_m)
    files = {"depth.npy": depth_bytes}
    files.update({f"{name}.npy": _npy(array) for name, array in (extras or {}).items()})
    if len(files) != 1 + len(extras or {}):
        raise ValueError("an extra array may not be called 'depth'")
    record = {
        "note": "Simulation. Not evidence of physical accuracy.",
        **(details or {}),
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    staging = Path(tempfile.mkdtemp(prefix=".incomplete-", dir=root))
    try:
        folder = staging / "capture"  # mkdtemp is private; the capture gets normal rights
        folder.mkdir()
        for name, data in files.items():
            (folder / name).write_bytes(data)
        for name, value in (
            (MANIFEST_NAME, build_manifest(observation, depth_bytes)), ("recording.json", record),
        ):
            text = json.dumps(value, indent=2, allow_nan=False) + "\n"
            (folder / name).write_bytes(text.encode("utf-8"))
        _check_replay(observation, ReplayCaptureSource(folder, observation.limits).capture())
        folder.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def _check_replay(original: DepthObservation, replayed: DepthObservation) -> None:
    pose, again = original.world_from_sensor, replayed.world_from_sensor
    same = (
        (original.capture_id, original.source_type, original.time, original.sensor_frame,
         original.intrinsics, original.quality)
        == (replayed.capture_id, replayed.source_type, replayed.time, replayed.sensor_frame,
            replayed.intrinsics, replayed.quality)
        and original.depth_m.tobytes() == replayed.depth_m.tobytes()
        and (pose.parent, pose.child, pose.time, pose.calibration)
        == (again.parent, again.child, again.time, again.calibration)
        and pose.parent_from_child.tobytes() == again.parent_from_child.tobytes()
    )
    if not same:
        raise CaptureError(ReasonCode.CHECKSUM_MISMATCH, "stored capture does not replay exactly")
