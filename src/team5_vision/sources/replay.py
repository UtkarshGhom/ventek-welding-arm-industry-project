"""Replay of one recorded capture directory.

A capture is ``manifest.json`` plus one ``.npy`` depth image beside it. The
manifest format is strict: unknown, missing or duplicated keys are errors.

SHA-256 values detect corruption and accidental edits. They do not authenticate
who produced a capture, because anyone able to edit it can recompute them.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Type, TypeVar

import numpy as np

from ..config import ObservationLimits
from ..observation import (
    CalibrationProvenance,
    CalibrationRecord,
    CalibrationStatus,
    CameraIntrinsics,
    CaptureError,
    CaptureTime,
    ClockDomain,
    DepthObservation,
    Frame,
    FrameConvention,
    ReasonCode,
    RigidTransform,
    SourceType,
)
from .base import CaptureSource

MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = "team5-capture/1"
MAX_MANIFEST_BYTES = 64 * 1024
MAX_DEPTH_BYTES = 64 * 1024 * 1024

# A bare file name: no separators, drive letters, streams, "..", or hidden files.
_SAFE_ARRAY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\.npy", re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_E = TypeVar("_E", bound=Enum)


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """SHA-256 of the manifest content without its own ``manifest_sha256`` field.

    Canonical JSON is hashed instead of file bytes, so line-ending conversion by
    Git does not invalidate a capture.
    """
    content = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ReplayCaptureSource(CaptureSource):
    """Load the same capture from disk on every call, or raise ``CaptureError``."""

    def __init__(self, capture_dir: "str | Path", limits: Optional[ObservationLimits] = None):
        self._capture_dir = Path(capture_dir)
        self._limits = limits if limits is not None else ObservationLimits()

    def capture(self) -> DepthObservation:
        manifest = _parse_manifest(
            _read_file(self._capture_dir, MANIFEST_NAME, MAX_MANIFEST_BYTES)
        )
        if manifest.get("manifest_version") != MANIFEST_VERSION:
            raise CaptureError(
                ReasonCode.UNSUPPORTED_VERSION, f"manifest_version must be {MANIFEST_VERSION!r}"
            )
        _keys(
            manifest,
            "manifest",
            {
                "manifest_version", "manifest_sha256", "capture_id", "source_type",
                "capture_time", "sensor_frame", "depth", "intrinsics", "world_from_sensor",
            },
        )
        _check_digest(manifest["manifest_sha256"], manifest_digest(manifest), "manifest")

        intrinsics = _intrinsics(manifest["intrinsics"])
        # Everything that explains the depth is checked before the array is read.
        metadata = {
            "capture_id": manifest["capture_id"],
            "source_type": _enum(SourceType, manifest["source_type"], "source_type"),
            "time": _time(manifest["capture_time"], "capture_time"),
            "sensor_frame": _frame(manifest["sensor_frame"], "sensor_frame"),
            "intrinsics": intrinsics,
            "world_from_sensor": _transform(manifest["world_from_sensor"]),
        }
        depth = self._load_depth(manifest["depth"])
        return DepthObservation(depth_m=depth, limits=self._limits, **metadata)

    def _load_depth(self, spec: Any) -> np.ndarray:
        _keys(spec, "depth", {"file", "sha256", "dtype", "shape", "units", "semantics"})
        if spec["units"] != "m":
            raise CaptureError(
                ReasonCode.UNSUPPORTED_UNITS, f"depth units must be 'm', not {spec['units']!r}"
            )
        if spec["semantics"] != "optical_axis_z":
            raise CaptureError(
                ReasonCode.UNSUPPORTED_UNITS, "depth semantics must be 'optical_axis_z'"
            )
        name = spec["file"]
        if not isinstance(name, str) or not _SAFE_ARRAY_NAME.fullmatch(name):
            raise CaptureError(
                ReasonCode.UNSAFE_PATH, f"depth file {name!r} is not a plain .npy file name"
            )
        # The bytes that are hashed are the bytes that are decoded.
        data = _read_file(self._capture_dir, name, MAX_DEPTH_BYTES)
        _check_digest(spec["sha256"], hashlib.sha256(data).hexdigest(), name)
        return _decode_depth(data, spec["dtype"], spec["shape"])


def _read_file(directory: Path, name: str, limit: int) -> bytes:
    try:
        root = directory.resolve(strict=True)
        path = (root / name).resolve(strict=True)
        if path.parent != root:
            raise CaptureError(ReasonCode.UNSAFE_PATH, f"{name} leaves the capture directory")
        if not path.is_file():
            raise CaptureError(ReasonCode.MISSING_FILE, f"{name} is not a regular file")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except (OSError, RuntimeError) as exc:
        raise CaptureError(ReasonCode.MISSING_FILE, f"cannot read {name}: {exc}") from exc
    if len(data) > limit:
        code = (
            ReasonCode.MALFORMED_MANIFEST if name == MANIFEST_NAME else ReasonCode.INVALID_ARRAY
        )
        raise CaptureError(code, f"{name} is larger than {limit} bytes")
    return data


def _parse_manifest(data: bytes) -> dict:
    def unique(pairs: list) -> dict:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    def reject_constant(text: str) -> None:
        raise ValueError(f"{text} is not valid JSON")

    def finite(text: str) -> float:
        value = float(text)
        if value in (float("inf"), float("-inf")):
            raise ValueError(f"{text} is out of range")
        return value

    try:
        manifest = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=unique,
            parse_constant=reject_constant,
            parse_float=finite,
        )
    except (ValueError, RecursionError) as exc:
        raise CaptureError(ReasonCode.MALFORMED_MANIFEST, f"invalid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise CaptureError(ReasonCode.MALFORMED_MANIFEST, "manifest must be a JSON object")
    return manifest


def _decode_depth(data: bytes, dtype: Any, shape: Any) -> np.ndarray:
    code = ReasonCode.INVALID_ARRAY
    if dtype != "float32":
        raise CaptureError(code, f"depth dtype must be 'float32', not {dtype!r}")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(size) is not int or size <= 0 for size in shape)
    ):
        raise CaptureError(code, "depth shape must be [height, width]")
    # Validate the header first so that a false shape cannot trigger a large
    # allocation and object arrays are refused before any decoding.
    stream = io.BytesIO(data)
    try:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("only .npy format 1.0 is supported")
        actual_shape, _, actual_dtype = np.lib.format.read_array_header_1_0(stream)
    except Exception as exc:  # NumPy raises several unrelated types for bad headers.
        raise CaptureError(code, f"not a readable .npy file: {exc}") from exc
    if actual_dtype != np.dtype("<f4"):
        raise CaptureError(code, f"array holds {actual_dtype}, not little-endian float32")
    if list(actual_shape) != shape:
        raise CaptureError(code, f"array shape {actual_shape} does not match manifest {shape}")
    if len(data) - stream.tell() != shape[0] * shape[1] * 4:
        raise CaptureError(code, "array data is truncated or has trailing bytes")
    try:
        return np.load(io.BytesIO(data), allow_pickle=False)
    except (ValueError, OSError, EOFError) as exc:
        raise CaptureError(code, f"cannot decode array: {exc}") from exc


def _check_digest(expected: Any, actual: str, name: str) -> None:
    if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        raise CaptureError(
            ReasonCode.MALFORMED_MANIFEST, f"SHA-256 of {name} must be 64 lowercase hex digits"
        )
    if expected != actual:
        raise CaptureError(ReasonCode.CHECKSUM_MISMATCH, f"SHA-256 of {name} does not match")


def _keys(value: Any, name: str, required: set, optional: frozenset = frozenset()) -> None:
    if not isinstance(value, dict):
        raise CaptureError(ReasonCode.MALFORMED_MANIFEST, f"{name} must be an object")
    missing = sorted(required - value.keys())
    unknown = sorted(value.keys() - required - optional)
    if missing or unknown:
        raise CaptureError(
            ReasonCode.MALFORMED_MANIFEST, f"{name}: missing keys {missing}, unknown keys {unknown}"
        )


def _enum(kind: Type[_E], value: Any, name: str) -> _E:
    try:
        return kind(value)
    except ValueError as exc:
        raise CaptureError(
            ReasonCode.MALFORMED_MANIFEST,
            f"{name} must be one of {[member.value for member in kind]}, not {value!r}",
        ) from exc


def _time(value: Any, name: str) -> CaptureTime:
    domain = value.get("clock_domain") if isinstance(value, dict) else None
    if domain == ClockDomain.UTC.value:
        _keys(value, name, {"clock_domain", "timestamp"})
        return CaptureTime.from_rfc3339(value["timestamp"])
    if domain == ClockDomain.SIMULATION.value:
        _keys(value, name, {"clock_domain", "stamp_ns"})
        return CaptureTime(ClockDomain.SIMULATION, value["stamp_ns"])
    raise CaptureError(
        ReasonCode.INVALID_TIMESTAMP, f"{name} needs a clock_domain of 'utc' or 'simulation'"
    )


def _frame(value: Any, name: str) -> Frame:
    _keys(value, name, {"frame_id", "convention"})
    return Frame(value["frame_id"], _enum(FrameConvention, value["convention"], f"{name} convention"))


def _calibration(value: Any, name: str) -> CalibrationRecord:
    _keys(
        value, name, {"calibration_id", "status", "provenance"},
        frozenset({"calibrated_at", "evidence_ref"}),
    )
    calibrated_at = value.get("calibrated_at")
    return CalibrationRecord(
        calibration_id=value["calibration_id"],
        status=_enum(CalibrationStatus, value["status"], f"{name} status"),
        provenance=_enum(CalibrationProvenance, value["provenance"], f"{name} provenance"),
        calibrated_at=None if calibrated_at is None else CaptureTime.from_rfc3339(calibrated_at),
        evidence_ref=value.get("evidence_ref"),
    )


def _intrinsics(value: Any) -> CameraIntrinsics:
    _keys(
        value, "intrinsics",
        {"model", "width", "height", "fx", "fy", "cx", "cy", "calibration"},
    )
    if value["model"] != "pinhole_rectified":
        raise CaptureError(
            ReasonCode.INVALID_INTRINSICS, "only the 'pinhole_rectified' model is supported"
        )
    return CameraIntrinsics(
        **{key: value[key] for key in ("width", "height", "fx", "fy", "cx", "cy")},
        calibration=_calibration(value["calibration"], "intrinsics calibration"),
    )


def _transform(value: Any) -> Optional[RigidTransform]:
    if value is None:
        return None  # DepthObservation refuses this with MISSING_TRANSFORM.
    _keys(value, "world_from_sensor", {"parent", "child", "matrix", "time", "calibration"})
    matrix = value["matrix"]
    # NumPy would otherwise convert numeric strings and booleans silently.
    if not isinstance(matrix, list) or not all(
        isinstance(row, list) and all(type(item) in (int, float) for item in row)
        for row in matrix
    ):
        raise CaptureError(ReasonCode.INVALID_TRANSFORM, "matrix must be rows of numbers")
    return RigidTransform(
        parent=_frame(value["parent"], "transform parent"),
        child=_frame(value["child"], "transform child"),
        parent_from_child=matrix,
        time=_time(value["time"], "transform time"),
        calibration=_calibration(value["calibration"], "transform calibration"),
    )
