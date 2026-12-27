"""Replay tests: integrity, unsafe input and the absence of any fallback."""

import ast
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.team5_vision import VisionPerception
from src.team5_vision.observation import (
    CalibrationProvenance,
    CalibrationStatus,
    CaptureError,
    ClockDomain,
    ReasonCode,
    SourceType,
)
from src.team5_vision.sources import ReplayCaptureSource, replay

PKG_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEAM5 = PKG_ROOT / "src" / "team5_vision"
NEW_MODULES = [TEAM5 / "observation.py", TEAM5 / "config.py", *(TEAM5 / "sources").glob("*.py")]


@pytest.fixture
def capture_dir(tmp_path):
    """The nominal capture alone, without any ground truth nearby."""
    return Path(shutil.copytree(FIXTURES / "tjoint_nominal", tmp_path / "capture"))


def edit(capture_dir, change, sign=True):
    """Apply ``change`` and re-sign, so that the intended check is reached."""
    path = capture_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    if sign:
        manifest["manifest_sha256"] = replay.manifest_digest(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def put(*keys, value):
    def change(manifest):
        for key in keys[:-1]:
            manifest = manifest[key]
        manifest[keys[-1]] = value
    return change


def replace_depth(capture_dir, data):
    (capture_dir / "depth.npy").write_bytes(data)
    edit(capture_dir, put("depth", "sha256", value=hashlib.sha256(data).hexdigest()))


def npy(array, allow_pickle=False):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=allow_pickle)
    return stream.getvalue()


def assert_refused(code, capture_dir):
    with pytest.raises(CaptureError) as caught:
        ReplayCaptureSource(capture_dir).capture()
    assert caught.value.code is code, caught.value


class TestValidReplay:
    @pytest.mark.parametrize(
        "case", ["tjoint_nominal", "tjoint_translated", "tjoint_rotated", "tjoint_noisy"]
    )
    def test_repeated_loads_are_identical(self, case):
        source = ReplayCaptureSource(FIXTURES / case)
        first, second = source.capture(), source.capture()
        assert first.depth_m.tobytes() == second.depth_m.tobytes()
        assert first.valid_mask.tobytes() == second.valid_mask.tobytes()
        assert (
            first.world_from_sensor.parent_from_child.tobytes()
            == second.world_from_sensor.parent_from_child.tobytes()
        )
        for name in ("capture_id", "source_type", "time", "sensor_frame", "intrinsics",
                     "quality", "limits"):
            assert getattr(first, name) == getattr(second, name)

    def test_metadata_is_preserved(self, capture_dir):
        observation = ReplayCaptureSource(capture_dir).capture()
        assert observation.capture_id == "tjoint_nominal"
        assert observation.source_type is SourceType.SYNTHETIC
        assert observation.time.clock_domain is ClockDomain.SIMULATION
        assert observation.depth_m.shape == (120, 160)
        assert observation.calibration_status is CalibrationStatus.UNVERIFIED
        for record in (
            observation.intrinsics.calibration, observation.world_from_sensor.calibration
        ):
            assert record.provenance is CalibrationProvenance.SYNTHETIC

    def test_utc_capture(self, capture_dir):
        def change(manifest):
            time = {"clock_domain": "utc", "timestamp": "2026-12-27T05:30:00+05:30"}
            manifest["capture_time"] = manifest["world_from_sensor"]["time"] = time
        edit(capture_dir, change)
        time = ReplayCaptureSource(capture_dir).capture().time
        assert (time.clock_domain, time.stamp_ns) == (ClockDomain.UTC, 1_798_329_600_000_000_000)

    def test_line_ending_conversion_does_not_break_integrity(self, capture_dir):
        path = capture_dir / "manifest.json"
        text = path.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(text.replace(b"\n", b"\r\n"))
        ReplayCaptureSource(capture_dir).capture()


class TestIntegrity:
    @pytest.mark.parametrize("name", ["manifest.json", "depth.npy"])
    def test_missing_file(self, capture_dir, name):
        (capture_dir / name).unlink()
        assert_refused(ReasonCode.MISSING_FILE, capture_dir)

    def test_missing_directory(self, tmp_path):
        assert_refused(ReasonCode.MISSING_FILE, tmp_path / "absent")

    def test_changed_depth(self, capture_dir):
        path = capture_dir / "depth.npy"
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        assert_refused(ReasonCode.CHECKSUM_MISMATCH, capture_dir)

    def test_changed_manifest(self, capture_dir):
        edit(capture_dir, put("intrinsics", "fx", value=860.0), sign=False)
        assert_refused(ReasonCode.CHECKSUM_MISMATCH, capture_dir)

    @pytest.mark.parametrize("digest", ["", "abc", "G" * 64, None])
    def test_malformed_digest(self, capture_dir, digest):
        edit(capture_dir, put("depth", "sha256", value=digest))
        assert_refused(ReasonCode.MALFORMED_MANIFEST, capture_dir)


class TestManifest:
    @pytest.mark.parametrize(
        "data",
        [b"", b"{", b"[]", b"null", b"\xff\xfe", b'{"a": NaN}', b'{"a": 1e999}',
         b'{"a": 1, "a": 2}', b"[" * 60_000, b" " * (64 * 1024 + 1)],
        ids=["empty", "truncated", "list", "null", "encoding", "nan", "overflow", "duplicate",
             "nesting", "size"],
    )
    def test_malformed_json(self, capture_dir, data):
        (capture_dir / "manifest.json").write_bytes(data)
        assert_refused(ReasonCode.MALFORMED_MANIFEST, capture_dir)

    @pytest.mark.parametrize(
        "key",
        ["capture_id", "source_type", "capture_time", "sensor_frame", "depth", "intrinsics",
         "world_from_sensor"],
    )
    def test_missing_key(self, capture_dir, key):
        edit(capture_dir, lambda manifest: manifest.pop(key))
        assert_refused(ReasonCode.MALFORMED_MANIFEST, capture_dir)

    @pytest.mark.parametrize(
        "change, code",
        [
            (put("seams", value=[]), ReasonCode.MALFORMED_MANIFEST),
            (put("depth", "ground_truth", value="x"), ReasonCode.MALFORMED_MANIFEST),
            (put("source_type", value="mock"), ReasonCode.MALFORMED_MANIFEST),
            (put("source_type", value=[]), ReasonCode.MALFORMED_MANIFEST),
            (put("capture_id", value=""), ReasonCode.MALFORMED_MANIFEST),
            (put("manifest_version", value="team5-capture/2"), ReasonCode.UNSUPPORTED_VERSION),
            (put("depth", "units", value="mm"), ReasonCode.UNSUPPORTED_UNITS),
            (put("depth", "semantics", value="ray_range"), ReasonCode.UNSUPPORTED_UNITS),
            (put("depth", "dtype", value="uint16"), ReasonCode.INVALID_ARRAY),
            (put("depth", "shape", value=[160, 120]), ReasonCode.INVALID_ARRAY),
            (put("depth", "shape", value=[True, 120]), ReasonCode.INVALID_ARRAY),
            (put("intrinsics", "fx", value=0), ReasonCode.INVALID_INTRINSICS),
            (put("intrinsics", "fx", value=10**400), ReasonCode.INVALID_INTRINSICS),
            (put("intrinsics", "width", value=640), ReasonCode.INVALID_INTRINSICS),
            (put("intrinsics", "model", value="fisheye"), ReasonCode.INVALID_INTRINSICS),
            (put("world_from_sensor", value=None), ReasonCode.MISSING_TRANSFORM),
            (put("world_from_sensor", "matrix", value=[["1"] * 4] * 4),
             ReasonCode.INVALID_TRANSFORM),
            (put("world_from_sensor", "matrix", 0, value=[1.0]), ReasonCode.INVALID_TRANSFORM),
            (put("sensor_frame", "convention", value="body"), ReasonCode.INVALID_FRAME),
            (put("sensor_frame", "frame_id", value="camera_link"), ReasonCode.INVALID_FRAME),
            (put("intrinsics", "calibration", "status", value="VERIFIED"),
             ReasonCode.INVALID_CALIBRATION),
        ],
    )
    def test_invalid_value(self, capture_dir, change, code):
        edit(capture_dir, change)
        assert_refused(code, capture_dir)

    @pytest.mark.parametrize(
        "time, code",
        [
            ({"stamp_ns": 1_000_000_000}, ReasonCode.INVALID_TIMESTAMP),
            ({"clock_domain": "wall", "stamp_ns": 1}, ReasonCode.INVALID_TIMESTAMP),
            ("2026-12-27T00:00:00Z", ReasonCode.INVALID_TIMESTAMP),
            ({"clock_domain": "utc", "timestamp": "2026-12-27T00:00:00"},
             ReasonCode.INVALID_TIMESTAMP),
            ({"clock_domain": "utc", "stamp_ns": 1}, ReasonCode.MALFORMED_MANIFEST),
            ({"clock_domain": "utc", "timestamp": "2026-12-27T00:00:00Z"},
             ReasonCode.CLOCK_MISMATCH),
            ({"clock_domain": "simulation", "stamp_ns": 2_000_000_000},
             ReasonCode.STALE_TRANSFORM),
        ],
    )
    def test_invalid_capture_time(self, capture_dir, time, code):
        edit(capture_dir, put("capture_time", value=time))
        assert_refused(code, capture_dir)


class TestUnsafeInput:
    @pytest.mark.parametrize(
        "name",
        ["../outside.npy", "..\\outside.npy", "sub/../../outside.npy", "/outside.npy",
         "C:\\outside.npy", "C:outside.npy", "\\\\host\\share\\x.npy", "file:///outside.npy",
         "depth.npy:stream.npy", "./depth.npy", "..", "", ".hidden.npy", "depth.npy\n",
         "depth.npy\x00", "manifest.json", "depth.npz", "depth.pkl", None, 5],
    )
    def test_unsafe_path(self, capture_dir, name):
        shutil.copy(capture_dir / "depth.npy", capture_dir.parent / "outside.npy")
        edit(capture_dir, put("depth", "file", value=name))
        assert_refused(ReasonCode.UNSAFE_PATH, capture_dir)

    def test_link_out_of_the_capture(self, capture_dir):
        outside = capture_dir.parent / "outside.npy"
        (capture_dir / "depth.npy").rename(outside)
        try:
            (capture_dir / "depth.npy").symlink_to(outside)
        except OSError as exc:
            pytest.skip(f"this account cannot create symbolic links: {exc}")
        assert_refused(ReasonCode.UNSAFE_PATH, capture_dir)

    def test_resolved_path_must_stay_inside(self, capture_dir):
        """Containment check itself, for systems where links cannot be created."""
        (capture_dir.parent / "outside.npy").write_bytes(b"secret")
        with pytest.raises(CaptureError) as caught:
            replay._read_file(capture_dir, "../outside.npy", 100)
        assert caught.value.code is ReasonCode.UNSAFE_PATH

    def test_pickled_array_is_never_executed(self, capture_dir, tmp_path):
        marker = tmp_path / "executed"

        class Payload:
            def __reduce__(self):
                return (Path.touch, (marker,))

        replace_depth(capture_dir, npy(np.array([[Payload()]], dtype=object), allow_pickle=True))
        assert_refused(ReasonCode.INVALID_ARRAY, capture_dir)
        assert not marker.exists()

    def test_both_pickle_defences_are_active(self, capture_dir, monkeypatch):
        """Object arrays stop at the header; decoding forbids pickle as well."""
        calls = []
        original = np.load

        def record(*args, **kwargs):
            calls.append(kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(np, "load", record)
        ReplayCaptureSource(capture_dir).capture()
        assert calls == [{"allow_pickle": False}]
        replace_depth(capture_dir, npy(np.array([[None]], dtype=object), allow_pickle=True))
        edit(capture_dir, put("depth", "shape", value=[1, 1]))
        assert_refused(ReasonCode.INVALID_ARRAY, capture_dir)
        assert len(calls) == 1

    @pytest.mark.parametrize(
        "make",
        [
            lambda good: b"",
            lambda good: b"not an array",
            lambda good: good[:-4],
            lambda good: good + b"1234",
            lambda good: good.replace(b"(120, 160)", b"(990, 990)"),
            lambda good: good.replace(b"{'descr'", b"{{{descr'"),
            lambda good: npy(np.full((120, 160), 0.5)),
            lambda good: npy(np.full((120, 160), 500, dtype=np.uint16)),
            lambda good: npy(np.full((160, 120), 0.5, dtype=np.float32)),
        ],
        ids=["empty", "text", "truncated", "trailing", "false-shape", "bad-header", "float64",
             "uint16", "transposed"],
    )
    def test_invalid_array(self, capture_dir, make):
        replace_depth(capture_dir, make((capture_dir / "depth.npy").read_bytes()))
        assert_refused(ReasonCode.INVALID_ARRAY, capture_dir)

    def test_oversized_array(self, capture_dir, monkeypatch):
        monkeypatch.setattr(replay, "MAX_DEPTH_BYTES", 1000)
        assert_refused(ReasonCode.INVALID_ARRAY, capture_dir)


class TestIsolation:
    def test_insufficient_depth_is_refused(self):
        assert_refused(
            ReasonCode.INSUFFICIENT_DEPTH_COVERAGE, FIXTURES / "tjoint_insufficient_depth"
        )

    def test_failure_never_reaches_the_mock(self, capture_dir, monkeypatch):
        def forbidden(*args, **kwargs):
            raise AssertionError("replay used the synthetic mock")

        monkeypatch.setattr(VisionPerception, "__init__", forbidden)
        monkeypatch.setattr(VisionPerception, "scan_scene", forbidden)
        ReplayCaptureSource(capture_dir).capture()
        (capture_dir / "depth.npy").unlink()
        assert_refused(ReasonCode.MISSING_FILE, capture_dir)

    def test_only_the_capture_directory_is_opened(self, capture_dir, monkeypatch):
        """The capture is loaded with its ground truth absent."""
        opened = []
        original = Path.open

        def record(path, *args, **kwargs):
            opened.append(path)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", record)
        ReplayCaptureSource(capture_dir).capture()
        assert {path.name for path in opened} == {"manifest.json", "depth.npy"}
        assert {path.parent for path in opened} == {capture_dir.resolve()}

    def test_modules_do_not_import_the_mock(self):
        for path in NEW_MODULES:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or "", *(alias.name for alias in node.names)]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                assert not any("perception" in name.lower() for name in names), path

    def test_modules_contain_no_scene_coordinates(self):
        """Mock or fixture seam numbers must not appear in the source."""
        known = {0.442, 0.658, 0.0525, 0.785, 0.216, 0.108, 0.55, 0.775, 0.12, 0.24}
        for path in NEW_MODULES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            numbers = {n.value for n in ast.walk(tree)
                       if isinstance(n, ast.Constant) and isinstance(n.value, float)}
            assert not numbers & known, path

    def test_modules_parse_as_python_3_10(self):
        for path in [*NEW_MODULES, *Path(__file__).parent.glob("*.py")]:
            ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))

    def test_no_ros_or_heavy_dependency_is_loaded(self):
        code = (
            "import sys, src.team5_vision.sources; "
            "print([m for m in ('rclpy','cv_bridge','cv2','open3d','scipy','depthai') "
            "if m in sys.modules])"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=PKG_ROOT, capture_output=True, text=True,
            check=True, timeout=60,
        )
        assert result.stdout.strip() == "[]"
