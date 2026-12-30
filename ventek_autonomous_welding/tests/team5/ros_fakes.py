"""ROS-shaped messages and a stand-in for rclpy, for offline tests only.

They follow the public .msg definitions. Passing with them does not show that the code
works with a real ROS 2 installation or with Gazebo.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace as Msg

import gazebo_cell as cell
import numpy as np

SENSOR_FRAME = "ventek_welding_cell/link_6/oak_d_lite_camera"
SCAN_POSE = (0.15, -1.24, 2.37, 2.94, 1.83, 2.35)  # as in launch/team5_scan.launch.py
STAMP = 12_345_000_000


def header(stamp_ns=STAMP, frame_id=SENSOR_FRAME):
    stamp = Msg(sec=stamp_ns // 10**9, nanosec=stamp_ns % 10**9)
    return Msg(stamp=stamp, frame_id=frame_id)


def image(array, encoding, stamp_ns=STAMP, padding=0, big_endian=False, frame_id=SENSOR_FRAME):
    if big_endian:
        array = array.astype(array.dtype.newbyteorder(">"))
    rows = array.reshape(array.shape[0], -1)
    raw = np.frombuffer(rows.tobytes(), np.uint8).reshape(array.shape[0], -1)
    raw = np.pad(raw, ((0, 0), (0, padding)), constant_values=77)
    return Msg(header=header(stamp_ns, frame_id), height=array.shape[0], width=array.shape[1],
               encoding=encoding, is_bigendian=int(big_endian), step=raw.shape[1],
               data=raw.tobytes())


def camera_info(camera, stamp_ns=STAMP, frame_id=SENSOR_FRAME, **changes):
    k = [camera["fx"], 0.0, camera["cx"], 0.0, camera["fy"], camera["cy"], 0.0, 0.0, 1.0]
    message = Msg(
        header=header(stamp_ns, frame_id), width=camera["width"], height=camera["height"],
        distortion_model="plumb_bob", d=[0.0] * 5, k=k, r=np.eye(3).ravel().tolist(),
        p=[*k[:3], 0.0, *k[3:6], 0.0, *k[6:], 0.0], binning_x=0, binning_y=0,
        roi=Msg(x_offset=0, y_offset=0, width=0, height=0, do_rectify=False),
    )
    vars(message).update(changes)
    return message


def cloud(points, stamp_ns=STAMP):
    """Organised x, y, z, rgb cloud with 32-byte points, as Gazebo lays it out."""
    height, width = points.shape[:2]
    cells = np.zeros((height, width, 8), "<f4")
    cells[:, :, :3] = points
    fields = [Msg(name=n, offset=o, datatype=7, count=1)
              for n, o in (("x", 0), ("y", 4), ("z", 8), ("rgb", 16))]
    return Msg(header=header(stamp_ns), height=height, width=width, fields=fields,
               is_bigendian=False, point_step=32, row_step=32 * width, data=cells.tobytes())


def transform(matrix, parent="world", child="camera_optical_frame", stamp_ns=STAMP):
    r = matrix[:3, :3]
    values, vectors = np.linalg.eigh(np.array([  # K matrix: its main eigenvector is (x, y, z, w)
        [r[0, 0] - r[1, 1] - r[2, 2], r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[2, 1] - r[1, 2]],
        [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], r[1, 2] + r[2, 1], r[0, 2] - r[2, 0]],
        [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)],
    ]))
    x, y, z, w = map(float, vectors[:, values.argmax()])
    tx, ty, tz = map(float, matrix[:3, 3])
    return Msg(header=header(stamp_ns, parent), child_frame_id=child, transform=Msg(
        translation=Msg(x=tx, y=ty, z=tz), rotation=Msg(x=x, y=y, z=z, w=w)))


def body_from_optical():
    zero = cell.link_poses()
    return np.linalg.inv(zero["camera_link"]) @ zero[cell.CAMERA_FRAME]


def install_fake_ros(monkeypatch, messages, lookup):
    """Replace rclpy so that spin_once delivers ``messages`` as (topic, message) pairs."""

    class Time:
        def __init__(self, nanoseconds=0):
            self.nanoseconds = nanoseconds

        @classmethod
        def from_msg(cls, stamp):
            return cls(stamp.sec * 10**9 + stamp.nanosec)

    class TransformException(Exception):
        pass

    class Node:
        def __init__(self):
            self.handlers = {}

        def create_subscription(self, kind, topic, handler, qos):
            self.handlers[topic] = handler
            return topic

        def get_clock(self):
            return Msg(now=lambda: Time(STAMP + 20_000_000))

        def destroy_node(self):
            self.handlers.clear()

    class Buffer:
        def __init__(self, node=None):
            pass

        def lookup_transform(self, target, source, time):
            found = lookup(target, source, time.nanoseconds)
            if found is None:
                raise TransformException("extrapolation into the past")
            return found

    queue = list(messages)

    def spin_once(node, timeout_sec=None):
        if queue:
            topic, message = queue.pop(0)
            node.handlers.get(topic, lambda _: None)(message)

    names = Msg(Image=object, CameraInfo=object, PointCloud2=object)
    contents = {
        "rclpy": {"create_node": lambda *a, **k: Node(), "spin_once": spin_once},
        "rclpy.parameter": {"Parameter": lambda *a, **k: None},
        "rclpy.qos": {"QoSProfile": lambda **k: k, "ReliabilityPolicy": Msg(RELIABLE=1)},
        "rclpy.time": {"Time": Time},
        "sensor_msgs": {}, "sensor_msgs.msg": vars(names),
        "tf2_ros": {"Buffer": Buffer, "TransformException": TransformException,
                    "TransformListener": lambda buffer, node: None},
    }
    for name, attributes in contents.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "src.team5_vision.sources.ros_live", raising=False)
