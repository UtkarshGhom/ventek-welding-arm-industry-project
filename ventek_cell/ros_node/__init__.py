"""Optional, dependency-guarded ROS 2 bridge package for Team 2.

Importing this package never imports ``rclpy``; ROS 2 is loaded lazily only
when :class:`RclpyCellNode` is constructed. Pure-Python components
(:class:`CellBridge`, :class:`BridgeConfig`, :class:`InboundMessage`) work
without a ROS 2 installation.
"""

from __future__ import annotations

from ventek_cell.ros_node.cell_bridge import (
    AUTONOMY_COMMAND_CHANNEL,
    CHANNEL_BY_INBOUND_TOPIC,
    DEFAULT_EMERGENCY_STOP_SERVICE,
    DEFAULT_EXECUTE_WELD_SERVICE,
    DEFAULT_EXECUTION_STATUS_TOPIC,
    DEFAULT_FIXTURE_STATE_TOPIC,
    DEFAULT_MOVE_FIXTURE_SERVICE,
    DEFAULT_ROBOT_STATE_TOPIC,
    DEFAULT_STATE_TOPIC,
    INBOUND_TOPIC_BY_CHANNEL,
    TEAM2_SERVICE_NAMES,
    TEAM_BY_CHANNEL,
    TELEMETRY_TOPIC_BY_CHANNEL,
    BridgeConfig,
    BridgeError,
    BridgeSnapshotError,
    CellBridge,
    InboundMessage,
    RclpyCellNode,
    Ros2Bindings,
    Ros2UnavailableError,
    UnknownTopicError,
    create_ros_node,
)

__all__ = [
    "DEFAULT_STATE_TOPIC",
    "DEFAULT_ROBOT_STATE_TOPIC",
    "DEFAULT_FIXTURE_STATE_TOPIC",
    "DEFAULT_EXECUTION_STATUS_TOPIC",
    "DEFAULT_EXECUTE_WELD_SERVICE",
    "DEFAULT_MOVE_FIXTURE_SERVICE",
    "DEFAULT_EMERGENCY_STOP_SERVICE",
    "TEAM2_SERVICE_NAMES",
    "AUTONOMY_COMMAND_CHANNEL",
    "INBOUND_TOPIC_BY_CHANNEL",
    "TEAM_BY_CHANNEL",
    "TELEMETRY_TOPIC_BY_CHANNEL",
    "CHANNEL_BY_INBOUND_TOPIC",
    "BridgeError",
    "BridgeSnapshotError",
    "UnknownTopicError",
    "Ros2UnavailableError",
    "BridgeConfig",
    "InboundMessage",
    "CellBridge",
    "Ros2Bindings",
    "RclpyCellNode",
    "create_ros_node",
]
