#!/usr/bin/env python3
"""Team 5 scan session: the VENTEK cell in Gazebo, held at a camera scan pose.

    ros2 launch launch/team5_scan.launch.py workpiece:=t_joint headless:=true

Run it from the source tree; no colcon build is needed. It uses the same world, Xacro,
topics and joint bridge as simulation.launch.py, with these differences:

- Joint states use simulation time. With wall-clock joint states the camera pose in TF
  never matches the image timestamps.
- The arm goes to a fixed scan pose instead of following GUI sliders. This is a
  simulation-only viewpoint, not a planned or approved robot motion.
- ``workpiece:=t_joint`` swaps the workpiece mesh in memory; no file is changed.
- ``headless:=true`` renders without a window.
"""

import os
import sys
import xml.etree.ElementTree as ElementTree
from xml.sax.saxutils import escape

import xacro
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESHES = {"nominal": "workpiece_nominal", "t_joint": "workpiece_t_joint"}
CAMERA = "/ventek/vision/camera"
# Calculated offline: 67% valid depth, one T-joint seam fully in view, table visible.
SCAN_POSE = "0.15,-1.24,2.37,2.94,1.83,2.35"


def start(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    joints = [float(x) for x in value("joints").split(",")]
    if len(joints) != 6:
        raise ValueError("joints needs six comma-separated angles in radians")
    urdf = os.path.join(ROOT, "urdf", "welding_cell", "welding_cell.urdf.xacro")
    robot = xacro.process_file(urdf).toxml()
    # Absolute paths: meshes resolve without an installed package or resource path.
    robot = robot.replace("package://ventek_autonomous_welding/", escape(f"file://{ROOT}/"))
    robot = robot.replace(MESHES["nominal"], MESHES[value("workpiece")])
    if value("hide_camera_housing").lower() == "true":
        # camera_oak_d_lite.dae spans X=[-0.015, +0.0115] around the sensor origin in camera_link,
        # causing Ogre2 in Gazebo Harmonic to occlude up to 91.4% of the frame at rotated wrist poses.
        # Removing only that visual in memory mirrors tests/team5/gazebo_cell.py without editing URDF.
        tree = ElementTree.fromstring(robot)
        for link in tree.findall("link"):
            if link.get("name") == "camera_link":
                for visual in list(link.findall("visual")):
                    link.remove(visual)
        robot = ElementTree.tostring(tree, encoding="unicode")

    gazebo = ["gz", "sim", "-r", os.path.join(ROOT, "simulation", "worlds", "welding_cell.sdf")]
    if value("headless").lower() == "true":
        gazebo += ["-s", "--headless-rendering"]
    sim_time = {"use_sim_time": True}
    names = [f"joint_a{i}" for i in range(1, 7)]
    commands = [
        f"/model/ventek_welding_cell/joint/{name}/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double"
        for name in names
    ]
    return [
        ExecuteProcess(cmd=gazebo, output="screen"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": ParameterValue(robot, value_type=str), **sim_time}]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             parameters=[sim_time], arguments=[
                 "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                 f"{CAMERA}/image@sensor_msgs/msg/Image[gz.msgs.Image",
                 f"{CAMERA}/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
                 f"{CAMERA}/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked",
                 f"{CAMERA}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                 *commands]),
        Node(package="joint_state_publisher", executable="joint_state_publisher",
             parameters=[{**sim_time, "zeros": dict(zip(names, joints))}]),
        ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "scripts", "joint_state_to_gz.py")]),
        TimerAction(period=4.0, actions=[
            Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-topic", "robot_description", "-name", "ventek_welding_cell"])]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("workpiece", default_value="t_joint", choices=sorted(MESHES)),
        DeclareLaunchArgument("headless", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("joints", default_value=SCAN_POSE,
                              description="joint_a1..a6 in radians, comma separated"),
        DeclareLaunchArgument("hide_camera_housing", default_value="true",
                              choices=["true", "false"],
                              description="Omit self-occluding camera_link visual in memory"),
        OpaqueFunction(function=start),
    ])
