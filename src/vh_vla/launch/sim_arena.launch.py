"""
sim_arena.launch.py
What:  Single-command full-stack ROS 2 + Gazebo Harmonic bringup for the sorting arena, robot,
       1 kHz controllers, dual-camera perception node and 50 Hz unified Simplex executor.
Core:  None (pure ROS 2 launch wiring).
Shell: Resolves params.yaml into controllers.yaml, expands Xacro and spawns Gazebo + ROS nodes.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _make_spawner(ctrl_name: str) -> Node:
    """
    Purpose:    Creates a controller_manager spawner node synchronized to /clock.
    Input:      ctrl_name str, controller name configured in controllers.yaml.
    Output:     launch_ros.actions.Node.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    return Node(
        package="controller_manager",
        executable="spawner",
        arguments=[ctrl_name, "--controller-manager", "/controller_manager"],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )


def _build_nodes(context: LaunchContext, *args: object, **kwargs: object) -> list[object]:
    """
    Purpose:    Resolves params.yaml and Xacro at launch time and builds the full arena node graph.
    Input:      context LaunchContext, plus unused positional/keyword args from OpaqueFunction.
    Output:     list of ROS 2 launch actions (env, Gazebo, spawners, bridge, perception, executor).
    Complexity: O(n) in Xacro and YAML file size.
    Hazards:    Raises FileNotFoundError if params.yaml or URDF Xacro is missing.
    """
    del args, kwargs
    vla_share = Path(get_package_share_directory("vh_vla"))
    desc_share = Path(get_package_share_directory("vh_description"))
    om_parent = str(Path(get_package_share_directory("open_manipulator_description")).parent)

    params_path = LaunchConfiguration("params_yaml").perform(context)
    bridge_yaml = str(vla_share / "config" / "gz_bridge.yaml")
    robot_xacro = str(desc_share / "urdf" / "open_manipulator_dual_cam.urdf.xacro")

    # CONTRACT
    raw_ctrl = (vla_share / "config" / "controllers.yaml").read_text(encoding="utf-8")
    resolved_ctrl_path = Path(tempfile.gettempdir()) / "vh_v2_controllers_resolved.yaml"
    resolved_ctrl_path.write_text(
        raw_ctrl.replace("__PARAMS_YAML_PATH__", params_path), encoding="utf-8"
    )

    robot_urdf_xml = xacro.process_file(
        robot_xacro, mappings={"controllers_yaml": str(resolved_ctrl_path)}
    ).toxml()

    gui = LaunchConfiguration("gui")
    world = LaunchConfiguration("world")

    gz_launch = os.path.join(
        get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py"
    )
    existing_res = os.environ.get("GZ_SIM_RESOURCE_PATH", "")
    res_path = f"{om_parent}:{existing_res}" if existing_res else om_parent

    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_urdf_xml, "use_sim_time": True}],
        output="screen",
    )
    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-topic",
            "robot_description",
            "-name",
            "open_manipulator_x",
            "-x",
            "0.0",
            "-y",
            "0.0",
            "-z",
            "0.0",
        ],
        output="screen",
    )

    jsb_spawner = _make_spawner("joint_state_broadcaster")
    arm_spawner = _make_spawner("arm_controller")
    grip_spawner = _make_spawner("gripper_centering_controller")

    bridge_node = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[{"config_file": bridge_yaml, "use_sim_time": True}],
        output="screen",
    )
    perception_node = Node(
        package="vh_perception",
        executable="dual_cam_perception_node",
        parameters=[{"params_yaml_path": params_path, "use_sim_time": True}],
        output="screen",
    )
    executor_node = Node(
        package="vh_control",
        executable="simplex_executor_node",
        parameters=[
            {
                "params_yaml_path": params_path,
                "robot_description": robot_urdf_xml,
                "use_sim_time": True,
            }
        ],
        output="screen",
    )

    return [
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", res_path),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch),
            launch_arguments={"gz_args": ["-r -v 3 ", world], "on_exit_shutdown": "true"}.items(),
            condition=IfCondition(gui),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch),
            launch_arguments={
                "gz_args": ["-r -s -v 3 ", world],
                "on_exit_shutdown": "true",
            }.items(),
            condition=UnlessCondition(gui),
        ),
        rsp_node,
        spawn_robot,
        RegisterEventHandler(OnProcessExit(target_action=spawn_robot, on_exit=[jsb_spawner])),
        RegisterEventHandler(
            OnProcessExit(target_action=jsb_spawner, on_exit=[arm_spawner, grip_spawner])
        ),
        bridge_node,
        perception_node,
        executor_node,
    ]


def generate_launch_description() -> LaunchDescription:
    """
    Purpose:    Declares launch arguments (gui, world, params_yaml) and defers node assembly.
    Input:      None.
    Output:     LaunchDescription.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    vla_share = get_package_share_directory("vh_vla")
    default_world = os.path.join(vla_share, "worlds", "sorting_arena.sdf")
    default_params = os.path.join(vla_share, "config", "params.yaml")
    return LaunchDescription(
        [
            DeclareLaunchArgument("gui", default_value="false"),
            DeclareLaunchArgument("world", default_value=default_world),
            DeclareLaunchArgument("params_yaml", default_value=default_params),
            OpaqueFunction(function=_build_nodes),
        ]
    )
