"""Launch single-arm FEETECH STS3215 GELLO -> FANUC CRX teleoperation (all 4 CRX models)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot_model = LaunchConfiguration("robot_model")
    default_cfg = PathJoinSubstitution(
        [FindPackageShare("gello_crx_sts3215"), "config", [robot_model, "_single.yaml"]]
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_model",
                default_value="crx10ia",
                choices=["crx5ia", "crx10ia", "crx10ia_l", "crx20ia_l"],
            ),
            DeclareLaunchArgument("config_file", default_value=default_cfg),
            DeclareLaunchArgument("arm_key", default_value=""),
            DeclareLaunchArgument("namespace", default_value=""),
            DeclareLaunchArgument("use_mock", default_value="false"),
            DeclareLaunchArgument("mock_sine_demo", default_value="false"),
            DeclareLaunchArgument("use_gripper", default_value="true"),
            DeclareLaunchArgument("port_override", default_value=""),
            DeclareLaunchArgument("velocity_scale_override", default_value="-1.0"),
            DeclareLaunchArgument("controller_type_override", default_value=""),
            Node(
                package="gello_crx_sts3215",
                executable="gello_leader",
                name="gello_leader_node",
                namespace=LaunchConfiguration("namespace"),
                output="screen",
                parameters=[
                    {
                        "config_file": LaunchConfiguration("config_file"),
                        "arm_key": LaunchConfiguration("arm_key"),
                        "robot_model_override": robot_model,
                        "use_mock": LaunchConfiguration("use_mock"),
                        "mock_sine_demo": LaunchConfiguration("mock_sine_demo"),
                        "port_override": LaunchConfiguration("port_override"),
                    }
                ],
            ),
            Node(
                package="gello_crx_sts3215",
                executable="gello_teleop_bridge",
                name="gello_teleop_bridge_node",
                namespace=LaunchConfiguration("namespace"),
                output="screen",
                parameters=[
                    {
                        "config_file": LaunchConfiguration("config_file"),
                        "arm_key": LaunchConfiguration("arm_key"),
                        "robot_model_override": robot_model,
                        "velocity_scale_override": LaunchConfiguration("velocity_scale_override"),
                        "controller_type_override": LaunchConfiguration(
                            "controller_type_override"
                        ),
                    }
                ],
            ),
            Node(
                package="gello_crx_sts3215",
                executable="gello_gripper_bridge",
                name="gello_gripper_bridge_node",
                namespace=LaunchConfiguration("namespace"),
                output="screen",
                condition=IfCondition(LaunchConfiguration("use_gripper")),
                parameters=[
                    {
                        "config_file": LaunchConfiguration("config_file"),
                        "arm_key": LaunchConfiguration("arm_key"),
                    }
                ],
            ),
        ]
    )
