"""Launch dual-arm GELLO -> FANUC CRX cell teleoperation (/larm and /rarm, any CRX model)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def _make_arm_group(
    arm_key: str, cfg, model_override, use_mock, mock_sine, use_gripper, vel_scale, port_override
):
    return GroupAction(
        [
            PushRosNamespace(arm_key),
            Node(
                package="gello_crx10ia",
                executable="gello_leader",
                name="gello_leader_node",
                output="screen",
                parameters=[
                    {
                        "config_file": cfg,
                        "arm_key": arm_key,
                        "robot_model_override": model_override,
                        "use_mock": use_mock,
                        "mock_sine_demo": mock_sine,
                        "port_override": port_override,
                    }
                ],
            ),
            Node(
                package="gello_crx10ia",
                executable="gello_teleop_bridge",
                name="gello_teleop_bridge_node",
                output="screen",
                parameters=[
                    {
                        "config_file": cfg,
                        "arm_key": arm_key,
                        "robot_model_override": model_override,
                        "velocity_scale_override": vel_scale,
                    }
                ],
            ),
            Node(
                package="gello_crx10ia",
                executable="gello_gripper_bridge",
                name="gello_gripper_bridge_node",
                output="screen",
                condition=IfCondition(use_gripper),
                parameters=[
                    {
                        "config_file": cfg,
                        "arm_key": arm_key,
                    }
                ],
            ),
        ]
    )


def generate_launch_description():
    default_cfg = PathJoinSubstitution(
        [FindPackageShare("gello_crx10ia"), "config", "crx10ia_dual.yaml"]
    )
    cfg = LaunchConfiguration("config_file")
    use_mock = LaunchConfiguration("use_mock")
    mock_sine = LaunchConfiguration("mock_sine_demo")
    use_gripper = LaunchConfiguration("use_gripper")
    vel_scale = LaunchConfiguration("velocity_scale_override")
    left_port = LaunchConfiguration("left_port_override")
    right_port = LaunchConfiguration("right_port_override")
    left_model = LaunchConfiguration("left_robot_model_override")
    right_model = LaunchConfiguration("right_robot_model_override")

    return LaunchDescription(
        [
            DeclareLaunchArgument("config_file", default_value=default_cfg),
            DeclareLaunchArgument("left_robot_model_override", default_value=""),
            DeclareLaunchArgument("right_robot_model_override", default_value=""),
            DeclareLaunchArgument("use_mock", default_value="false"),
            DeclareLaunchArgument("mock_sine_demo", default_value="false"),
            DeclareLaunchArgument("use_gripper", default_value="true"),
            DeclareLaunchArgument("velocity_scale_override", default_value="-1.0"),
            DeclareLaunchArgument("left_port_override", default_value=""),
            DeclareLaunchArgument("right_port_override", default_value=""),
            _make_arm_group(
                "larm", cfg, left_model, use_mock, mock_sine, use_gripper, vel_scale, left_port
            ),
            _make_arm_group(
                "rarm", cfg, right_model, use_mock, mock_sine, use_gripper, vel_scale, right_port
            ),
        ]
    )
