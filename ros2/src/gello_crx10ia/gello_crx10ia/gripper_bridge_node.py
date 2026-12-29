"""ROS 2 node: gated gripper command bridge (GELLO trigger [0..1] -> Robotiq / topic gripper)."""

from __future__ import annotations

from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String

from gello_crx10ia.config_models import ArmTeleopConfig, load_arm_config

try:
    from control_msgs.action import GripperCommand
    from rclpy.action import ActionClient
except ImportError:
    GripperCommand = None
    ActionClient = None


class GelloGripperBridgeNode(Node):
    """Forwards normalized trigger opening [0=open..1=closed] only while teleop state is ENGAGED."""

    def __init__(self, arm_cfg: Optional[ArmTeleopConfig] = None):
        super().__init__("gello_gripper_bridge_node")

        if arm_cfg is None:
            self.declare_parameter("config_file", "")
            self.declare_parameter("arm_key", "")
            cfg_file = self.get_parameter("config_file").get_parameter_value().string_value
            arm_key = self.get_parameter("arm_key").get_parameter_value().string_value or None
            if not cfg_file:
                raise ValueError("Parameter 'config_file' is required")
            arm_cfg = load_arm_config(cfg_file, arm_key=arm_key)

        self.arm_cfg = arm_cfg
        self.gcfg = arm_cfg.gripper_bridge
        self._engaged = False
        self._latest_norm: Optional[float] = None
        self._last_sent_norm: Optional[float] = None

        self._trig_sub = self.create_subscription(
            Float64, "leader/gripper_command", self._on_trigger, 10
        )
        self._state_sub = self.create_subscription(String, "teleop/state", self._on_state, 10)

        self._topic_pub = None
        self._action_client = None
        if (
            self.gcfg.mode == "robotiq_action"
            and GripperCommand is not None
            and ActionClient is not None
        ):
            self._action_client = ActionClient(self, GripperCommand, self.gcfg.action_name)
            self.get_logger().info(
                f"[{arm_cfg.arm_name}] Gripper bridge active (action: {self.gcfg.action_name})"
            )
        else:
            if self.gcfg.mode == "robotiq_action":
                self.get_logger().warn(
                    f"[{arm_cfg.arm_name}] control_msgs not found; falling back to topic_position"
                )
            self._topic_pub = self.create_publisher(Float64, self.gcfg.command_topic, 10)
            self.get_logger().info(
                f"[{arm_cfg.arm_name}] Gripper bridge active (topic: {self.gcfg.command_topic})"
            )

        period = 1.0 / max(1.0, self.gcfg.publish_rate_hz)
        self._timer = self.create_timer(period, self._on_timer)

    def _on_trigger(self, msg: Float64) -> None:
        self._latest_norm = max(0.0, min(1.0, float(msg.data)))

    def _on_state(self, msg: String) -> None:
        self._engaged = msg.data.strip() == "ENGAGED"

    def _on_timer(self) -> None:
        if not self.gcfg.enabled or not self._engaged or self._latest_norm is None:
            return
        if (
            self._last_sent_norm is not None
            and abs(self._latest_norm - self._last_sent_norm) < self.gcfg.deadband
        ):
            return

        target_pos = self.gcfg.open_position + self._latest_norm * (
            self.gcfg.closed_position - self.gcfg.open_position
        )
        if self._action_client is not None:
            if not self._action_client.server_is_ready():
                return
            goal = GripperCommand.Goal()
            goal.command.position = float(target_pos)
            goal.command.max_effort = float(self.gcfg.max_effort)
            self._action_client.send_goal_async(goal)
        elif self._topic_pub is not None:
            out = Float64()
            out.data = float(target_pos)
            self._topic_pub.publish(out)

        self._last_sent_norm = self._latest_norm


def main(args=None) -> None:
    rclpy.init(args=args)
    node: Optional[GelloGripperBridgeNode] = None
    try:
        node = GelloGripperBridgeNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
