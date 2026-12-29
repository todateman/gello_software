"""ROS 2 node: safety-filtered teleoperation bridge from GELLO leader to FANUC CRX-10iA."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from gello_crx10ia.config_models import ArmTeleopConfig, NUM_ARM_JOINTS, load_arm_config
from gello_crx10ia.safety_controller import (
    RobotHealth,
    SafetyTeleopController,
    TeleopState,
)

# Optional fanuc_msgs import so this node runs even in mock environments without fanuc_msgs built
try:
    from fanuc_msgs.msg import RobotStatus as FanucRobotStatus
except ImportError:
    FanucRobotStatus = None


class GelloTeleopBridgeNode(Node):
    """Bridges GELLO leader joint states to FANUC CRX-10iA ros2_control with full safety gating."""

    def __init__(self, arm_cfg: Optional[ArmTeleopConfig] = None):
        super().__init__("gello_teleop_bridge_node")

        if arm_cfg is None:
            self.declare_parameter("config_file", "")
            self.declare_parameter("arm_key", "")
            self.declare_parameter("robot_model_override", "")
            self.declare_parameter("velocity_scale_override", -1.0)
            self.declare_parameter("controller_type_override", "")

            cfg_file = self.get_parameter("config_file").get_parameter_value().string_value
            arm_key = self.get_parameter("arm_key").get_parameter_value().string_value or None
            if not cfg_file:
                raise ValueError(
                    "Parameter 'config_file' must point to a valid gello_crx10ia YAML file"
                )
            arm_cfg = load_arm_config(cfg_file, arm_key=arm_key)

            rm_ov = self.get_parameter("robot_model_override").get_parameter_value().string_value
            if rm_ov:
                arm_cfg.robot_model = rm_ov
            vs_ov = (
                self.get_parameter("velocity_scale_override").get_parameter_value().double_value
            )
            if vs_ov > 0.0:
                arm_cfg.safety.velocity_scale = vs_ov
            ct_ov = (
                self.get_parameter("controller_type_override").get_parameter_value().string_value
            )
            if ct_ov:
                arm_cfg.follower.controller_type = ct_ov
            arm_cfg.validate()

        self.arm_cfg = arm_cfg
        self._joint_names = arm_cfg.follower.joint_names
        self._joint_index_map: Dict[str, int] = {
            name: i for i, name in enumerate(self._joint_names)
        }
        self._controller = SafetyTeleopController(arm_cfg.safety)
        self._last_logged_state: Optional[TeleopState] = None

        # Subscriptions
        self._leader_sub = self.create_subscription(
            JointState, "leader/joint_states", self._on_leader_joints, 10
        )
        self._robot_sub = self.create_subscription(
            JointState, arm_cfg.follower.joint_states_topic, self._on_robot_joints, 10
        )
        self._enable_sub = self.create_subscription(Bool, "teleop/enable", self._on_enable, 10)

        # Optional FANUC RobotStatus watchdog
        self._status_sub = None
        if arm_cfg.follower.monitor_robot_status:
            if FanucRobotStatus is not None:
                self._status_sub = self.create_subscription(
                    FanucRobotStatus,
                    arm_cfg.follower.robot_status_topic,
                    self._on_robot_status,
                    10,
                )
                self.get_logger().info(
                    f"[{arm_cfg.arm_name}] Subscribed to FANUC status: {arm_cfg.follower.robot_status_topic}"
                )
            else:
                self.get_logger().warn(
                    f"[{arm_cfg.arm_name}] fanuc_msgs not installed; skipping RobotStatus subscription "
                    "(safe for mock/RViz testing, install fanuc_msgs for real CRX hardware)"
                )

        # Command publisher (forward_position or joint_trajectory)
        self._ctrl_type = arm_cfg.follower.controller_type
        if self._ctrl_type == "forward_position":
            self._cmd_pub = self.create_publisher(
                Float64MultiArray, arm_cfg.follower.command_topic, 10
            )
        else:
            self._cmd_pub = self.create_publisher(
                JointTrajectory, arm_cfg.follower.command_topic, 10
            )

        # Diagnostics & state publishers
        self._state_pub = self.create_publisher(String, "teleop/state", 10)
        self._cmd_debug_pub = self.create_publisher(JointState, "teleop/filtered_command", 10)

        period = 1.0 / arm_cfg.safety.control_rate_hz
        self._timer = self.create_timer(period, self._on_timer)
        self._tick = 0

        self.get_logger().info(
            f"[{arm_cfg.arm_name}] Bridge ready | model={arm_cfg.robot_model} | mode={self._ctrl_type} | "
            f"cmd_topic={arm_cfg.follower.command_topic} | "
            f"vel_scale={arm_cfg.safety.velocity_scale:.2f} | "
            f"lpf={arm_cfg.safety.filter_cutoff_hz:.1f} Hz | joints={self._joint_names}"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _extract_ordered_joints(self, msg: JointState) -> Optional[np.ndarray]:
        if len(msg.position) < NUM_ARM_JOINTS:
            return None
        if len(msg.name) == len(msg.position) and msg.name:
            out = np.zeros(NUM_ARM_JOINTS, dtype=float)
            found = 0
            for name, pos in zip(msg.name, msg.position):
                idx = self._joint_index_map.get(name)
                if idx is not None:
                    out[idx] = float(pos)
                    found += 1
            if found == NUM_ARM_JOINTS:
                return out
            # Fallback if prefix was omitted in leader message (J1..J6)
            fallback_map = {f"J{i}": i - 1 for i in range(1, NUM_ARM_JOINTS + 1)}
            found = 0
            for name, pos in zip(msg.name, msg.position):
                idx = fallback_map.get(name)
                if idx is not None:
                    out[idx] = float(pos)
                    found += 1
            if found == NUM_ARM_JOINTS:
                return out
            return None
        return np.asarray(msg.position[:NUM_ARM_JOINTS], dtype=float)

    def _on_leader_joints(self, msg: JointState) -> None:
        q = self._extract_ordered_joints(msg)
        if q is not None:
            self._controller.update_leader(q, self._now_sec())

    def _on_robot_joints(self, msg: JointState) -> None:
        q = self._extract_ordered_joints(msg)
        if q is not None:
            self._controller.update_robot_state(q, self._now_sec())

    def _on_enable(self, msg: Bool) -> None:
        self._controller.update_enable(bool(msg.data), self._now_sec())

    def _on_robot_status(self, msg) -> None:
        health = RobotHealth(
            in_error=bool(msg.in_error),
            e_stopped=bool(msg.e_stopped),
            tp_enabled=bool(msg.tp_enabled),
            motion_possible=bool(msg.motion_possible),
        )
        self._controller.update_robot_health(health)

    def _publish_command(self, cmd_rad: np.ndarray) -> None:
        if self._ctrl_type == "forward_position":
            msg = Float64MultiArray()
            msg.data = [float(v) for v in cmd_rad]
            self._cmd_pub.publish(msg)
        else:
            traj = JointTrajectory()
            traj.header.stamp = self.get_clock().now().to_msg()
            traj.joint_names = list(self._joint_names)
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in cmd_rad]
            la = self.arm_cfg.follower.trajectory_lookahead_sec
            sec = int(la)
            nsec = int(round((la - sec) * 1e9))
            pt.time_from_start = Duration(sec=sec, nanosec=nsec)
            traj.points = [pt]
            self._cmd_pub.publish(traj)

        dbg = JointState()
        dbg.header.stamp = self.get_clock().now().to_msg()
        dbg.name = list(self._joint_names)
        dbg.position = [float(v) for v in cmd_rad]
        self._cmd_debug_pub.publish(dbg)

    def _on_timer(self) -> None:
        res = self._controller.step(self._now_sec())

        if res.command_rad is not None:
            self._publish_command(res.command_rad)

        if res.state != self._last_logged_state:
            msg_txt = f"[{self.arm_cfg.arm_name}] State -> {res.state.value}: {res.reason}"
            if res.state == TeleopState.FAULT:
                self.get_logger().error(msg_txt)
            elif res.state == TeleopState.ENGAGED:
                self.get_logger().info(msg_txt)
            else:
                self.get_logger().warn(msg_txt)
            self._last_logged_state = res.state
        elif res.state == TeleopState.IDLE and "mismatch" in res.reason:
            self.get_logger().warn(
                f"[{self.arm_cfg.arm_name}] {res.reason}", throttle_duration_sec=2.0
            )

        self._tick += 1
        if self._tick % 5 == 0 or res.state != self._last_logged_state:
            smsg = String()
            smsg.data = (
                res.state.value if res.state != TeleopState.FAULT else f"FAULT: {res.reason}"
            )
            self._state_pub.publish(smsg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node: Optional[GelloTeleopBridgeNode] = None
    try:
        node = GelloTeleopBridgeNode()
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
