"""ROS 2 node: reads GELLO CRX-10iA leader arm (XL330) and publishes joint & gripper states."""

from __future__ import annotations

import math
from typing import Optional

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Int32

from gello_crx10ia.config_models import ArmTeleopConfig, load_arm_config
from gello_crx10ia.dynamixel_driver import (
    DynamixelDriverProtocol,
    FakeDynamixelDriver,
    open_xl330_driver_with_scan,
)
from gello_crx10ia.gello_kinematics import GelloJointMapper


class GelloLeaderNode(Node):
    """Publishes calibrated CRX-10iA leader joint states and normalized gripper command."""

    def __init__(self, arm_cfg: Optional[ArmTeleopConfig] = None):
        super().__init__("gello_leader_node")

        if arm_cfg is None:
            self.declare_parameter("config_file", "")
            self.declare_parameter("arm_key", "")
            self.declare_parameter("robot_model_override", "")
            self.declare_parameter("use_mock", False)
            self.declare_parameter("port_override", "")
            self.declare_parameter("mock_sine_demo", False)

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
                arm_cfg.validate()
            if self.get_parameter("use_mock").get_parameter_value().bool_value:
                arm_cfg.leader.use_mock = True
            port_ov = self.get_parameter("port_override").get_parameter_value().string_value
            if port_ov:
                arm_cfg.leader.port = port_ov
            self._mock_sine_demo = (
                self.get_parameter("mock_sine_demo").get_parameter_value().bool_value
            )
        else:
            self._mock_sine_demo = False

        self.arm_cfg = arm_cfg
        lcfg = arm_cfg.leader
        self._joint_names = arm_cfg.follower.joint_names

        # Open real or mock XL330 driver
        self._driver: DynamixelDriverProtocol
        if lcfg.use_mock:
            self._driver = FakeDynamixelDriver(ids=lcfg.all_motor_ids)
            self.get_logger().info(
                f"[{arm_cfg.arm_name}] Using FakeDynamixelDriver (mock mode) for IDs {lcfg.all_motor_ids}"
            )
        else:
            self._driver, active_baud = open_xl330_driver_with_scan(
                ids=lcfg.all_motor_ids,
                port=lcfg.port,
                desired_baudrate=lcfg.baudrate,
                auto_configure_baudrate=lcfg.auto_configure_baudrate,
            )
            self.get_logger().info(
                f"[{arm_cfg.arm_name}] Connected to XL330 IDs {lcfg.all_motor_ids} "
                f"on {lcfg.port} @ {active_baud} bps"
            )
            if lcfg.enable_virtual_spring_damper:
                self._driver.configure_virtual_spring_damper(
                    torque_enable=lcfg.torque_enable,
                    kp_p=lcfg.kp_p,
                    kp_i=lcfg.kp_i,
                    kp_d=lcfg.kp_d,
                    goal_position_rad=lcfg.goal_position_rad,
                    current_limit_ma=lcfg.current_limit_ma,
                )
                self.get_logger().info(
                    f"[{arm_cfg.arm_name}] Enabled XL330 virtual spring/damper "
                    f"(current limit {lcfg.current_limit_ma} mA)"
                )
            self._driver.start_polling()

        self._mapper = GelloJointMapper(
            joint_signs=lcfg.joint_signs,
            assembly_offsets_rad=lcfg.assembly_offsets_rad,
            use_gripper=lcfg.use_gripper,
            gripper_open_rad=lcfg.gripper_open_rad,
            gripper_closed_rad=lcfg.gripper_closed_rad,
            robot_model=arm_cfg.robot_model,
        )

        # Publishers (scoped cleanly under node namespace)
        self._joint_pub = self.create_publisher(JointState, "leader/joint_states", 10)
        self._gripper_pub = self.create_publisher(Float64, "leader/gripper_command", 10)
        self._err_pub = self.create_publisher(Int32, "leader/bus_error_count", 10)

        self._t0 = self.get_clock().now().nanoseconds * 1e-9
        period = 1.0 / lcfg.publish_rate_hz
        self._timer = self.create_timer(period, self._on_timer)
        self._tick = 0

    def _on_timer(self) -> None:
        if (
            self.arm_cfg.leader.use_mock
            and self._mock_sine_demo
            and isinstance(self._driver, FakeDynamixelDriver)
        ):
            t = self.get_clock().now().nanoseconds * 1e-9 - self._t0
            amp = math.radians(10.0)
            q = [amp * math.sin(0.5 * t + i * 0.4) for i in range(6)]
            if self.arm_cfg.leader.use_gripper:
                g = self.arm_cfg.leader.gripper_open_rad + 0.5 * (1.0 - math.cos(t)) * (
                    self.arm_cfg.leader.gripper_closed_rad - self.arm_cfg.leader.gripper_open_rad
                )
                q.append(g)
            self._driver.set_mock_positions_rad(q)

        try:
            raw_rad = self._driver.get_joints_rad()
            arm_q, grip_norm = self._mapper.map_sample(raw_rad)
        except Exception as exc:
            self.get_logger().warn(
                f"[{self.arm_cfg.arm_name}] Leader read error: {exc}", throttle_duration_sec=1.0
            )
            return

        now_msg = self.get_clock().now().to_msg()
        js = JointState()
        js.header.stamp = now_msg
        js.name = list(self._joint_names)
        js.position = [float(v) for v in arm_q]
        self._joint_pub.publish(js)

        if grip_norm is not None:
            gmsg = Float64()
            gmsg.data = float(grip_norm)
            self._gripper_pub.publish(gmsg)

        self._tick += 1
        if self._tick % 20 == 0:
            emsg = Int32()
            emsg.data = int(self._driver.error_count)
            self._err_pub.publish(emsg)

    def destroy_node(self) -> bool:
        try:
            self._driver.close()
        except Exception:
            pass
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node: Optional[GelloLeaderNode] = None
    try:
        node = GelloLeaderNode()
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
