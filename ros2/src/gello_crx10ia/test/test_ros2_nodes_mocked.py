"""Mocked rclpy integration tests for leader_node, teleop_bridge_node, and gripper_bridge_node."""

import importlib
import sys
import types
from pathlib import Path

import pytest

from gello_crx10ia.config_models import load_arm_config

PKG_ROOT = Path(__file__).resolve().parents[1]


def _install_fake_ros2_modules(monkeypatch):
    """Install lightweight fake rclpy + ROS 2 message modules so node logic runs without /opt/ros."""

    class _FakeTime:
        def __init__(self, ns=0):
            self.nanoseconds = ns

        def to_msg(self):
            return {"nanoseconds": self.nanoseconds}

    class _FakeClock:
        def __init__(self):
            self._ns = 1_000_000_000

        def advance(self, sec: float):
            self._ns += int(sec * 1e9)

        def now(self):
            return _FakeTime(self._ns)

    class _FakeLogger:
        def __init__(self):
            self.logs = []

        def info(self, msg, **kw):
            self.logs.append(("INFO", msg))

        def warn(self, msg, **kw):
            self.logs.append(("WARN", msg))

        def error(self, msg, **kw):
            self.logs.append(("ERROR", msg))

    class _FakePub:
        def __init__(self, msg_type, topic):
            self.msg_type = msg_type
            self.topic = topic
            self.messages = []

        def publish(self, msg):
            self.messages.append(msg)

    class _FakeNode:
        def __init__(self, name):
            self.name = name
            self._clock = _FakeClock()
            self._logger = _FakeLogger()
            self.pubs = {}
            self.subs = {}
            self.timers = []

        def get_clock(self):
            return self._clock

        def get_logger(self):
            return self._logger

        def create_publisher(self, msg_type, topic, qos):
            p = _FakePub(msg_type, topic)
            self.pubs[topic] = p
            return p

        def create_subscription(self, msg_type, topic, cb, qos):
            self.subs[topic] = cb
            return cb

        def create_timer(self, period, cb):
            self.timers.append((period, cb))
            return cb

        def destroy_node(self):
            return True

    # Message stubs
    class Header:
        def __init__(self):
            self.stamp = None

    class JointState:
        def __init__(self):
            self.header = Header()
            self.name = []
            self.position = []

    class Bool:
        def __init__(self, data=False):
            self.data = data

    class Float64:
        def __init__(self, data=0.0):
            self.data = data

    class Int32:
        def __init__(self, data=0):
            self.data = data

    class String:
        def __init__(self, data=""):
            self.data = data

    class Float64MultiArray:
        def __init__(self):
            self.data = []

    class Duration:
        def __init__(self, sec=0, nanosec=0):
            self.sec = sec
            self.nanosec = nanosec

    class JointTrajectoryPoint:
        def __init__(self):
            self.positions = []
            self.time_from_start = Duration()

    class JointTrajectory:
        def __init__(self):
            self.header = Header()
            self.joint_names = []
            self.points = []

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.init = lambda args=None: None
    rclpy_mod.spin = lambda node: None
    rclpy_mod.shutdown = lambda: None
    rclpy_mod.ok = lambda: True

    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = _FakeNode

    std_msgs = types.ModuleType("std_msgs")
    std_msgs_msg = types.ModuleType("std_msgs.msg")
    std_msgs_msg.Bool = Bool
    std_msgs_msg.Float64 = Float64
    std_msgs_msg.Int32 = Int32
    std_msgs_msg.String = String
    std_msgs_msg.Float64MultiArray = Float64MultiArray

    sensor_msgs = types.ModuleType("sensor_msgs")
    sensor_msgs_msg = types.ModuleType("sensor_msgs.msg")
    sensor_msgs_msg.JointState = JointState

    traj_msgs = types.ModuleType("trajectory_msgs")
    traj_msgs_msg = types.ModuleType("trajectory_msgs.msg")
    traj_msgs_msg.JointTrajectory = JointTrajectory
    traj_msgs_msg.JointTrajectoryPoint = JointTrajectoryPoint

    bi_msgs = types.ModuleType("builtin_interfaces")
    bi_msgs_msg = types.ModuleType("builtin_interfaces.msg")
    bi_msgs_msg.Duration = Duration

    for mod_name, mod in [
        ("rclpy", rclpy_mod),
        ("rclpy.node", rclpy_node_mod),
        ("std_msgs", std_msgs),
        ("std_msgs.msg", std_msgs_msg),
        ("sensor_msgs", sensor_msgs),
        ("sensor_msgs.msg", sensor_msgs_msg),
        ("trajectory_msgs", traj_msgs),
        ("trajectory_msgs.msg", traj_msgs_msg),
        ("builtin_interfaces", bi_msgs),
        ("builtin_interfaces.msg", bi_msgs_msg),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod)

    return types.SimpleNamespace(JointState=JointState, Bool=Bool, Float64=Float64, String=String)


def test_leader_bridge_and_gripper_nodes_forward_position_and_jtc(monkeypatch):
    msgs = _install_fake_ros2_modules(monkeypatch)
    # Reload node modules cleanly with mocked ROS 2
    for mname in (
        "gello_crx10ia.leader_node",
        "gello_crx10ia.teleop_bridge_node",
        "gello_crx10ia.gripper_bridge_node",
    ):
        if mname in sys.modules:
            del sys.modules[mname]
    leader_mod = importlib.import_module("gello_crx10ia.leader_node")
    bridge_mod = importlib.import_module("gello_crx10ia.teleop_bridge_node")
    grip_mod = importlib.import_module("gello_crx10ia.gripper_bridge_node")

    for cfg_name in ("crx10ia_single.yaml", "crx10ia_single_jtc.yaml"):
        cfg = load_arm_config(PKG_ROOT / "config" / cfg_name)
        cfg.leader.use_mock = True

        leader = leader_mod.GelloLeaderNode(arm_cfg=cfg)
        bridge = bridge_mod.GelloTeleopBridgeNode(arm_cfg=cfg)
        grip = grip_mod.GelloGripperBridgeNode(arm_cfg=cfg)

        # Feed leader timer -> bridge -> command output -> gripper
        leader._driver.set_mock_positions_rad([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.305])
        leader._on_timer()
        assert len(leader.pubs["leader/joint_states"].messages) == 1
        assert len(leader.pubs["leader/gripper_command"].messages) == 1
        assert leader.pubs["leader/gripper_command"].messages[0].data == pytest.approx(
            0.5, abs=1e-2
        )

        # Deliver scrambled joint order to bridge to verify name-based reordering!
        robot_js = msgs.JointState()
        robot_js.name = ["J6", "J5", "J4", "J3", "J2", "J1"]
        robot_js.position = [0.0, 0.0, 0.0, 0.0, 0.0, 0.04]

        for _ in range(30):
            bridge.get_clock().advance(0.01)
            bridge._on_robot_joints(robot_js)
            bridge._on_leader_joints(leader.pubs["leader/joint_states"].messages[-1])
            bridge._on_enable(msgs.Bool(True))
            bridge._on_timer()

        cmd_pub = bridge.pubs[cfg.follower.command_topic]
        assert len(cmd_pub.messages) > 0
        last_cmd = cmd_pub.messages[-1]
        if cfg.follower.controller_type == "forward_position":
            assert len(last_cmd.data) == 6
            assert last_cmd.data[0] == pytest.approx(0.05, abs=0.01)
        else:
            assert last_cmd.joint_names == ["J1", "J2", "J3", "J4", "J5", "J6"]
            assert len(last_cmd.points) == 1
            assert last_cmd.points[0].positions[0] == pytest.approx(0.05, abs=0.01)

        # Gripper bridge only publishes after receiving ENGAGED state
        grip._on_trigger(leader.pubs["leader/gripper_command"].messages[-1])
        grip._on_state(msgs.String("IDLE"))
        grip._on_timer()
        assert len(grip.pubs[cfg.gripper_bridge.command_topic].messages) == 0

        grip._on_state(msgs.String("ENGAGED"))
        grip._on_timer()
        assert len(grip.pubs[cfg.gripper_bridge.command_topic].messages) == 1
        assert grip.pubs[cfg.gripper_bridge.command_topic].messages[0].data == pytest.approx(
            0.35, abs=0.02
        )

        leader.destroy_node()
        bridge.destroy_node()
        grip.destroy_node()
