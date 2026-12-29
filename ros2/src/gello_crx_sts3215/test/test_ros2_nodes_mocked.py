"""Mocked rclpy integration tests for STS3215 leader, teleop bridge, and gripper bridge nodes."""

import importlib
import sys
import types
from pathlib import Path

import pytest

from gello_crx_sts3215.config_models import load_arm_config

PKG_ROOT = Path(__file__).resolve().parents[1]


def _install_fake_ros2(monkeypatch):
    class _FakeTime:
        def __init__(self, ns=0):
            self.nanoseconds = ns

        def to_msg(self):
            return {"nanoseconds": self.nanoseconds}

    class _FakeClock:
        def __init__(self):
            self._ns = 1_000_000_000

        def advance(self, sec):
            self._ns += int(sec * 1e9)

        def now(self):
            return _FakeTime(self._ns)

    class _FakeLogger:
        def info(self, msg, **kw):
            pass

        def warn(self, msg, **kw):
            pass

        def error(self, msg, **kw):
            pass

    class _FakePub:
        def __init__(self):
            self.messages = []

        def publish(self, msg):
            self.messages.append(msg)

    class _FakeNode:
        def __init__(self, name):
            self._clock = _FakeClock()
            self._logger = _FakeLogger()
            self.pubs = {}
            self.subs = {}

        def get_clock(self):
            return self._clock

        def get_logger(self):
            return self._logger

        def create_publisher(self, t, topic, qos):
            p = _FakePub()
            self.pubs[topic] = p
            return p

        def create_subscription(self, t, topic, cb, qos):
            self.subs[topic] = cb
            return cb

        def create_timer(self, period, cb):
            return cb

        def destroy_node(self):
            return True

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

    for mod_name, attrs in [
        (
            "rclpy",
            {
                "init": lambda args=None: None,
                "spin": lambda n: None,
                "shutdown": lambda: None,
                "ok": lambda: True,
            },
        ),
        ("rclpy.node", {"Node": _FakeNode}),
        ("std_msgs", {}),
        (
            "std_msgs.msg",
            {
                "Bool": Bool,
                "Float64": Float64,
                "Int32": Int32,
                "String": String,
                "Float64MultiArray": Float64MultiArray,
            },
        ),
        ("sensor_msgs", {}),
        ("sensor_msgs.msg", {"JointState": JointState}),
        ("trajectory_msgs", {}),
        (
            "trajectory_msgs.msg",
            {"JointTrajectory": JointTrajectory, "JointTrajectoryPoint": JointTrajectoryPoint},
        ),
        ("builtin_interfaces", {}),
        ("builtin_interfaces.msg", {"Duration": Duration}),
    ]:
        m = types.ModuleType(mod_name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, mod_name, m)

    return types.SimpleNamespace(JointState=JointState, Bool=Bool, String=String)


def test_sts3215_nodes_forward_position_and_jtc(monkeypatch):
    msgs = _install_fake_ros2(monkeypatch)
    for m in (
        "gello_crx_sts3215.leader_node",
        "gello_crx_sts3215.teleop_bridge_node",
        "gello_crx_sts3215.gripper_bridge_node",
    ):
        sys.modules.pop(m, None)
    leader_mod = importlib.import_module("gello_crx_sts3215.leader_node")
    bridge_mod = importlib.import_module("gello_crx_sts3215.teleop_bridge_node")
    grip_mod = importlib.import_module("gello_crx_sts3215.gripper_bridge_node")

    for yname in (
        "crx5ia_single.yaml",
        "crx10ia_single.yaml",
        "crx10ia_single_jtc.yaml",
        "crx20ia_l_single.yaml",
    ):
        cfg = load_arm_config(PKG_ROOT / "config" / yname)
        cfg.leader.use_mock = True
        leader = leader_mod.GelloLeaderNode(arm_cfg=cfg)
        bridge = bridge_mod.GelloTeleopBridgeNode(arm_cfg=cfg)
        grip = grip_mod.GelloGripperBridgeNode(arm_cfg=cfg)

        # J1 sign is -1 -> raw -0.05 rad maps to +0.05 rad; gripper midpoint 3.447 -> 0.50
        leader._driver.set_mock_positions_rad([-0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 3.447])
        leader._on_timer()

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
        last = cmd_pub.messages[-1]
        if cfg.follower.controller_type == "forward_position":
            assert last.data[0] == pytest.approx(0.05, abs=0.01)
        else:
            assert last.points[0].positions[0] == pytest.approx(0.05, abs=0.01)

        grip._on_trigger(leader.pubs["leader/gripper_command"].messages[-1])
        grip._on_state(msgs.String("ENGAGED"))
        grip._on_timer()
        assert grip.pubs[cfg.gripper_bridge.command_topic].messages[0].data == pytest.approx(
            0.35, abs=0.02
        )

        leader.destroy_node()
        bridge.destroy_node()
        grip.destroy_node()
