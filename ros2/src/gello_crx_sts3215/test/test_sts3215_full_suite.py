"""Comprehensive test suite for gello_crx_sts3215 (STS3215 protocol, 4 CRX models, safety, mocked ROS 2)."""

import math
import py_compile
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from gello_crx_sts3215.config_models import (
    load_all_arm_configs,
    load_arm_config,
)
from gello_crx_sts3215.gello_kinematics import GelloJointMapper, compute_assembly_offsets
from gello_crx_sts3215.safety_controller import RobotHealth, SafetyTeleopController, TeleopState
from gello_crx_sts3215.servo_driver import (
    ADDR_STS_ID,
    ADDR_STS_LOCK,
    ADDR_STS_PRESENT_POSITION,
    ADDR_STS_TORQUE_ENABLE,
    FakeServoDriver,
    FeetechSTS3215Driver,
    STS_MODEL_NUMBER_3215,
    program_single_sts3215_id,
    pulses_to_rad,
)

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_all_files_compile_and_yaml_validate():
    py_files = (
        list((PKG_ROOT / "gello_crx_sts3215").glob("*.py"))
        + list((PKG_ROOT / "launch").glob("*.py"))
        + [PKG_ROOT / "setup.py"]
    )
    assert len(py_files) >= 11
    for f in py_files:
        py_compile.compile(str(f), doraise=True)

    tree = ET.parse(PKG_ROOT / "package.xml")
    assert tree.getroot().findtext("name") == "gello_crx_sts3215"

    for yname in (
        "crx5ia_single.yaml",
        "crx10ia_single.yaml",
        "crx10ia_single_jtc.yaml",
        "crx10ia_l_single.yaml",
        "crx20ia_l_single.yaml",
    ):
        cfg = load_arm_config(PKG_ROOT / "config" / yname)
        assert cfg.leader.servo_type == "feetech_sts3215"
        assert cfg.leader.baudrate == 1000000

    dual = load_all_arm_configs(PKG_ROOT / "config" / "crx10ia_dual.yaml")
    assert set(dual.keys()) == {"larm", "rarm"}


def test_sts3215_protocol_driver_and_id_programming_with_mock_sdk(monkeypatch):
    """Test real FeetechSTS3215Driver and EEPROM Lock/Unlock ID setup against a faithful scservo_sdk mock."""
    bus_state = {
        "servos": {
            sid: {
                ADDR_STS_TORQUE_ENABLE: 1,
                ADDR_STS_LOCK: 1,
                ADDR_STS_PRESENT_POSITION: (2048 + sid * 100) % 4096,
            }
            for sid in range(1, 8)
        },
        "writes": [],
    }

    class FakePortHandler:
        def __init__(self, port):
            self.port = port
            self.baud = None
            self.opened = False

        def openPort(self):
            self.opened = True
            return True

        def setBaudRate(self, b):
            self.baud = b
            return True

        def closePort(self):
            self.opened = False

    class FakePacketHandler:
        def __init__(self, protocol_end):
            assert protocol_end == 0  # MUST be STS/SMS little-endian protocol 0!

        def ping(self, ph, sid):
            if sid in bus_state["servos"]:
                return STS_MODEL_NUMBER_3215, 0, 0
            return 0, -1, 0

        def write1ByteTxRx(self, ph, sid, addr, val):
            bus_state["writes"].append((sid, addr, val))
            if addr == ADDR_STS_ID:
                assert (
                    bus_state["servos"][sid][ADDR_STS_LOCK] == 0
                ), "EEPROM must be unlocked before ID write!"
                bus_state["servos"][val] = bus_state["servos"].pop(sid)
            else:
                bus_state["servos"][sid][addr] = val
            return 0, 0

        def read2ByteTxRx(self, ph, sid, addr):
            return bus_state["servos"][sid][addr], 0, 0

        def getTxRxResult(self, rc):
            return f"rc={rc}"

    class FakeGroupSyncRead:
        def __init__(self, ph, pk, addr, length):
            self._ids = []

        def addParam(self, sid):
            self._ids.append(sid)
            return True

        def txRxPacket(self):
            return 0

        def isAvailable(self, sid, addr, length):
            return sid in bus_state["servos"]

        def getData(self, sid, addr, length):
            return bus_state["servos"][sid][addr]

    fake_scs = types.ModuleType("scservo_sdk")
    fake_scs.COMM_SUCCESS = 0
    fake_scs.PortHandler = FakePortHandler
    fake_scs.PacketHandler = FakePacketHandler
    fake_scs.GroupSyncRead = FakeGroupSyncRead
    monkeypatch.setitem(sys.modules, "scservo_sdk", fake_scs)

    # 1. Test FeetechSTS3215Driver startup, torque-off, and sync read
    drv = FeetechSTS3215Driver(ids=[1, 2, 3, 4, 5, 6, 7], port="/dev/mockACM0", baudrate=1000000)
    assert all(bus_state["servos"][sid][ADDR_STS_TORQUE_ENABLE] == 0 for sid in range(1, 8))
    q = drv.get_joints_rad()
    expected = pulses_to_rad([2048 + sid * 100 for sid in range(1, 8)])
    np.testing.assert_allclose(q, expected, atol=1e-9)
    drv.close()

    # 2. Test single-motor ID programming (unlock -> write ID -> lock -> verify ping)
    bus_state["servos"] = {
        1: {ADDR_STS_TORQUE_ENABLE: 1, ADDR_STS_LOCK: 1, ADDR_STS_PRESENT_POSITION: 2048}
    }
    old_id, model = program_single_sts3215_id(port="/dev/mockACM0", new_id=5, baudrate=1000000)
    assert old_id == 1
    assert model == STS_MODEL_NUMBER_3215
    assert 5 in bus_state["servos"]
    assert bus_state["servos"][5][ADDR_STS_LOCK] == 1


def test_sts3215_exact_offset_and_multiturn_tracking():
    # 25-tooth spline has arbitrary phase (e.g. 14.4 deg steps), so exact offsets recover 0.0000 rad error
    signs = [-1, -1, -1, 1, -1, 1]
    raw_zero = np.radians([23.4, 114.7, 291.2, 48.0, 175.6, 333.1])
    offsets = compute_assembly_offsets(raw_zero, np.zeros(6), signs, round_to_quarter_turn=False)
    mapper = GelloJointMapper(
        signs,
        offsets,
        use_gripper=True,
        gripper_open_rad=3.1416,
        gripper_closed_rad=3.7525,
        robot_model="crx10ia_l",
    )

    q0, g0 = mapper.map_sample(list(raw_zero) + [3.1416])
    np.testing.assert_allclose(q0, np.zeros(6), atol=1e-6)
    assert g0 == pytest.approx(0.0, abs=1e-6)

    # Rotate J3 continuously past +180 deg to +230 deg using wrapped 0..2pi STS3215 register
    for deg in [0.0, 60.0, 120.0, 175.0, 195.0, 230.0]:
        r = raw_zero.copy()
        r[2] = (raw_zero[2] + math.radians(deg) * signs[2]) % (2.0 * math.pi)
        q, _ = mapper.map_sample(list(r) + [3.447])
        assert math.degrees(q[2]) == pytest.approx(deg, abs=1e-4)


@pytest.mark.parametrize("model", ["crx5ia", "crx10ia", "crx10ia_l", "crx20ia_l"])
def test_all_four_models_sts3215_closed_loop_e2e(model):
    cfg = load_arm_config(PKG_ROOT / "config" / f"{model}_single.yaml")
    drv = FakeServoDriver(ids=cfg.leader.all_motor_ids)
    mapper = GelloJointMapper(
        joint_signs=cfg.leader.joint_signs,
        assembly_offsets_rad=cfg.leader.assembly_offsets_rad,
        use_gripper=True,
        gripper_open_rad=cfg.leader.gripper_open_rad,
        gripper_closed_rad=cfg.leader.gripper_closed_rad,
        robot_model=model,
    )
    ctrl = SafetyTeleopController(cfg.safety)
    dt = 1.0 / cfg.safety.control_rate_hz
    max_vel = cfg.safety.get_max_vel_rad_s()
    soft_lim = cfg.safety.get_soft_limits_rad()

    robot_q = np.zeros(6)
    prev_cmd = robot_q.copy()
    prev_vel = np.zeros(6)
    for k in range(150):
        t = k * dt
        ramp = min(1.0, t / 0.25)
        desired = ramp * np.array([0.3, 0.2, 0.25, 0.35, 0.2, 0.4]) * math.sin(1.5 * t)
        raw_arm = desired * np.asarray(cfg.leader.joint_signs)
        drv.set_mock_positions_rad(list(raw_arm) + [3.45])
        lq, gn = mapper.map_sample(drv.get_joints_rad())
        assert 0.0 <= gn <= 1.0

        ctrl.update_robot_state(robot_q, t)
        ctrl.update_leader(lq, t)
        ctrl.update_enable(True, t)
        res = ctrl.step(t)
        assert res.state in (TeleopState.SYNCING, TeleopState.ENGAGED)
        assert res.command_rad is not None
        assert np.all(res.command_rad >= soft_lim[:, 0] - 1e-9)
        assert np.all(res.command_rad <= soft_lim[:, 1] + 1e-9)
        v = (res.command_rad - prev_cmd) / dt
        a = np.abs(v - prev_vel) / dt
        assert np.all(np.abs(v) <= max_vel + 1e-5)
        assert np.all(a <= cfg.safety.max_joint_acc_rad_s2 + 1e-3)
        prev_vel = v
        prev_cmd = res.command_rad.copy()
        robot_q = res.command_rad.copy()

    assert ctrl.state == TeleopState.ENGAGED
    # Verify E-STOP trips FAULT immediately
    ctrl.update_robot_health(RobotHealth(e_stopped=True))
    assert ctrl.step(1.51).state == TeleopState.FAULT
