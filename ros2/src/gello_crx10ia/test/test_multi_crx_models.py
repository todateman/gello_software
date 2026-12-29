"""Multi-model tests covering FANUC CRX-5iA, CRX-10iA, CRX-10iA/L, and CRX-20iA/L."""

import math
from pathlib import Path

import numpy as np
import pytest

from gello_crx10ia.config_models import (
    load_arm_config,
    normalize_robot_model,
)
from gello_crx10ia.dynamixel_driver import FakeDynamixelDriver
from gello_crx10ia.gello_kinematics import GelloJointMapper
from gello_crx10ia.safety_controller import SafetyTeleopController, TeleopState

PKG_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "raw_name,expected",
    [
        ("CRX-5iA", "crx5ia"),
        ("CRX/5-10A", "crx5ia"),
        ("CRX-10iA", "crx10ia"),
        ("CRX/10-12A", "crx10ia"),
        ("CRX-10iA/L", "crx10ia_l"),
        ("CRX/10-14A", "crx10ia_l"),
        ("CRX-20iA/L", "crx20ia_l"),
        ("CRX/20-14A", "crx20ia_l"),
    ],
)
def test_model_alias_normalization(raw_name, expected):
    assert normalize_robot_model(raw_name) == expected


def test_per_model_yaml_limits_and_speeds():
    # CRX-5iA: J1 ±200 (soft ±195), J3 [-68, +248] (soft [-63, +243]), max vel J4=225 deg/s
    c5 = load_arm_config(PKG_ROOT / "config" / "crx5ia_single.yaml")
    assert c5.robot_model == "crx5ia"
    lim5 = np.degrees(c5.safety.get_soft_limits_rad())
    assert lim5[0, 1] == pytest.approx(195.0, abs=1e-5)
    assert lim5[2, 0] == pytest.approx(-63.0, abs=1e-5)
    assert lim5[2, 1] == pytest.approx(243.0, abs=1e-5)
    assert math.degrees(c5.safety.get_max_vel_rad_s()[3]) == pytest.approx(225.0 * 0.25, abs=1e-5)

    # CRX-10iA/L: J1 ±179.9 (soft ±174.9), J3 symmetric ±270 (soft ±265)
    c10l = load_arm_config(PKG_ROOT / "config" / "crx10ia_l_single.yaml")
    assert c10l.robot_model == "crx10ia_l"
    lim10l = np.degrees(c10l.safety.get_soft_limits_rad())
    assert lim10l[0, 1] == pytest.approx(174.9, abs=1e-5)
    assert lim10l[2, 0] == pytest.approx(-265.0, abs=1e-5)
    assert lim10l[2, 1] == pytest.approx(265.0, abs=1e-5)

    # CRX-20iA/L: same limits as 10iA/L, but lower official joint speeds [80, 80, 120, 112.5, 90, 112.5]
    c20l = load_arm_config(PKG_ROOT / "config" / "crx20ia_l_single.yaml")
    assert c20l.robot_model == "crx20ia_l"
    v20 = np.degrees(c20l.safety.get_max_vel_rad_s())
    np.testing.assert_allclose(
        v20, np.array([80.0, 80.0, 120.0, 112.5, 90.0, 112.5]) * 0.25, atol=1e-5
    )


def test_j3_midpoint_differs_between_short_and_long_crx_models():
    # CRX-5iA & CRX-10iA have J3 midpoint at +90 deg -> raw +210 deg maps to +210 deg
    for model in ("crx5ia", "crx10ia"):
        m = GelloJointMapper([1] * 6, [0.0] * 6, use_gripper=False, robot_model=model)
        q, _ = m.map_sample(np.radians([0, 0, 210.0, 0, 0, 0]))
        assert math.degrees(q[2]) == pytest.approx(210.0, abs=1e-5)

    # CRX-10iA/L & CRX-20iA/L have symmetric J3 [-270, +270] (midpoint 0 deg) -> raw -120 deg (=240 deg) maps to -120 deg!
    for model in ("crx10ia_l", "crx20ia_l"):
        m = GelloJointMapper([1] * 6, [0.0] * 6, use_gripper=False, robot_model=model)
        q, _ = m.map_sample(np.radians([0, 0, 240.0, 0, 0, 0]))
        assert math.degrees(q[2]) == pytest.approx(-120.0, abs=1e-5)


@pytest.mark.parametrize("model", ["crx5ia", "crx10ia", "crx10ia_l", "crx20ia_l"])
def test_all_four_models_closed_loop_tracking_and_velocity_clamping(model):
    cfg = load_arm_config(PKG_ROOT / "config" / f"{model}_single.yaml")
    drv = FakeDynamixelDriver(ids=cfg.leader.all_motor_ids)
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
        drv.set_mock_positions_rad(list(raw_arm) + [0.3])
        lq, gn = mapper.map_sample(drv.get_joints_rad())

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
