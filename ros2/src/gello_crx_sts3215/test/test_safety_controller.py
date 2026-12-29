"""Unit tests for SafetyTeleopController (state machine, LPF, rate/acc limits, soft limits, faults)."""

import math
import numpy as np
import pytest

from gello_crx_sts3215.config_models import SafetyConfig, get_crx_model_spec
from gello_crx_sts3215.safety_controller import RobotHealth, SafetyTeleopController, TeleopState


def _make_ctrl(**overrides) -> SafetyTeleopController:
    cfg = SafetyConfig(**overrides)
    return SafetyTeleopController(cfg)


def test_starts_idle_and_emits_no_command():
    ctrl = _make_ctrl()
    res = ctrl.step(0.0)
    assert res.state == TeleopState.IDLE
    assert res.command_rad is None


def test_rejects_large_engage_mismatch():
    ctrl = _make_ctrl(max_engage_error_rad=math.radians(20.0))
    ctrl.update_robot_state(np.zeros(6), 1.0)
    ctrl.update_leader(np.array([math.radians(30.0), 0, 0, 0, 0, 0]), 1.0)
    ctrl.update_enable(True, 1.0)
    res = ctrl.step(1.01)
    assert res.state == TeleopState.IDLE
    assert res.command_rad is None
    assert "mismatch" in res.reason


def test_sync_ramp_converges_smoothly_to_engaged():
    ctrl = _make_ctrl(
        control_rate_hz=100.0,
        filter_cutoff_hz=0.0,
        sync_velocity_rad_s=0.2,
        sync_tolerance_rad=0.01,
        max_engage_error_rad=0.5,
    )
    t = 0.0
    robot_q = np.zeros(6)
    leader_q = np.array([0.20, 0.0, 0.0, 0.0, 0.0, 0.0])  # ~11.5 deg offset

    seen_syncing = False
    engaged_at = None
    prev_cmd = robot_q.copy()
    for step_idx in range(250):
        t = step_idx * 0.01
        ctrl.update_robot_state(robot_q, t)
        ctrl.update_leader(leader_q, t)
        ctrl.update_enable(True, t)
        res = ctrl.step(t)
        if res.state == TeleopState.SYNCING:
            seen_syncing = True
            assert res.command_rad is not None
            # Verify velocity respects sync_velocity_rad_s
            vel = np.max(np.abs(res.command_rad - prev_cmd)) / 0.01
            assert vel <= 0.2 + 1e-6
            prev_cmd = res.command_rad.copy()
            robot_q = res.command_rad.copy()
        elif res.state == TeleopState.ENGAGED:
            engaged_at = t
            break

    assert seen_syncing
    assert engaged_at is not None
    assert np.allclose(prev_cmd, leader_q, atol=0.015)


def test_velocity_and_acceleration_limits_enforced_in_engaged():
    ctrl = _make_ctrl(
        control_rate_hz=100.0,
        filter_cutoff_hz=0.0,
        velocity_scale=0.25,  # J1/J2 max = 30 deg/s = 0.5236 rad/s
        max_joint_acc_rad_s2=2.0,
        max_leader_jump_rad=0.5,
    )
    q0 = np.zeros(6)
    ctrl.update_robot_state(q0, 0.0)
    ctrl.update_leader(q0, 0.0)
    ctrl.update_enable(True, 0.0)
    r0 = ctrl.step(0.0)
    assert r0.state == TeleopState.ENGAGED

    # Apply large step within jump limit (15 deg on J1)
    target = np.array([math.radians(15.0), 0, 0, 0, 0, 0])
    max_vel_seen = 0.0
    max_acc_seen = 0.0
    prev_q = q0.copy()
    prev_v = np.zeros(6)
    dt = 0.01
    for i in range(1, 100):
        t = i * dt
        ctrl.update_robot_state(prev_q, t)
        ctrl.update_leader(target, t)
        ctrl.update_enable(True, t)
        res = ctrl.step(t)
        assert res.state == TeleopState.ENGAGED
        assert res.command_rad is not None
        v = (res.command_rad - prev_q) / dt
        a = (v - prev_v) / dt
        max_vel_seen = max(max_vel_seen, float(np.max(np.abs(v))))
        max_acc_seen = max(max_acc_seen, float(np.max(np.abs(a))))
        prev_q = res.command_rad.copy()
        prev_v = v

    assert max_vel_seen <= math.radians(30.0) + 1e-4
    assert max_acc_seen <= 2.0 + 1e-3
    assert math.isclose(prev_q[0], target[0], abs_tol=1e-3)


def test_soft_limits_clamp_inside_hardware_and_custom_range():
    # User accidentally asks for J4 [-250, +250] (exceeds hardware +/-190), plus a custom J6 range [30, 120]
    cfg = SafetyConfig(
        limit_margin_deg=5.0,
        soft_limits_deg=[
            [-185.0, 185.0],
            [-170.0, 170.0],
            [-65.0, 245.0],
            [-250.0, 250.0],  # must be clipped to [-185, +185]
            [-170.0, 170.0],
            [30.0, 120.0],
        ],
    )
    limits_deg = np.degrees(cfg.get_soft_limits_rad())
    assert limits_deg[3, 0] == pytest.approx(-185.0, abs=1e-6)
    assert limits_deg[3, 1] == pytest.approx(185.0, abs=1e-6)
    assert limits_deg[5, 0] == pytest.approx(30.0, abs=1e-6)
    assert limits_deg[5, 1] == pytest.approx(120.0, abs=1e-6)
    # Never exceeds hardware limits
    assert np.all(
        cfg.get_soft_limits_rad()[:, 0] > get_crx_model_spec("crx10ia").hard_limits_rad[:, 0]
    )
    assert np.all(
        cfg.get_soft_limits_rad()[:, 1] < get_crx_model_spec("crx10ia").hard_limits_rad[:, 1]
    )


def test_jump_fault_latches_until_enable_dropped():
    ctrl = _make_ctrl(max_leader_jump_rad=math.radians(15.0))
    q0 = np.zeros(6)
    ctrl.update_robot_state(q0, 0.0)
    ctrl.update_leader(q0, 0.0)
    ctrl.update_enable(True, 0.0)
    assert ctrl.step(0.0).state == TeleopState.ENGAGED

    # Sudden 40-deg serial corruption glitch
    ctrl.update_leader(np.array([math.radians(40.0), 0, 0, 0, 0, 0]), 0.01)
    res_fault = ctrl.step(0.01)
    assert res_fault.state == TeleopState.FAULT
    assert res_fault.command_rad is None

    # Stays FAULT even if leader recovers while enable is still True
    ctrl.update_leader(q0, 0.02)
    ctrl.update_enable(True, 0.02)
    assert ctrl.step(0.02).state == TeleopState.FAULT

    # Clearing requires dropping enable to False
    ctrl.update_enable(False, 0.03)
    assert ctrl.step(0.03).state == TeleopState.IDLE


def test_robot_health_estop_and_timeouts_halt_safely():
    ctrl = _make_ctrl(enable_timeout_sec=0.2, leader_timeout_sec=0.2)
    q0 = np.zeros(6)
    ctrl.update_robot_state(q0, 0.0)
    ctrl.update_leader(q0, 0.0)
    ctrl.update_enable(True, 0.0)
    assert ctrl.step(0.0).state == TeleopState.ENGAGED

    # Enable heartbeat timeout -> IDLE
    ctrl.update_robot_state(q0, 0.30)
    ctrl.update_leader(q0, 0.30)
    res_to = ctrl.step(0.30)
    assert res_to.state == TeleopState.IDLE
    assert res_to.command_rad is None

    # Re-engage, then trigger robot E-STOP -> FAULT
    ctrl.update_enable(True, 0.31)
    assert ctrl.step(0.31).state == TeleopState.ENGAGED
    ctrl.update_robot_health(RobotHealth(e_stopped=True))
    res_es = ctrl.step(0.32)
    assert res_es.state == TeleopState.FAULT
    assert res_es.command_rad is None
