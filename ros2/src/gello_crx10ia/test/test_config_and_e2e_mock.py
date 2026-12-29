"""Config validation, package syntax checks, and dual-arm closed-loop mock teleop E2E tests."""

import math
import py_compile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from gello_crx10ia.config_models import load_all_arm_configs, load_arm_config
from gello_crx10ia.dynamixel_driver import FakeDynamixelDriver
from gello_crx10ia.gello_kinematics import GelloJointMapper
from gello_crx10ia.safety_controller import SafetyTeleopController, TeleopState

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_all_yaml_configs_load_and_validate():
    single = load_arm_config(PKG_ROOT / "config" / "crx10ia_single.yaml")
    assert single.follower.controller_type == "forward_position"
    assert single.follower.joint_names == ["J1", "J2", "J3", "J4", "J5", "J6"]

    jtc = load_arm_config(PKG_ROOT / "config" / "crx10ia_single_jtc.yaml")
    assert jtc.follower.controller_type == "joint_trajectory"

    dual = load_all_arm_configs(PKG_ROOT / "config" / "crx10ia_dual.yaml")
    assert set(dual.keys()) == {"larm", "rarm"}
    assert dual["larm"].follower.joint_names == [f"larm_J{i}" for i in range(1, 7)]
    assert dual["rarm"].follower.joint_names == [f"rarm_J{i}" for i in range(1, 7)]


def test_all_python_and_xml_files_compile_cleanly():
    py_files = (
        list((PKG_ROOT / "gello_crx10ia").glob("*.py"))
        + list((PKG_ROOT / "launch").glob("*.py"))
        + [PKG_ROOT / "setup.py"]
    )
    assert len(py_files) >= 10
    for f in py_files:
        py_compile.compile(str(f), doraise=True)

    # Validate package.xml well-formedness
    tree = ET.parse(PKG_ROOT / "package.xml")
    assert tree.getroot().findtext("name") == "gello_crx10ia"


def test_dual_arm_mock_closed_loop_teleop_e2e():
    """Simulate 3 seconds (300 ticks @ 100 Hz) of dual-arm jittery human input -> safety bridge -> mock CRX-10iA."""
    dual = load_all_arm_configs(PKG_ROOT / "config" / "crx10ia_dual.yaml")
    rng = np.random.default_rng(123)

    for arm_name, cfg in dual.items():
        drv = FakeDynamixelDriver(ids=cfg.leader.all_motor_ids)
        mapper = GelloJointMapper(
            joint_signs=cfg.leader.joint_signs,
            assembly_offsets_rad=cfg.leader.assembly_offsets_rad,
            use_gripper=cfg.leader.use_gripper,
            gripper_open_rad=cfg.leader.gripper_open_rad,
            gripper_closed_rad=cfg.leader.gripper_closed_rad,
        )
        ctrl = SafetyTeleopController(cfg.safety)
        dt = 1.0 / cfg.safety.control_rate_hz
        max_vel = cfg.safety.get_max_vel_rad_s()
        soft_lim = cfg.safety.get_soft_limits_rad()

        robot_q = np.zeros(6)
        prev_cmd = robot_q.copy()
        prev_vel = np.zeros(6)
        engaged_count = 0

        for k in range(300):
            t = k * dt
            # Start smoothly from 0 (realistic engage from aligned pose), then move with hand tremor
            ramp = min(1.0, t / 0.3)
            smooth = ramp * np.array(
                [
                    0.25 * math.sin(1.2 * t),
                    0.20 * math.sin(1.0 * t),
                    0.30 * math.sin(0.8 * t),
                    0.40 * math.sin(1.5 * t),
                    0.25 * math.sin(1.1 * t),
                    0.50 * math.sin(1.3 * t),
                ]
            )
            jitter = rng.normal(0.0, math.radians(0.4), size=6)
            desired_arm = smooth + jitter
            # Convert desired CRX angles to raw XL330 motor angles
            raw_arm = desired_arm * np.asarray(cfg.leader.joint_signs) + np.asarray(
                cfg.leader.assembly_offsets_rad
            )
            raw_grip = 0.30 * (1.0 - math.cos(2.0 * t))
            drv.set_mock_positions_rad(list(raw_arm) + [raw_grip])

            leader_q, grip_norm = mapper.map_sample(drv.get_joints_rad())
            assert grip_norm is not None and 0.0 <= grip_norm <= 1.0

            ctrl.update_robot_state(robot_q, t)
            ctrl.update_leader(leader_q, t)
            ctrl.update_enable(True, t)
            res = ctrl.step(t)

            assert res.state in (
                TeleopState.SYNCING,
                TeleopState.ENGAGED,
            ), f"{arm_name} failed: {res}"
            assert res.command_rad is not None
            # Verify soft limits, velocity bounds, AND acceleration bounds at every tick
            assert np.all(res.command_rad >= soft_lim[:, 0] - 1e-9)
            assert np.all(res.command_rad <= soft_lim[:, 1] + 1e-9)
            step_vel = (res.command_rad - prev_cmd) / dt
            step_acc = np.abs(step_vel - prev_vel) / dt
            assert np.all(np.abs(step_vel) <= max_vel + 1e-5)
            assert np.all(step_acc <= cfg.safety.max_joint_acc_rad_s2 + 1e-3)

            if res.state == TeleopState.ENGAGED:
                engaged_count += 1
            prev_vel = step_vel
            prev_cmd = res.command_rad.copy()
            # Simulated follower tracks commanded position
            robot_q = res.command_rad.copy()

        assert engaged_count > 280, f"{arm_name} did not remain ENGAGED (only {engaged_count}/300)"
