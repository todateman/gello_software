"""Unit tests for CRX-10iA joint mapping, offset calibration, and multi-turn tracking."""

import math
import numpy as np
import pytest

from gello_crx10ia.config_models import DEFAULT_CRX10IA_JOINT_SIGNS
from gello_crx10ia.gello_kinematics import GelloJointMapper, compute_assembly_offsets


def test_compute_assembly_offsets_quarter_turn_recovery():
    signs = list(DEFAULT_CRX10IA_JOINT_SIGNS)  # [1, 1, 1, -1, 1, -1]
    true_offsets = np.array([0.0, math.pi / 2, math.pi, 1.5 * math.pi, math.pi / 2, math.pi])
    target_zero = np.zeros(6)
    # raw = offset + target * sign + small hand holding noise (~3 deg)
    rng = np.random.default_rng(42)
    raw = true_offsets + rng.uniform(-math.radians(3.0), math.radians(3.0), size=6)
    recovered = compute_assembly_offsets(raw, target_zero, signs, round_to_quarter_turn=True)
    np.testing.assert_allclose(recovered, true_offsets, atol=1e-9)


def test_asymmetric_j3_range_normalization():
    # CRX-10iA J3 range is [-71, +251] deg -> midpoint is +90 deg.
    # Starting at +210 deg should map to +210 deg (NOT -150 deg!).
    mapper = GelloJointMapper(
        joint_signs=[1, 1, 1, 1, 1, 1],
        assembly_offsets_rad=[0.0] * 6,
        use_gripper=False,
    )
    q_raw = np.radians([0.0, 0.0, 210.0, 0.0, 0.0, 0.0])
    q_mapped, grip = mapper.map_sample(q_raw)
    assert grip is None
    assert math.isclose(math.degrees(q_mapped[2]), 210.0, abs_tol=1e-6)


def test_multiturn_continuous_tracking_across_wrap_boundary():
    # Simulate J6 crossing +180 deg up to +215 deg with negative sign
    mapper = GelloJointMapper(
        joint_signs=[1, 1, 1, -1, 1, -1],
        assembly_offsets_rad=[0.0] * 6,
        use_gripper=True,
        gripper_open_rad=0.0,
        gripper_closed_rad=0.60,
    )
    # Start at J6 = +160 deg -> raw_j6 = -160 deg (mod 360 = +200 deg)
    angles_deg = [160.0, 175.0, 185.0, 200.0, 215.0, 190.0]
    for deg in angles_deg:
        raw_j6 = math.radians(-deg) % (2.0 * math.pi)
        raw = [0.0, 0.0, 0.0, 0.0, 0.0, raw_j6, 0.30]
        q, g = mapper.map_sample(raw)
        assert math.isclose(math.degrees(q[5]), deg, abs_tol=1e-5)
        assert math.isclose(g, 0.5, abs_tol=1e-5)


def test_gripper_normalization_clamping_and_inverted_range():
    mapper = GelloJointMapper(
        joint_signs=[1, 1, 1, -1, 1, -1],
        assembly_offsets_rad=[0.0] * 6,
        use_gripper=True,
        gripper_open_rad=1.0,
        gripper_closed_rad=0.4,  # inverted direction
    )
    _, g_open = mapper.map_sample([0.0] * 6 + [1.1])  # beyond open -> clamps to 0.0
    _, g_mid = mapper.map_sample([0.0] * 6 + [0.7])  # halfway -> 0.5
    _, g_closed = mapper.map_sample([0.0] * 6 + [0.2])  # beyond closed -> clamps to 1.0
    assert g_open == pytest.approx(0.0, abs=1e-6)
    assert g_mid == pytest.approx(0.5, abs=1e-6)
    assert g_closed == pytest.approx(1.0, abs=1e-6)
