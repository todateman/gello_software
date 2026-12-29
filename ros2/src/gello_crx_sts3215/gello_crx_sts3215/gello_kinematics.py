"""Joint-angle mapping, multi-turn unwrapping, and gripper normalization for FEETECH STS3215 CRX GELLO."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from gello_crx_sts3215.config_models import NUM_ARM_JOINTS, get_crx_model_spec


def wrap_around_center(angles_rad: np.ndarray, centers_rad: np.ndarray) -> np.ndarray:
    two_pi = 2.0 * math.pi
    return np.mod((angles_rad - centers_rad) + math.pi, two_pi) - math.pi + centers_rad


def compute_assembly_offsets(
    raw_arm_rad: Sequence[float],
    target_pose_rad: Sequence[float],
    joint_signs: Sequence[int],
    round_to_quarter_turn: bool = False,
) -> np.ndarray:
    """Compute assembly offsets so that (raw - offset) * sign == target_pose (mod 2*pi).

    Note: Because FEETECH STS3215 horns use a 25-tooth spline (14.4 deg steps rather than
    90 deg symmetry), continuous exact offsets (round_to_quarter_turn=False) are recommended
    by default for STS3215!
    """
    raw = np.asarray(raw_arm_rad, dtype=float)
    target = np.asarray(target_pose_rad, dtype=float)
    signs = np.asarray(joint_signs, dtype=float)
    if (
        raw.shape != (NUM_ARM_JOINTS,)
        or target.shape != (NUM_ARM_JOINTS,)
        or signs.shape != (NUM_ARM_JOINTS,)
    ):
        raise ValueError("Expected 6-element arrays for CRX arm joints")

    exact_offset = raw - target * signs
    if round_to_quarter_turn:
        step = math.pi / 2.0
        exact_offset = np.round(exact_offset / step) * step
    return np.mod(exact_offset, 2.0 * math.pi)


class GelloJointMapper:
    """Converts 12-bit single-turn STS3215 encoder readings to continuous multi-turn CRX joint angles."""

    def __init__(
        self,
        joint_signs: Sequence[int],
        assembly_offsets_rad: Sequence[float],
        use_gripper: bool = True,
        gripper_open_rad: float = 0.0,
        gripper_closed_rad: float = 0.61,
        robot_model: str = "crx10ia",
        midpoints_rad: Optional[np.ndarray] = None,
    ):
        self._signs = np.asarray(joint_signs, dtype=float)
        self._offsets = np.asarray(assembly_offsets_rad, dtype=float)
        if self._signs.shape != (NUM_ARM_JOINTS,) or self._offsets.shape != (NUM_ARM_JOINTS,):
            raise ValueError("joint_signs and assembly_offsets_rad must have length 6")
        self._robot_model = get_crx_model_spec(robot_model).model_id
        self._midpoints = (
            get_crx_model_spec(robot_model).joint_midpoints_rad.copy()
            if midpoints_rad is None
            else np.asarray(midpoints_rad, dtype=float)
        )
        self._use_gripper = bool(use_gripper)
        self._g_open = float(gripper_open_rad)
        self._g_closed = float(gripper_closed_rad)

        self._prev_raw_arm: Optional[np.ndarray] = None
        self._arm_pos: Optional[np.ndarray] = None
        self._prev_raw_grip: Optional[float] = None
        self._grip_unwrapped: Optional[float] = None

    def reset(self) -> None:
        self._prev_raw_arm = None
        self._arm_pos = None
        self._prev_raw_grip = None
        self._grip_unwrapped = None

    def map_sample(self, raw_joints_rad: Sequence[float]) -> Tuple[np.ndarray, Optional[float]]:
        raw = np.asarray(raw_joints_rad, dtype=float)
        expected = NUM_ARM_JOINTS + (1 if self._use_gripper else 0)
        if raw.shape != (expected,):
            raise ValueError(f"Expected {expected} raw joint values, got {raw.shape}")

        raw_arm = raw[:NUM_ARM_JOINTS]
        if self._prev_raw_arm is None or self._arm_pos is None:
            initial = (raw_arm - self._offsets) * self._signs
            self._arm_pos = wrap_around_center(initial, self._midpoints)
            self._prev_raw_arm = raw_arm.copy()
        else:
            # Incremental wrapped delta tracks multi-turn CRX joints seamlessly from 0..4095 STS3215 register
            raw_delta = np.mod((raw_arm - self._prev_raw_arm) + math.pi, 2.0 * math.pi) - math.pi
            self._arm_pos = self._arm_pos + raw_delta * self._signs
            self._prev_raw_arm = raw_arm.copy()

        gripper_norm: Optional[float] = None
        if self._use_gripper:
            raw_g = float(raw[NUM_ARM_JOINTS])
            if self._prev_raw_grip is None or self._grip_unwrapped is None:
                g_mid = 0.5 * (self._g_open + self._g_closed)
                self._grip_unwrapped = float(
                    np.mod((raw_g - g_mid) + math.pi, 2.0 * math.pi) - math.pi + g_mid
                )
                self._prev_raw_grip = raw_g
            else:
                dg = float(
                    np.mod((raw_g - self._prev_raw_grip) + math.pi, 2.0 * math.pi) - math.pi
                )
                self._grip_unwrapped += dg
                self._prev_raw_grip = raw_g

            span = self._g_closed - self._g_open
            gripper_norm = float(np.clip((self._grip_unwrapped - self._g_open) / span, 0.0, 1.0))

        return self._arm_pos.copy(), gripper_norm
