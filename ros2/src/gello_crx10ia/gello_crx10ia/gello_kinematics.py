"""Joint-angle mapping, multi-turn unwrapping, and gripper normalization for CRX-10iA GELLO."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from gello_crx10ia.config_models import (
    CRX10IA_HARD_LIMITS_RAD,
    NUM_ARM_JOINTS,
    get_crx_model_spec,
)

# Default midpoints for CRX-10iA (backward compatibility); per-model midpoints come from get_crx_model_spec(model)
CRX10IA_JOINT_MIDPOINTS_RAD: np.ndarray = CRX10IA_HARD_LIMITS_RAD.mean(axis=1)


def wrap_around_center(angles_rad: np.ndarray, centers_rad: np.ndarray) -> np.ndarray:
    """Wrap angles into [center - pi, center + pi) for each joint."""
    two_pi = 2.0 * math.pi
    return np.mod((angles_rad - centers_rad) + math.pi, two_pi) - math.pi + centers_rad


def compute_assembly_offsets(
    raw_arm_rad: Sequence[float],
    target_pose_rad: Sequence[float],
    joint_signs: Sequence[int],
    round_to_quarter_turn: bool = True,
) -> np.ndarray:
    """Compute assembly offsets so that (raw - offset) * sign == target_pose (mod 2*pi).

    Because XL330 horns have 4-fold symmetry (90 deg), rounding to the nearest pi/2
    recovers exact mechanical horn mounting offsets when the leader is held in a known pose.
    Set round_to_quarter_turn=False for continuous fine-offset calibration.
    """
    raw = np.asarray(raw_arm_rad, dtype=float)
    target = np.asarray(target_pose_rad, dtype=float)
    signs = np.asarray(joint_signs, dtype=float)
    if (
        raw.shape != (NUM_ARM_JOINTS,)
        or target.shape != (NUM_ARM_JOINTS,)
        or signs.shape != (NUM_ARM_JOINTS,)
    ):
        raise ValueError("Expected 6-element arrays for CRX-10iA arm joints")

    # target = (raw - offset) * sign  =>  offset = raw - target * sign  (since sign in {-1, +1})
    exact_offset = raw - target * signs
    if round_to_quarter_turn:
        step = math.pi / 2.0
        exact_offset = np.round(exact_offset / step) * step
    return np.mod(exact_offset, 2.0 * math.pi)


class GelloJointMapper:
    """Converts raw XL330 encoder angles to continuous CRX-10iA joint positions and normalized gripper value.

    On first reading, resolves XL330 power-on single-turn ambiguity by wrapping around CRX-10iA
    midpoints (e.g., J3 centered at +90 deg to cover [-71, +251] deg). Subsequent updates
    integrate wrapped raw deltas incrementally so multi-turn ranges (J1 ±190, J4 ±190, J6 ±225 deg)
    track continuously without wrap-around jumps.
    """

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
        """Map raw motor angles -> (arm_positions_rad [6], gripper_normalized [0.0=open..1.0=closed] | None)."""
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
            # Incremental wrapped delta preserves multi-turn continuity across 0 / 2*pi boundary
            raw_delta = np.mod((raw_arm - self._prev_raw_arm) + math.pi, 2.0 * math.pi) - math.pi
            self._arm_pos = self._arm_pos + raw_delta * self._signs
            self._prev_raw_arm = raw_arm.copy()

        gripper_norm: Optional[float] = None
        if self._use_gripper:
            raw_g = float(raw[NUM_ARM_JOINTS])
            if self._prev_raw_grip is None or self._grip_unwrapped is None:
                # Place initial reading closest to midpoint of [g_open, g_closed]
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
            norm = (self._grip_unwrapped - self._g_open) / span
            gripper_norm = float(np.clip(norm, 0.0, 1.0))

        return self._arm_pos.copy(), gripper_norm
