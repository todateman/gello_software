"""Pure-Python real-time safety controller for GELLO -> FANUC CRX-10iA teleoperation.

Why this layer is mandatory for FANUC CRX-10iA:
  FANUC's ros2_control forward_position_controller forwards joint position commands
  verbatim to the Stream Motion servo loop (500 Hz) with no smoothing, no step-size clamp,
  and no discontinuity guard. Furthermore, enabling external control via
  switch_control_state(START) raises gen_override to 100%, and exceeding hardware joint
  limits (e.g., J4 ±190 deg) trips SRVO-115.

State machine:
  IDLE     -> Safe standby; emits no commands.
  SYNCING  -> Smooth low-speed ramp from current robot pose to clamped leader pose.
  ENGAGED  -> Live filtered, soft-limited, velocity- and acceleration-clamped tracking.
  FAULT    -> Latched safety fault (jump, robot error, e-stop); requires enable=False to clear.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from gello_crx10ia.config_models import NUM_ARM_JOINTS, SafetyConfig


class TeleopState(str, enum.Enum):
    IDLE = "IDLE"
    SYNCING = "SYNCING"
    ENGAGED = "ENGAGED"
    FAULT = "FAULT"


@dataclass
class RobotHealth:
    """Optional robot status summary (populated from fanuc_msgs/RobotStatus when available)."""

    in_error: bool = False
    e_stopped: bool = False
    tp_enabled: bool = False
    motion_possible: bool = True


@dataclass
class ControlStepResult:
    """Output of one deterministic control cycle."""

    state: TeleopState
    command_rad: Optional[np.ndarray]  # None when IDLE or FAULT (do NOT publish!)
    reason: str
    max_tracking_error_rad: float
    soft_limit_clamped: bool


class SafetyTeleopController:
    """Deterministic safety filter, rate limiter, and sync-ramp state machine."""

    def __init__(self, cfg: SafetyConfig):
        cfg.validate()
        self.cfg = cfg
        self._soft_limits = cfg.get_soft_limits_rad()
        self._max_vel = cfg.get_max_vel_rad_s()
        self._max_acc = float(cfg.max_joint_acc_rad_s2)

        self._state = TeleopState.IDLE
        self._fault_reason = ""

        # Latest sensor snapshots with monotonic timestamps [sec]
        self._leader_q: Optional[np.ndarray] = None
        self._leader_ts: Optional[float] = None
        self._prev_leader_q: Optional[np.ndarray] = None

        self._robot_q: Optional[np.ndarray] = None
        self._robot_ts: Optional[float] = None

        self._enable_flag: bool = False
        self._enable_ts: Optional[float] = None

        self._robot_health = RobotHealth()

        # Internal continuous command/filter state
        self._filtered_leader_q: Optional[np.ndarray] = None
        self._cmd_q: Optional[np.ndarray] = None
        self._cmd_vel: np.ndarray = np.zeros(NUM_ARM_JOINTS, dtype=float)
        self._last_step_ts: Optional[float] = None

    @property
    def state(self) -> TeleopState:
        return self._state

    @property
    def fault_reason(self) -> str:
        return self._fault_reason

    @property
    def soft_limits_rad(self) -> np.ndarray:
        return self._soft_limits.copy()

    def update_leader(self, q_rad: np.ndarray, now_sec: float) -> None:
        q = np.asarray(q_rad, dtype=float)
        if q.shape != (NUM_ARM_JOINTS,) or not np.all(np.isfinite(q)):
            self._trip_fault("Non-finite or invalid leader joint sample")
            return

        # Detect sudden single-tick encoder/serial glitches while active
        if self._prev_leader_q is not None and self._state in (
            TeleopState.SYNCING,
            TeleopState.ENGAGED,
        ):
            max_jump = float(np.max(np.abs(q - self._prev_leader_q)))
            if max_jump > self.cfg.max_leader_jump_rad:
                self._trip_fault(
                    f"Leader jump {math.degrees(max_jump):.1f} deg exceeded limit "
                    f"{math.degrees(self.cfg.max_leader_jump_rad):.1f} deg"
                )
                return

        self._prev_leader_q = q.copy()
        self._leader_q = q.copy()
        self._leader_ts = float(now_sec)

    def update_robot_state(self, q_rad: np.ndarray, now_sec: float) -> None:
        q = np.asarray(q_rad, dtype=float)
        if q.shape != (NUM_ARM_JOINTS,) or not np.all(np.isfinite(q)):
            self._trip_fault("Non-finite or invalid follower /joint_states")
            return
        self._robot_q = q.copy()
        self._robot_ts = float(now_sec)

    def update_enable(self, enabled: bool, now_sec: float) -> None:
        self._enable_flag = bool(enabled)
        self._enable_ts = float(now_sec)
        # Dropping enable clears a latched FAULT back to IDLE (safe re-arm requirement)
        if not self._enable_flag and self._state == TeleopState.FAULT:
            self._state = TeleopState.IDLE
            self._fault_reason = ""
            self._reset_motion_state()

    def update_robot_health(self, health: RobotHealth) -> None:
        self._robot_health = health
        if self._state in (TeleopState.SYNCING, TeleopState.ENGAGED):
            bad = self._check_robot_health_error()
            if bad is not None:
                self._trip_fault(bad)

    def _check_robot_health_error(self) -> Optional[str]:
        h = self._robot_health
        if h.e_stopped:
            return "Follower robot E-STOPPED"
        if h.in_error:
            return "Follower robot in_error=True"
        if h.tp_enabled:
            return "Teach pendant enabled (tp_enabled=True)"
        if not h.motion_possible:
            return "Follower robot motion_possible=False"
        return None

    def _trip_fault(self, reason: str) -> None:
        self._state = TeleopState.FAULT
        self._fault_reason = reason
        self._reset_motion_state()

    def _reset_motion_state(self) -> None:
        self._filtered_leader_q = None
        self._cmd_q = None
        self._cmd_vel = np.zeros(NUM_ARM_JOINTS, dtype=float)

    def _clamp_soft_limits(self, q: np.ndarray) -> tuple[np.ndarray, bool]:
        clamped = np.clip(q, self._soft_limits[:, 0], self._soft_limits[:, 1])
        was_clamped = bool(np.any(clamped != q))
        return clamped, was_clamped

    def _apply_lpf(self, target_q: np.ndarray, dt: float) -> np.ndarray:
        fc = self.cfg.filter_cutoff_hz
        if fc <= 0.0 or self._filtered_leader_q is None:
            self._filtered_leader_q = target_q.copy()
            return self._filtered_leader_q.copy()
        tau = 1.0 / (2.0 * math.pi * fc)
        alpha = dt / (tau + dt)
        self._filtered_leader_q = self._filtered_leader_q + alpha * (
            target_q - self._filtered_leader_q
        )
        return self._filtered_leader_q.copy()

    def _apply_rate_and_acc_limit(
        self, target_q: np.ndarray, dt: float, max_vel: np.ndarray
    ) -> np.ndarray:
        assert self._cmd_q is not None
        err = target_q - self._cmd_q
        abs_err = np.abs(err)

        # Time-optimal braking velocity envelope v_brake = sqrt(2 * a_max * |err|)
        # Guarantees smooth deceleration into stationary targets without overshoot or acc spikes.
        # Discrete-time correction: exact discrete stopping speed for step dt is
        #   v_stop = -0.5 * a * dt + sqrt((0.5 * a * dt)^2 + 2 * a * |err|)
        half_a_dt = 0.5 * self._max_acc * dt
        v_brake = -half_a_dt + np.sqrt(half_a_dt * half_a_dt + 2.0 * self._max_acc * abs_err)
        v_mag = np.minimum(np.minimum(abs_err / dt, max_vel), v_brake)
        desired_vel = np.sign(err) * v_mag

        # Acceleration clamp
        max_dv = self._max_acc * dt
        new_vel = self._cmd_vel + np.clip(desired_vel - self._cmd_vel, -max_dv, max_dv)
        new_vel = np.clip(new_vel, -max_vel, max_vel)

        self._cmd_q = self._cmd_q + new_vel * dt
        self._cmd_vel = new_vel
        return self._cmd_q.copy()

    def step(self, now_sec: float) -> ControlStepResult:
        """Advance the safety state machine by one control tick at monotonic time now_sec."""
        now_sec = float(now_sec)
        if self._last_step_ts is None:
            dt = 1.0 / self.cfg.control_rate_hz
        else:
            dt = max(1e-4, min(now_sec - self._last_step_ts, 0.1))
        self._last_step_ts = now_sec

        # 1. Latched fault stays halted until operator drops enable
        if self._state == TeleopState.FAULT:
            return ControlStepResult(TeleopState.FAULT, None, self._fault_reason, 0.0, False)

        # 2. Check deadman enable heartbeat
        enable_active = (
            self._enable_flag
            and self._enable_ts is not None
            and (now_sec - self._enable_ts) <= self.cfg.enable_timeout_sec
        )
        if not enable_active:
            if self._state != TeleopState.IDLE:
                self._state = TeleopState.IDLE
                self._reset_motion_state()
            return ControlStepResult(
                TeleopState.IDLE, None, "Enable heartbeat inactive", 0.0, False
            )

        # 3. Check required telemetry freshness
        if self._robot_q is None or self._robot_ts is None:
            self._state = TeleopState.IDLE
            self._reset_motion_state()
            return ControlStepResult(
                TeleopState.IDLE, None, "Waiting for follower /joint_states", 0.0, False
            )
        if (now_sec - self._robot_ts) > self.cfg.robot_state_timeout_sec:
            self._state = TeleopState.IDLE
            self._reset_motion_state()
            return ControlStepResult(
                TeleopState.IDLE, None, "Follower /joint_states timed out", 0.0, False
            )

        if self._leader_q is None or self._leader_ts is None:
            self._state = TeleopState.IDLE
            self._reset_motion_state()
            return ControlStepResult(
                TeleopState.IDLE, None, "Waiting for GELLO leader joint_states", 0.0, False
            )
        if (now_sec - self._leader_ts) > self.cfg.leader_timeout_sec:
            self._state = TeleopState.IDLE
            self._reset_motion_state()
            return ControlStepResult(
                TeleopState.IDLE, None, "GELLO leader stream timed out", 0.0, False
            )

        # 4. Check FANUC robot health
        health_err = self._check_robot_health_error()
        if health_err is not None:
            self._trip_fault(health_err)
            return ControlStepResult(TeleopState.FAULT, None, health_err, 0.0, False)

        # 5. Clamp leader target to CRX-10iA soft limits
        target_clamped, was_clamped = self._clamp_soft_limits(self._leader_q)

        # 6. Transition IDLE -> SYNCING (or reject if pose divergence exceeds max_engage_error_rad)
        if self._state == TeleopState.IDLE:
            init_err = float(np.max(np.abs(target_clamped - self._robot_q)))
            if init_err > self.cfg.max_engage_error_rad:
                return ControlStepResult(
                    TeleopState.IDLE,
                    None,
                    f"Leader-robot pose mismatch {math.degrees(init_err):.1f} deg > "
                    f"max_engage_error {math.degrees(self.cfg.max_engage_error_rad):.1f} deg; "
                    "align leader closer to robot before engaging",
                    init_err,
                    was_clamped,
                )
            if not self.cfg.allow_sync_ramp and init_err > self.cfg.sync_tolerance_rad:
                return ControlStepResult(
                    TeleopState.IDLE,
                    None,
                    f"Sync ramp disabled and mismatch {math.degrees(init_err):.1f} deg > tolerance",
                    init_err,
                    was_clamped,
                )
            # Initialize command stream cleanly from current robot pose
            self._cmd_q = self._robot_q.copy()
            self._cmd_vel = np.zeros(NUM_ARM_JOINTS, dtype=float)
            self._filtered_leader_q = target_clamped.copy()
            self._state = TeleopState.SYNCING

        # 7. SYNCING: slow linear/rate-limited ramp toward leader until converged
        if self._state == TeleopState.SYNCING:
            filtered = self._apply_lpf(target_clamped, dt)
            sync_vel = np.minimum(
                np.full(NUM_ARM_JOINTS, self.cfg.sync_velocity_rad_s), self._max_vel
            )
            cmd = self._apply_rate_and_acc_limit(filtered, dt, sync_vel)
            cmd, cmd_clamped = self._clamp_soft_limits(cmd)
            self._cmd_q = cmd.copy()
            err = float(np.max(np.abs(filtered - self._cmd_q)))
            if err <= self.cfg.sync_tolerance_rad:
                self._state = TeleopState.ENGAGED
                return ControlStepResult(
                    TeleopState.ENGAGED,
                    cmd.copy(),
                    "Synchronized -> ENGAGED",
                    err,
                    was_clamped or cmd_clamped,
                )
            return ControlStepResult(
                TeleopState.SYNCING,
                cmd.copy(),
                f"Syncing (max err {math.degrees(err):.1f} deg)",
                err,
                was_clamped or cmd_clamped,
            )

        # 8. ENGAGED: LPF + velocity/acceleration clamp + soft limits
        filtered = self._apply_lpf(target_clamped, dt)
        cmd = self._apply_rate_and_acc_limit(filtered, dt, self._max_vel)
        cmd, cmd_clamped = self._clamp_soft_limits(cmd)
        self._cmd_q = cmd.copy()
        err = float(np.max(np.abs(target_clamped - self._cmd_q)))
        return ControlStepResult(
            TeleopState.ENGAGED, cmd.copy(), "Tracking", err, was_clamped or cmd_clamped
        )
