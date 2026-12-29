"""Type-safe configuration models and official FANUC CRX series specs for gello_crx10ia.

Official kinematic limits and joint velocity ratings sourced directly from:
  FANUC-CORPORATION/fanuc_description -> fanuc_crx_description/urdf/*_urdf_macro.xacro
Supported models:
  - crx5ia    : CRX-5iA   (CRX/5-10A)
  - crx10ia   : CRX-10iA  (CRX/10-12A)
  - crx10ia_l : CRX-10iA/L (CRX/10-14A)
  - crx20ia_l : CRX-20iA/L (CRX/20-14A)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

NUM_ARM_JOINTS = 6
DEFAULT_LIMIT_MARGIN_DEG = 5.0

# Theoretical joint signs matching our CRX series GELLO CAD (identical across all 4 models):
#   J1(+Y==+Z_f): +1, J2(+X==+Y_f): +1, J3(-X==-Y_f): +1,
#   J4(+Z==-X_f): -1, J5(-X==-Y_f): +1, J6(+Z==-X_f): -1
DEFAULT_CRX10IA_JOINT_SIGNS: Tuple[int, ...] = (1, 1, 1, -1, 1, -1)
DEFAULT_CRX_JOINT_SIGNS: Tuple[int, ...] = DEFAULT_CRX10IA_JOINT_SIGNS

# XL330 control table constants (Protocol 2.0, ROBOTIS official e-Manual)
XL330_PULSES_PER_REV = 4096.0
XL330_ALLOWED_BAUDRATES = (57600, 115200, 1000000, 2000000)
XL330_BAUD_TO_REG: Dict[int, int] = {
    9600: 0,
    57600: 1,
    115200: 2,
    1000000: 3,
    2000000: 4,
    3000000: 5,
    4000000: 6,
}


@dataclass(frozen=True)
class CrxModelSpec:
    """Official FANUC CRX joint limits and speed specs from fanuc_crx_description URDF."""

    model_id: str
    display_name: str
    cad_link_group: str
    default_alpha: float
    hard_limits_deg: Tuple[Tuple[float, float], ...]
    max_vel_deg_s: Tuple[float, ...]

    @property
    def hard_limits_rad(self) -> np.ndarray:
        return np.radians(np.asarray(self.hard_limits_deg, dtype=float))

    @property
    def max_vel_rad_s(self) -> np.ndarray:
        return np.radians(np.asarray(self.max_vel_deg_s, dtype=float))

    @property
    def joint_midpoints_rad(self) -> np.ndarray:
        return self.hard_limits_rad.mean(axis=1)


CRX_MODEL_SPECS: Dict[str, CrxModelSpec] = {
    "crx5ia": CrxModelSpec(
        model_id="crx5ia",
        display_name="CRX-5iA (CRX/5-10A)",
        cad_link_group="crx5ia",
        default_alpha=0.45,
        hard_limits_deg=(
            (-200.0, 200.0),  # J1
            (-179.9, 179.9),  # J2
            (-68.0, 248.0),  # J3 (asymmetric, midpoint +90 deg)
            (-190.0, 190.0),  # J4
            (-179.9, 179.9),  # J5
            (-225.0, 225.0),  # J6
        ),
        max_vel_deg_s=(150.0, 150.0, 180.0, 225.0, 225.0, 225.0),
    ),
    "crx10ia": CrxModelSpec(
        model_id="crx10ia",
        display_name="CRX-10iA (CRX/10-12A)",
        cad_link_group="crx10ia",
        default_alpha=0.35,
        hard_limits_deg=(
            (-190.0, 190.0),  # J1
            (-179.9, 179.9),  # J2
            (-71.0, 251.0),  # J3 (asymmetric, midpoint +90 deg)
            (-190.0, 190.0),  # J4 (SRVO-115 if exceeded)
            (-179.9, 179.9),  # J5
            (-225.0, 225.0),  # J6
        ),
        max_vel_deg_s=(120.0, 120.0, 180.0, 180.0, 180.0, 180.0),
    ),
    "crx10ia_l": CrxModelSpec(
        model_id="crx10ia_l",
        display_name="CRX-10iA/L (CRX/10-14A)",
        cad_link_group="crx10ia_l_and_20ia_l",
        default_alpha=0.30,
        hard_limits_deg=(
            (-179.9, 179.9),  # J1 (narrower than CRX-10iA!)
            (-179.9, 179.9),  # J2
            (-270.0, 270.0),  # J3 (symmetric ±270 deg, midpoint 0 deg!)
            (-190.0, 190.0),  # J4
            (-179.9, 179.9),  # J5
            (-225.0, 225.0),  # J6
        ),
        max_vel_deg_s=(120.0, 120.0, 180.0, 180.0, 180.0, 180.0),
    ),
    "crx20ia_l": CrxModelSpec(
        model_id="crx20ia_l",
        display_name="CRX-20iA/L (CRX/20-14A)",
        cad_link_group="crx10ia_l_and_20ia_l",
        default_alpha=0.30,
        hard_limits_deg=(
            (-179.9, 179.9),  # J1
            (-179.9, 179.9),  # J2
            (-270.0, 270.0),  # J3 (symmetric ±270 deg, midpoint 0 deg!)
            (-190.0, 190.0),  # J4
            (-179.9, 179.9),  # J5
            (-225.0, 225.0),  # J6
        ),
        max_vel_deg_s=(80.0, 80.0, 120.0, 112.5, 90.0, 112.5),
    ),
}

_MODEL_ALIASES: Dict[str, str] = {
    "crx5ia": "crx5ia",
    "crx-5ia": "crx5ia",
    "crx/5-10a": "crx5ia",
    "crx5-10a": "crx5ia",
    "crx10ia": "crx10ia",
    "crx-10ia": "crx10ia",
    "crx/10-12a": "crx10ia",
    "crx10-12a": "crx10ia",
    "crx10ia_l": "crx10ia_l",
    "crx10ial": "crx10ia_l",
    "crx-10ia/l": "crx10ia_l",
    "crx/10-14a": "crx10ia_l",
    "crx10-14a": "crx10ia_l",
    "crx20ia_l": "crx20ia_l",
    "crx20ial": "crx20ia_l",
    "crx-20ia/l": "crx20ia_l",
    "crx/20-14a": "crx20ia_l",
    "crx20-14a": "crx20ia_l",
}


def normalize_robot_model(model: str) -> str:
    """Normalize aliases (e.g. 'CRX-10iA/L', 'CRX/20-14A') to canonical ROS 2 model key."""
    key = model.strip().lower().replace(" ", "")
    if key not in _MODEL_ALIASES:
        raise ValueError(
            f"Unsupported robot_model '{model}'. Supported: {sorted(CRX_MODEL_SPECS.keys())}"
        )
    return _MODEL_ALIASES[key]


def get_crx_model_spec(model: str = "crx10ia") -> CrxModelSpec:
    return CRX_MODEL_SPECS[normalize_robot_model(model)]


# Backward-compatible module-level constants for CRX-10iA
CRX10IA_HARD_LIMITS_DEG: Tuple[Tuple[float, float], ...] = CRX_MODEL_SPECS[
    "crx10ia"
].hard_limits_deg
CRX10IA_HARD_LIMITS_RAD: np.ndarray = CRX_MODEL_SPECS["crx10ia"].hard_limits_rad
CRX10IA_MAX_VEL_DEG_S: Tuple[float, ...] = CRX_MODEL_SPECS["crx10ia"].max_vel_deg_s
CRX10IA_MAX_VEL_RAD_S: np.ndarray = CRX_MODEL_SPECS["crx10ia"].max_vel_rad_s


@dataclass
class LeaderConfig:
    """Configuration for one GELLO leader arm (6x XL330-M288-T + optional XL330-M077-T gripper)."""

    port: str = "/dev/ttyUSB0"
    baudrate: int = 1000000
    auto_configure_baudrate: bool = False
    use_mock: bool = False
    publish_rate_hz: float = 100.0

    joint_ids: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    joint_signs: List[int] = field(default_factory=lambda: list(DEFAULT_CRX_JOINT_SIGNS))
    assembly_offsets_rad: List[float] = field(default_factory=lambda: [0.0] * NUM_ARM_JOINTS)

    use_gripper: bool = True
    gripper_id: int = 7
    gripper_open_rad: float = 0.0
    gripper_closed_rad: float = 0.61

    enable_virtual_spring_damper: bool = False
    current_limit_ma: int = 600
    torque_enable: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0, 0, 0])
    kp_p: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0, 0, 0])
    kp_i: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0, 0, 0])
    kp_d: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0, 0, 0])
    goal_position_rad: List[float] = field(default_factory=lambda: [0.0] * 7)

    @property
    def all_motor_ids(self) -> List[int]:
        return list(self.joint_ids) + ([self.gripper_id] if self.use_gripper else [])

    def validate(self) -> None:
        if len(self.joint_ids) != NUM_ARM_JOINTS:
            raise ValueError(
                f"joint_ids must have {NUM_ARM_JOINTS} entries, got {len(self.joint_ids)}"
            )
        if len(set(self.all_motor_ids)) != len(self.all_motor_ids):
            raise ValueError(f"Duplicate Dynamixel IDs in {self.all_motor_ids}")
        if len(self.joint_signs) != NUM_ARM_JOINTS or any(
            s not in (-1, 1) for s in self.joint_signs
        ):
            raise ValueError(
                f"joint_signs must be {NUM_ARM_JOINTS} values of +1/-1, got {self.joint_signs}"
            )
        if len(self.assembly_offsets_rad) != NUM_ARM_JOINTS:
            raise ValueError(
                f"assembly_offsets_rad must have {NUM_ARM_JOINTS} entries, got {len(self.assembly_offsets_rad)}"
            )
        if self.baudrate not in XL330_ALLOWED_BAUDRATES:
            raise ValueError(
                f"baudrate must be one of {XL330_ALLOWED_BAUDRATES}, got {self.baudrate}"
            )
        if self.publish_rate_hz <= 0.0:
            raise ValueError(f"publish_rate_hz must be positive, got {self.publish_rate_hz}")
        if self.use_gripper and math.isclose(
            self.gripper_open_rad, self.gripper_closed_rad, abs_tol=1e-4
        ):
            raise ValueError(
                "gripper_open_rad and gripper_closed_rad must differ when use_gripper=True"
            )
        if self.enable_virtual_spring_damper:
            n = len(self.all_motor_ids)
            for name in ("torque_enable", "kp_p", "kp_i", "kp_d", "goal_position_rad"):
                vals = getattr(self, name)
                if len(vals) != n:
                    raise ValueError(
                        f"{name} must have {n} entries when virtual spring/damper is enabled"
                    )
            if not (0 <= self.current_limit_ma <= 1000):
                raise ValueError(
                    f"current_limit_ma should be in [0, 1000] for XL330 safety, got {self.current_limit_ma}"
                )


@dataclass
class SafetyConfig:
    """Safety filter, rate-limiter, sync-ramp, and soft-limit parameters for any supported CRX model."""

    robot_model: str = "crx10ia"
    control_rate_hz: float = 100.0
    filter_cutoff_hz: float = 5.0
    velocity_scale: float = 0.25
    max_joint_acc_rad_s2: float = 3.0

    allow_sync_ramp: bool = True
    sync_velocity_rad_s: float = 0.15
    sync_tolerance_rad: float = 0.02
    max_engage_error_rad: float = 0.60

    max_leader_jump_rad: float = 0.35
    leader_timeout_sec: float = 0.25
    robot_state_timeout_sec: float = 0.50
    enable_timeout_sec: float = 0.50

    limit_margin_deg: float = DEFAULT_LIMIT_MARGIN_DEG
    soft_limits_deg: Optional[List[List[float]]] = None

    def __post_init__(self) -> None:
        self.robot_model = normalize_robot_model(self.robot_model)

    @property
    def model_spec(self) -> CrxModelSpec:
        return get_crx_model_spec(self.robot_model)

    def get_soft_limits_rad(self) -> np.ndarray:
        """Return (6, 2) array of [lower, upper] soft joint limits [rad], always inside model hard limits."""
        hard_rad = self.model_spec.hard_limits_rad
        margin = math.radians(max(0.0, self.limit_margin_deg))
        hard_inset = np.column_stack([hard_rad[:, 0] + margin, hard_rad[:, 1] - margin])
        if self.soft_limits_deg is None:
            return hard_inset
        if len(self.soft_limits_deg) != NUM_ARM_JOINTS:
            raise ValueError(f"soft_limits_deg must have {NUM_ARM_JOINTS} [min, max] pairs")
        user_rad = np.radians(np.asarray(self.soft_limits_deg, dtype=float))
        if user_rad.shape != (NUM_ARM_JOINTS, 2):
            raise ValueError(f"soft_limits_deg must have shape (6, 2), got {user_rad.shape}")
        lower = np.maximum(user_rad[:, 0], hard_inset[:, 0])
        upper = np.minimum(user_rad[:, 1], hard_inset[:, 1])
        if np.any(lower >= upper):
            raise ValueError(
                f"Invalid soft_limits_deg for {self.robot_model} after clamping: "
                f"lower={np.degrees(lower)}, upper={np.degrees(upper)}"
            )
        return np.column_stack([lower, upper])

    def get_max_vel_rad_s(self) -> np.ndarray:
        return self.model_spec.max_vel_rad_s * float(self.velocity_scale)

    def validate(self) -> None:
        self.robot_model = normalize_robot_model(self.robot_model)
        if self.control_rate_hz <= 0.0:
            raise ValueError("control_rate_hz must be positive")
        if self.filter_cutoff_hz < 0.0:
            raise ValueError("filter_cutoff_hz must be >= 0")
        if not (0.01 <= self.velocity_scale <= 1.0):
            raise ValueError(f"velocity_scale must be in [0.01, 1.0], got {self.velocity_scale}")
        if self.max_joint_acc_rad_s2 <= 0.0:
            raise ValueError("max_joint_acc_rad_s2 must be positive")
        if self.sync_velocity_rad_s <= 0.0 or self.sync_tolerance_rad <= 0.0:
            raise ValueError("sync_velocity_rad_s and sync_tolerance_rad must be positive")
        if self.max_engage_error_rad <= 0.0:
            raise ValueError("max_engage_error_rad must be positive")
        if self.max_leader_jump_rad <= 0.0:
            raise ValueError("max_leader_jump_rad must be positive")
        _ = self.get_soft_limits_rad()


@dataclass
class FollowerConfig:
    """ROS 2 interface mapping to a FANUC CRX follower controller."""

    namespace: str = ""
    joint_prefix: str = ""
    controller_type: str = "forward_position"
    joint_states_topic: str = "/joint_states"
    command_topic: str = "/forward_position_controller/commands"
    trajectory_lookahead_sec: float = 0.05
    robot_status_topic: str = "/fanuc_gpio_controller/robot_status"
    monitor_robot_status: bool = True

    @property
    def joint_names(self) -> List[str]:
        return [f"{self.joint_prefix}J{i}" for i in range(1, NUM_ARM_JOINTS + 1)]

    def validate(self) -> None:
        if self.controller_type not in ("forward_position", "joint_trajectory"):
            raise ValueError(
                f"controller_type must be 'forward_position' or 'joint_trajectory', got {self.controller_type}"
            )
        if self.trajectory_lookahead_sec <= 0.0:
            raise ValueError("trajectory_lookahead_sec must be positive")


@dataclass
class GripperBridgeConfig:
    """Mapping from normalized GELLO trigger [0.0=open .. 1.0=closed] to follower gripper."""

    enabled: bool = True
    mode: str = "topic_position"
    command_topic: str = "/gripper/target_position"
    action_name: str = "/robotiq_gripper_controller/gripper_cmd"
    open_position: float = 0.0
    closed_position: float = 0.70
    max_effort: float = 40.0
    deadband: float = 0.01
    publish_rate_hz: float = 30.0


@dataclass
class ArmTeleopConfig:
    """Complete configuration for a single FANUC CRX GELLO teleoperation pipeline."""

    arm_name: str = "crx10ia"
    robot_model: str = "crx10ia"
    leader: LeaderConfig = field(default_factory=LeaderConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    follower: FollowerConfig = field(default_factory=FollowerConfig)
    gripper_bridge: GripperBridgeConfig = field(default_factory=GripperBridgeConfig)

    def __post_init__(self) -> None:
        self.robot_model = normalize_robot_model(self.robot_model)
        self.safety.robot_model = self.robot_model

    def validate(self) -> None:
        self.robot_model = normalize_robot_model(self.robot_model)
        self.safety.robot_model = self.robot_model
        self.leader.validate()
        self.safety.validate()
        self.follower.validate()


def _merge_dataclass(cls, raw: Optional[dict]):
    if raw is None:
        return cls()
    valid_fields = cls.__dataclass_fields__.keys()
    unknown = set(raw.keys()) - set(valid_fields)
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def load_arm_config(yaml_path: str | Path, arm_key: Optional[str] = None) -> ArmTeleopConfig:
    """Load an ArmTeleopConfig from a single-arm or multi-arm YAML file."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if "arms" in data:
        arms = data["arms"]
        if arm_key is None:
            if len(arms) == 1:
                arm_key = next(iter(arms.keys()))
            else:
                raise ValueError(
                    f"Multi-arm config contains {list(arms.keys())}; specify arm_key explicitly."
                )
        if arm_key not in arms:
            raise KeyError(
                f"Arm '{arm_key}' not found in {yaml_path}. Available: {list(arms.keys())}"
            )
        section = arms[arm_key]
        arm_name = section.get("arm_name", arm_key)
    else:
        section = data
        arm_name = section.get("arm_name", "crx10ia")

    robot_model = normalize_robot_model(section.get("robot_model", "crx10ia"))
    safety_raw = dict(section.get("safety") or {})
    safety_raw.setdefault("robot_model", robot_model)

    cfg = ArmTeleopConfig(
        arm_name=arm_name,
        robot_model=robot_model,
        leader=_merge_dataclass(LeaderConfig, section.get("leader")),
        safety=_merge_dataclass(SafetyConfig, safety_raw),
        follower=_merge_dataclass(FollowerConfig, section.get("follower")),
        gripper_bridge=_merge_dataclass(GripperBridgeConfig, section.get("gripper_bridge")),
    )
    cfg.validate()
    return cfg


def load_all_arm_configs(yaml_path: str | Path) -> Dict[str, ArmTeleopConfig]:
    """Load all arm configurations from a YAML file (returns dict keyed by arm_name)."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if "arms" in data:
        return {k: load_arm_config(yaml_path, arm_key=k) for k in data["arms"]}
    single = load_arm_config(yaml_path)
    return {single.arm_name: single}
