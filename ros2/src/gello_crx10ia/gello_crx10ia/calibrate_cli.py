"""Interactive 3-stage calibration CLI for GELLO CRX-10iA leader arm.

Stages:
  1. Joint signs   : Move each joint J1..J6 in the described CRX-10iA positive direction (> 20 deg).
  2. Zero offsets  : Hold leader in the CRX-10iA zero pose (upper arm vertical +Z, forearm horizontal
                     forward +X, wrist straight) to compute 90-deg-quantized or exact assembly offsets.
  3. Gripper range : Release trigger fully open, then squeeze fully closed.

Prints a ready-to-paste YAML block for your config file.
"""

from __future__ import annotations

import argparse
import math
from typing import List, Optional

import numpy as np

from gello_crx10ia.config_models import (
    CRX_MODEL_SPECS,
    DEFAULT_CRX_JOINT_SIGNS,
    NUM_ARM_JOINTS,
    normalize_robot_model,
)
from gello_crx10ia.dynamixel_driver import (
    FakeDynamixelDriver,
    open_xl330_driver_with_scan,
)
from gello_crx10ia.gello_kinematics import compute_assembly_offsets

CRX_POSITIVE_MOTION_PROMPTS = [
    ("J1", "Turn the arm counterclockwise seen from above (+Z_fanuc) by at least 30 deg."),
    ("J2", "Tilt the upper arm forward, towards +X_fanuc (+Y_fanuc), by at least 30 deg."),
    ("J3", "Raise the forearm (-Y_fanuc, positive CRX J3) by at least 30 deg."),
    (
        "J4",
        "Roll the forearm clockwise seen from the flange (-X_fanuc, positive CRX J4) by at least 30 deg.",
    ),
    ("J5", "Tilt the wrist up (-Y_fanuc, positive CRX J5) by at least 30 deg."),
    (
        "J6",
        "Turn the flange clockwise seen from the front (-X_fanuc, positive CRX J6) by at least 30 deg.",
    ),
]


def _wrapped_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.mod((a - b) + math.pi, 2.0 * math.pi) - math.pi


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Interactive calibration for FANUC CRX series GELLO leader"
    )
    parser.add_argument(
        "--robot-model",
        default="crx10ia",
        choices=list(CRX_MODEL_SPECS.keys()),
        help="Target FANUC CRX model (default: crx10ia)",
    )
    parser.add_argument(
        "--port", default="/dev/ttyUSB0", help="Serial port (e.g. /dev/serial/by-id/...)"
    )
    parser.add_argument("--baudrate", type=int, default=1000000, help="Desired XL330 baudrate")
    parser.add_argument("--no-gripper", action="store_true", help="Calibrate 6 arm joints only")
    parser.add_argument(
        "--skip-signs", action="store_true", help="Keep theoretical CAD signs [1,1,1,-1,1,-1]"
    )
    parser.add_argument(
        "--exact-offsets",
        action="store_true",
        help="Do not round assembly_offsets_rad to multiples of pi/2 (90 deg)",
    )
    parser.add_argument(
        "--start-joints-deg",
        nargs=6,
        type=float,
        default=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        help="Known CRX calibration pose in degrees (default: URDF zero pose 0 0 0 0 0 0)",
    )
    parser.add_argument("--mock", action="store_true", help="Dry-run using FakeDynamixelDriver")
    args = parser.parse_args(argv)
    model_id = normalize_robot_model(args.robot_model)
    spec = CRX_MODEL_SPECS[model_id]

    use_gripper = not args.no_gripper
    ids = list(range(1, NUM_ARM_JOINTS + 1)) + ([7] if use_gripper else [])

    if args.mock:
        drv = FakeDynamixelDriver(ids=ids)
        active_baud = args.baudrate
        print(
            f"[MOCK] Running calibration dry-run for {spec.display_name} with FakeDynamixelDriver."
        )
    else:
        drv, active_baud = open_xl330_driver_with_scan(
            ids=ids, port=args.port, desired_baudrate=args.baudrate, auto_configure_baudrate=False
        )
        print(f"Connected ({spec.display_name}) on {args.port} @ {active_baud} bps (IDs {ids}).")

    try:
        # Stage 1: Joint signs
        signs: List[int] = list(DEFAULT_CRX_JOINT_SIGNS)
        if not args.skip_signs and not args.mock:
            print("\n=== Stage 1/3: Joint Direction Signs ===")
            for j_idx, (j_name, prompt) in enumerate(CRX_POSITIVE_MOTION_PROMPTS):
                input(
                    f"\n[{j_name}] Hold the joint still at its start position and press Enter..."
                )
                q_before = drv.get_joints_rad()[:NUM_ARM_JOINTS]
                input(f"[{j_name}] {prompt} Then press Enter...")
                q_after = drv.get_joints_rad()[:NUM_ARM_JOINTS]
                dq = _wrapped_delta(q_after, q_before)
                moved_deg = math.degrees(dq[j_idx])
                if abs(moved_deg) < 12.0:
                    print(
                        f"  Warning: {j_name} moved only {moved_deg:+.1f} deg; keeping the CAD sign {signs[j_idx]:+d}."
                    )
                else:
                    signs[j_idx] = 1 if dq[j_idx] > 0 else -1
                    print(
                        f"  Detected: {j_name} moved {moved_deg:+.1f} deg -> joint_sign = {signs[j_idx]:+d}"
                    )

        # Stage 2: Zero pose offsets
        print("\n=== Stage 2/3: Assembly Offsets ===")
        print(f"Calibration pose (deg): {args.start_joints_deg}")
        print(
            "  (The default 0,0,0,0,0,0 is the CRX URDF zero pose: upper arm vertical, forearm horizontal and forward, wrist straight.)"
        )
        if not args.mock:
            input("Hold the leader arm in the calibration pose and press Enter...")
        raw_zero = drv.get_joints_rad()[:NUM_ARM_JOINTS]
        target_rad = np.radians(np.asarray(args.start_joints_deg, dtype=float))
        offsets = compute_assembly_offsets(
            raw_arm_rad=raw_zero,
            target_pose_rad=target_rad,
            joint_signs=signs,
            round_to_quarter_turn=not args.exact_offsets,
        )

        # Stage 3: Gripper range
        g_open: Optional[float] = None
        g_closed: Optional[float] = None
        if use_gripper:
            print("\n=== Stage 3/3: Gripper Trigger Range ===")
            if not args.mock:
                input("Release the trigger fully (open) and press Enter...")
                g_open = float(drv.get_joints_rad()[NUM_ARM_JOINTS])
                input("Squeeze the trigger fully (closed) and press Enter...")
                g_closed = float(drv.get_joints_rad()[NUM_ARM_JOINTS])
            else:
                g_open, g_closed = 0.0, 0.61

        # Emit clean YAML snippet
        print("\n" + "=" * 60)
        print(f"Paste this YAML block into your config, e.g. config/{model_id}_single.yaml:")
        print("=" * 60)
        print(f'robot_model: "{model_id}"')
        print("leader:")
        print(f'  port: "{args.port}"')
        print(f"  baudrate: {active_baud}")
        print("  joint_ids: [1, 2, 3, 4, 5, 6]")
        print(f"  joint_signs: {signs}")
        print(f"  assembly_offsets_rad: {[round(float(x), 4) for x in offsets]}")
        print(f"  use_gripper: {str(use_gripper).lower()}")
        if use_gripper and g_open is not None and g_closed is not None:
            print("  gripper_id: 7")
            print(f"  gripper_open_rad: {round(g_open, 4)}")
            print(f"  gripper_closed_rad: {round(g_closed, 4)}")
        print("=" * 60)
    finally:
        drv.close()


if __name__ == "__main__":
    main()
