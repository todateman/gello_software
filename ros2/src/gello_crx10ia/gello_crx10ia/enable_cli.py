"""Interactive deadman / enable heartbeat CLI for safe GELLO CRX-10iA teleoperation.

Usage:
  # Single arm (namespace /crx10ia)
  ros2 run gello_crx10ia gello_enable --namespaces /crx10ia

  # Dual arm (larm + rarm simultaneously)
  ros2 run gello_crx10ia gello_enable --namespaces /larm /rarm
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import threading
import tty
from typing import Dict, List

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String


class DeadmanEnableNode(Node):
    def __init__(self, namespaces: List[str], rate_hz: float = 10.0):
        super().__init__("gello_deadman_enable_cli")
        self._enabled = False
        self._namespaces = [ns.rstrip("/") for ns in namespaces]
        self._pubs = []
        self._states: Dict[str, str] = {}

        for ns in self._namespaces:
            topic_en = f"{ns}/teleop/enable" if ns else "/teleop/enable"
            topic_st = f"{ns}/teleop/state" if ns else "/teleop/state"
            pub = self.create_publisher(Bool, topic_en, 10)
            self._pubs.append((ns or "/", pub))
            self._states[ns or "/"] = "UNKNOWN"
            self.create_subscription(
                String,
                topic_st,
                lambda msg, key=(ns or "/"): self._on_state(key, msg),
                10,
            )

        self._timer = self.create_timer(1.0 / rate_hz, self._on_timer)

    def _on_state(self, key: str, msg: String) -> None:
        self._states[key] = msg.data

    def set_enabled(self, flag: bool) -> None:
        self._enabled = bool(flag)
        self._publish_now()

    def _publish_now(self) -> None:
        msg = Bool()
        msg.data = self._enabled
        for _, pub in self._pubs:
            pub.publish(msg)

    def _on_timer(self) -> None:
        self._publish_now()

    def status_line(self) -> str:
        parts = [f"{k}={v}" for k, v in self._states.items()]
        return f"ENABLE={'ON ' if self._enabled else 'OFF'} | " + " | ".join(parts)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Interactive deadman enable publisher for GELLO CRX-10iA"
    )
    parser.add_argument(
        "--namespaces",
        nargs="+",
        default=[""],
        help="Arm namespaces to control (e.g. '' for single arm or /larm /rarm for dual arm)",
    )
    parser.add_argument("--rate-hz", type=float, default=10.0, help="Heartbeat rate [Hz]")
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = DeadmanEnableNode(args.namespaces, rate_hz=args.rate_hz)

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    print("\n=== GELLO CRX-10iA Deadman / Enable Control ===")
    print("  [e]   : ENGAGE (send enable=True heartbeat)")
    print("  [SPACE] or [s] : STOP / IDLE (send enable=False immediately)")
    print("  [q] or Ctrl+C  : Disable and exit\n")

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while rclpy.ok():
            sys.stdout.write(f"\r{node.status_line():100s}")
            sys.stdout.flush()
            rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
            if rlist:
                ch = sys.stdin.read(1)
                if ch in ("e", "E"):
                    node.set_enabled(True)
                elif ch in (" ", "s", "S"):
                    node.set_enabled(False)
                elif ch in ("q", "Q", "\x03"):
                    node.set_enabled(False)
                    break
    except KeyboardInterrupt:
        node.set_enabled(False)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        node.set_enabled(False)
        print("\nDisabled teleop safely and exited.")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
