"""CLI utility to scan XL330 servos and flash their EEPROM baudrate to 1 Mbps or 2 Mbps."""

from __future__ import annotations

import argparse
import time

from gello_crx10ia.config_models import XL330_ALLOWED_BAUDRATES, XL330_BAUD_TO_REG
from gello_crx10ia.dynamixel_driver import XL330Driver, detect_serial_ports


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Flash all GELLO CRX-10iA XL330 servos from factory 57600 bps to 1M/2M bps."
    )
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Serial device path")
    parser.add_argument(
        "--ids", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7], help="Motor IDs on bus"
    )
    parser.add_argument("--current-baud", type=int, default=57600, choices=XL330_ALLOWED_BAUDRATES)
    parser.add_argument(
        "--target-baud", type=int, default=1000000, choices=XL330_ALLOWED_BAUDRATES
    )
    parser.add_argument(
        "--return-delay",
        type=int,
        default=0,
        help="Return delay time register (0..254, 2us units)",
    )
    parser.add_argument(
        "--check-only", action="store_true", help="Only scan and verify connection"
    )
    args = parser.parse_args(argv)

    print(f"Detected serial ports: {detect_serial_ports()}")
    print(f"Connecting to IDs {args.ids} on {args.port} @ {args.current_baud} bps...")
    drv = XL330Driver(ids=args.ids, port=args.port, baudrate=args.current_baud)
    try:
        models = drv.read_register("model_number")
        print("Connected! Model numbers:", dict(zip(args.ids, models)))
        if args.check_only:
            pos = drv.get_joints_rad()
            print("Current positions [rad]:", [round(float(x), 3) for x in pos])
            return

        print(
            f"Writing EEPROM baud_rate={args.target_baud} (reg={XL330_BAUD_TO_REG[args.target_baud]}) and return_delay_time={args.return_delay}..."
        )
        drv.write_register("torque_enable", [0] * len(args.ids))
        drv.write_register("baud_rate", [XL330_BAUD_TO_REG[args.target_baud]] * len(args.ids))
        drv.write_register("return_delay_time", [args.return_delay] * len(args.ids))
        time.sleep(0.15)
    finally:
        drv.close()

    print(f"Verifying connection at new baudrate {args.target_baud} bps...")
    drv_verify = XL330Driver(ids=args.ids, port=args.port, baudrate=args.target_baud)
    try:
        models2 = drv_verify.read_register("model_number")
        print("SUCCESS! Verified models at new baudrate:", dict(zip(args.ids, models2)))
    finally:
        drv_verify.close()


if __name__ == "__main__":
    main()
