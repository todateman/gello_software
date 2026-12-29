"""Interactive Linux CLI to assign FEETECH STS3215 IDs (1..7) one motor at a time without Windows FD.exe."""

from __future__ import annotations

import argparse

from gello_crx_sts3215.servo_driver import detect_serial_ports, program_single_sts3215_id

MOTOR_ROLE_LABELS = {
    1: "J1 Base        (STS3215-C044 1:191)",
    2: "J2 Shoulder    (STS3215-C001 1:345)",
    3: "J3 Elbow       (STS3215-C044 1:191)",
    4: "J4 ForearmRoll (STS3215-C046 1:147)",
    5: "J5 WristPitch  (STS3215-C046 1:147)",
    6: "J6 WristRoll   (STS3215-C046 1:147)",
    7: "Gripper        (STS3215-C046 1:147)",
}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Assign FEETECH STS3215 motor IDs (1..7) one by one over USB serial."
    )
    parser.add_argument(
        "--port", default="/dev/ttyACM0", help="Serial port (e.g. /dev/ttyACM0 or /dev/ttyUSB0)"
    )
    parser.add_argument(
        "--baudrate", type=int, default=1000000, help="STS3215 baudrate (factory default: 1000000)"
    )
    parser.add_argument(
        "--ids", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7], help="IDs to program in order"
    )
    parser.add_argument(
        "--list-ports", action="store_true", help="List detected serial ports and exit"
    )
    args = parser.parse_args(argv)

    print("Detected serial ports:", detect_serial_ports())
    if args.list_ports:
        return

    print("\n=== FEETECH STS3215 Motor ID Setup (connect one servo at a time) ===")
    print("Use a 5 V supply. Never connect 12 V to these 7.4 V servos.\n")

    for target_id in args.ids:
        label = MOTOR_ROLE_LABELS.get(target_id, f"Joint ID {target_id}")
        input(f"[ID {target_id}] Connect ONLY the servo for {label} and press Enter...")
        old_id, model = program_single_sts3215_id(
            port=args.port, new_id=target_id, baudrate=args.baudrate
        )
        print(
            f"  -> OK! ID {old_id} -> ID {target_id} (model={model}) verified. Label the servo '{target_id}'.\n"
        )

    print("All servo IDs are set. You can now daisy-chain the servos.")


if __name__ == "__main__":
    main()
