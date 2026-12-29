"""DYNAMIXEL XL330 driver (real + fake/mock) for GELLO CRX-10iA leader arms.

Supports:
  - Protocol 2.0 GroupSyncRead / GroupSyncWrite
  - Automatic baudrate scanning & optional EEPROM provisioning
  - Background polling thread with thread-safe latest-sample buffer and error counters
  - Optional Current-based Position Control (mode 5) virtual springs & dampers
  - Zero-hardware FakeDynamixelDriver for mock/CI testing
"""

from __future__ import annotations

import math
import time
from glob import glob
from threading import Event, Lock, Thread
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from gello_crx10ia.config_models import (
    XL330_ALLOWED_BAUDRATES,
    XL330_BAUD_TO_REG,
    XL330_PULSES_PER_REV,
)

# XL330 Control Table (Protocol 2.0)
XL330_CTRL_TABLE: Dict[str, Dict[str, int]] = {
    "model_number": {"addr": 0, "len": 2, "read_only": 1},
    "id": {"addr": 7, "len": 1, "min": 0, "max": 252},
    "baud_rate": {"addr": 8, "len": 1, "min": 0, "max": 6},
    "return_delay_time": {"addr": 9, "len": 1, "min": 0, "max": 254},
    "operating_mode": {"addr": 11, "len": 1, "min": 0, "max": 16},
    "torque_enable": {"addr": 64, "len": 1, "min": 0, "max": 1},
    "kp_d": {"addr": 80, "len": 2, "min": 0, "max": 16383},
    "kp_i": {"addr": 82, "len": 2, "min": 0, "max": 16383},
    "kp_p": {"addr": 84, "len": 2, "min": 0, "max": 16383},
    "goal_current": {"addr": 102, "len": 2, "min": 0, "max": 1750},
    "goal_position": {"addr": 116, "len": 4},
    "present_position": {"addr": 132, "len": 4, "read_only": 1},
}

OPERATING_MODE_EXTENDED_POSITION = 4
OPERATING_MODE_CURRENT_BASED_POSITION = 5


def pulses_to_rad(pulses: np.ndarray | Sequence[int]) -> np.ndarray:
    """Convert XL330 encoder counts (4096 counts/rev) to radians."""
    return np.asarray(pulses, dtype=float) * (2.0 * math.pi / XL330_PULSES_PER_REV)


def rad_to_pulses(rad: float) -> int:
    """Convert radians to XL330 encoder counts (4096 counts/rev)."""
    return int(round(rad * (XL330_PULSES_PER_REV / (2.0 * math.pi))))


def detect_serial_ports() -> List[str]:
    """List candidate U2D2 / OpenRB-150 serial device paths on Linux."""
    patterns = [
        "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter*",
        "/dev/serial/by-id/usb-ROBOTIS_OpenRB-150*",
        "/dev/ttyUSB*",
        "/dev/ttyACM*",
    ]
    found: List[str] = []
    for pat in patterns:
        for path in sorted(glob(pat)):
            if path not in found:
                found.append(path)
    return found


class DynamixelDriverProtocol(Protocol):
    @property
    def ids(self) -> Tuple[int, ...]: ...

    @property
    def error_count(self) -> int: ...

    def get_joints_rad(self) -> np.ndarray: ...

    def read_register(self, name: str) -> List[int]: ...

    def write_register(self, name: str, values: Sequence[Optional[int]]) -> None: ...

    def configure_virtual_spring_damper(
        self,
        torque_enable: Sequence[int],
        kp_p: Sequence[int],
        kp_i: Sequence[int],
        kp_d: Sequence[int],
        goal_position_rad: Sequence[float],
        current_limit_ma: int = 600,
    ) -> None: ...

    def start_polling(self) -> None: ...

    def stop_polling(self) -> None: ...

    def close(self) -> None: ...


class FakeDynamixelDriver:
    """In-memory mock XL330 driver for simulation, unit tests, and hardware-free dry runs."""

    def __init__(
        self, ids: Sequence[int], initial_positions_rad: Optional[Sequence[float]] = None
    ):
        self._ids = tuple(int(i) for i in ids)
        self._error_count = 0
        self._lock = Lock()
        n = len(self._ids)
        init_pulses = (
            [rad_to_pulses(r) for r in initial_positions_rad]
            if initial_positions_rad is not None
            else [0] * n
        )
        if len(init_pulses) != n:
            raise ValueError(f"initial_positions_rad length {len(init_pulses)} != {n}")
        self._regs: Dict[str, List[int]] = {
            "model_number": [1200] * n,  # XL330-M288-T model number
            "baud_rate": [XL330_BAUD_TO_REG[1000000]] * n,
            "return_delay_time": [0] * n,
            "operating_mode": [OPERATING_MODE_EXTENDED_POSITION] * n,
            "torque_enable": [0] * n,
            "kp_p": [0] * n,
            "kp_i": [0] * n,
            "kp_d": [0] * n,
            "goal_current": [600] * n,
            "goal_position": list(init_pulses),
            "present_position": list(init_pulses),
        }

    @property
    def ids(self) -> Tuple[int, ...]:
        return self._ids

    @property
    def error_count(self) -> int:
        return self._error_count

    def set_mock_positions_rad(self, positions_rad: Sequence[float]) -> None:
        if len(positions_rad) != len(self._ids):
            raise ValueError("positions_rad length mismatch")
        with self._lock:
            self._regs["present_position"] = [rad_to_pulses(r) for r in positions_rad]

    def get_joints_rad(self) -> np.ndarray:
        with self._lock:
            return pulses_to_rad(self._regs["present_position"])

    def read_register(self, name: str) -> List[int]:
        with self._lock:
            if name not in self._regs:
                raise ValueError(f"Unknown register: {name}")
            return list(self._regs[name])

    def write_register(self, name: str, values: Sequence[Optional[int]]) -> None:
        if len(values) != len(self._ids):
            raise ValueError(f"Length mismatch for {name}")
        entry = XL330_CTRL_TABLE[name]
        with self._lock:
            for idx, v in enumerate(values):
                if v is None:
                    continue
                if "min" in entry:
                    v = max(entry["min"], v)
                if "max" in entry:
                    v = min(entry["max"], v)
                self._regs[name][idx] = int(v)

    def configure_virtual_spring_damper(
        self,
        torque_enable: Sequence[int],
        kp_p: Sequence[int],
        kp_i: Sequence[int],
        kp_d: Sequence[int],
        goal_position_rad: Sequence[float],
        current_limit_ma: int = 600,
    ) -> None:
        n = len(self._ids)
        self.write_register("torque_enable", [0] * n)
        self.write_register("operating_mode", [OPERATING_MODE_CURRENT_BASED_POSITION] * n)
        self.write_register("goal_current", [current_limit_ma] * n)
        self.write_register("kp_p", list(kp_p))
        self.write_register("kp_i", list(kp_i))
        self.write_register("kp_d", list(kp_d))
        self.write_register("torque_enable", list(torque_enable))
        self.write_register("goal_position", [rad_to_pulses(r) for r in goal_position_rad])

    def start_polling(self) -> None:
        pass

    def stop_polling(self) -> None:
        pass

    def close(self) -> None:
        pass


class XL330Driver:
    """Real hardware DYNAMIXEL XL330 driver using ROBOTIS dynamixel-sdk (Protocol 2.0)."""

    def __init__(
        self,
        ids: Sequence[int],
        port: str = "/dev/ttyUSB0",
        baudrate: int = 1000000,
        poll_sleep_sec: float = 0.001,
        max_sample_age_sec: float = 0.1,
    ):
        try:
            from dynamixel_sdk import (
                COMM_SUCCESS,
                GroupSyncRead,
                GroupSyncWrite,
                PacketHandler,
                PortHandler,
            )
        except ImportError as exc:
            raise ImportError(
                "dynamixel-sdk is required for real XL330 hardware. "
                "Install with: pip install dynamixel-sdk"
            ) from exc

        self._COMM_SUCCESS = COMM_SUCCESS
        self._ids = tuple(int(i) for i in ids)
        self._port = port
        self._baudrate = int(baudrate)
        self._poll_sleep_sec = float(poll_sleep_sec)
        self._max_sample_age_sec = float(max_sample_age_sec)
        self._lock = Lock()
        self._stop_event = Event()
        self._thread: Optional[Thread] = None
        # Latest (pulses, monotonic time), replaced as one tuple so readers never see a mix
        self._sample: Optional[Tuple[np.ndarray, float]] = None
        self._error_count = 0

        self._port_handler = PortHandler(self._port)
        self._packet_handler = PacketHandler(2.0)

        self._sync_read: Dict[str, GroupSyncRead] = {}
        self._sync_write: Dict[str, GroupSyncWrite] = {}
        for name, entry in XL330_CTRL_TABLE.items():
            gsr = GroupSyncRead(
                self._port_handler, self._packet_handler, entry["addr"], entry["len"]
            )
            for dxl_id in self._ids:
                if not gsr.addParam(dxl_id):
                    raise RuntimeError(f"GroupSyncRead.addParam failed for ID {dxl_id}")
            self._sync_read[name] = gsr
            if not entry.get("read_only", 0):
                self._sync_write[name] = GroupSyncWrite(
                    self._port_handler, self._packet_handler, entry["addr"], entry["len"]
                )

        if not self._port_handler.openPort():
            detected = detect_serial_ports()
            raise ConnectionError(
                f"Failed to open serial port {self._port}. Detected ports: {detected}"
            )
        if not self._port_handler.setBaudRate(self._baudrate):
            self._port_handler.closePort()
            raise ConnectionError(f"Failed to set baudrate {self._baudrate} on {self._port}")

        # Verify every expected motor answers model_number
        try:
            self.read_register("model_number")
        except Exception as exc:
            self._port_handler.closePort()
            raise ConnectionError(
                f"Opened {self._port} at {self._baudrate} bps, but motors {self._ids} did not answer: {exc}"
            ) from exc

        # Ensure safe torque-off on startup
        self.write_register("torque_enable", [0] * len(self._ids))

    @property
    def ids(self) -> Tuple[int, ...]:
        return self._ids

    @property
    def error_count(self) -> int:
        return self._error_count

    def read_register(self, name: str) -> List[int]:
        entry = XL330_CTRL_TABLE[name]
        gsr = self._sync_read[name]
        addr, length = entry["addr"], entry["len"]
        with self._lock:
            rc = gsr.txRxPacket()
            if rc != self._COMM_SUCCESS:
                raise RuntimeError(
                    f"GroupSyncRead('{name}') failed: {self._packet_handler.getTxRxResult(rc)}"
                )
            values: List[int] = []
            for dxl_id in self._ids:
                if not gsr.isAvailable(dxl_id, addr, length):
                    raise RuntimeError(f"Data unavailable for '{name}' from ID {dxl_id}")
                raw = gsr.getData(dxl_id, addr, length)
                if length == 4:
                    raw = int(np.int32(np.uint32(raw)))
                values.append(int(raw))
            return values

    def write_register(self, name: str, values: Sequence[Optional[int]]) -> None:
        if len(values) != len(self._ids):
            raise ValueError(
                f"Length of '{name}' ({len(values)}) != motor count ({len(self._ids)})"
            )
        entry = XL330_CTRL_TABLE[name]
        gsw = self._sync_write[name]
        length = entry["len"]
        with self._lock:
            try:
                for dxl_id, val in zip(self._ids, values):
                    if val is None:
                        continue
                    v = int(val)
                    if "min" in entry:
                        v = max(entry["min"], v)
                    if "max" in entry:
                        v = min(entry["max"], v)
                    # Signed two's complement little-endian bytes
                    uval = v & ((1 << (8 * length)) - 1)
                    param = [(uval >> (8 * i)) & 0xFF for i in range(length)]
                    if not gsw.addParam(dxl_id, param):
                        raise RuntimeError(f"GroupSyncWrite.addParam failed for ID {dxl_id}")
                rc = gsw.txPacket()
                if rc != self._COMM_SUCCESS:
                    raise RuntimeError(
                        f"GroupSyncWrite('{name}') failed: {self._packet_handler.getTxRxResult(rc)}"
                    )
            finally:
                gsw.clearParam()

    def configure_virtual_spring_damper(
        self,
        torque_enable: Sequence[int],
        kp_p: Sequence[int],
        kp_i: Sequence[int],
        kp_d: Sequence[int],
        goal_position_rad: Sequence[float],
        current_limit_ma: int = 600,
    ) -> None:
        """Apply XL330 Current-based Position Control parameters in safe ROBOTIS order."""
        n = len(self._ids)
        self.write_register("torque_enable", [0] * n)
        self.write_register("operating_mode", [OPERATING_MODE_CURRENT_BASED_POSITION] * n)
        self.write_register("goal_current", [int(current_limit_ma)] * n)
        self.write_register("kp_p", [int(v) for v in kp_p])
        self.write_register("kp_i", [int(v) for v in kp_i])
        self.write_register("kp_d", [int(v) for v in kp_d])
        self.write_register("torque_enable", [int(v) for v in torque_enable])
        self.write_register("goal_position", [rad_to_pulses(r) for r in goal_position_rad])

    def start_polling(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop_polling(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                pulses = np.asarray(self.read_register("present_position"), dtype=int)
                self._sample = (pulses, time.monotonic())
            except Exception:
                self._error_count += 1
            time.sleep(self._poll_sleep_sec)

    def get_joints_rad(self) -> np.ndarray:
        """Return the latest joint angles, raising if the bus has stopped delivering samples.

        Returning an old sample would hide a lost servo connection from the teleop bridge,
        whose leader timeout only sees that messages keep arriving.
        """
        if self._thread is not None and self._thread.is_alive():
            deadline = time.monotonic() + 1.0
            while self._sample is None and time.monotonic() < deadline:
                time.sleep(0.005)
            sample = self._sample
            if sample is None:
                raise RuntimeError("Timed out waiting for first Dynamixel position sample")
            pulses, stamp = sample
            age = time.monotonic() - stamp
            if age > self._max_sample_age_sec:
                raise RuntimeError(f"Latest Dynamixel position sample is {age:.2f} s old")
            return pulses_to_rad(pulses)
        return pulses_to_rad(self.read_register("present_position"))

    def close(self) -> None:
        self.stop_polling()
        try:
            self.write_register("torque_enable", [0] * len(self._ids))
        except Exception:
            pass
        self._port_handler.closePort()


def open_xl330_driver_with_scan(
    ids: Sequence[int],
    port: str,
    desired_baudrate: int,
    auto_configure_baudrate: bool = False,
    driver_cls=XL330Driver,
) -> Tuple[DynamixelDriverProtocol, int]:
    """Open an XL330 bus, scanning common baudrates and optionally writing EEPROM to desired_baudrate."""
    scan_order = [desired_baudrate] + [b for b in XL330_ALLOWED_BAUDRATES if b != desired_baudrate]
    last_err: Optional[Exception] = None

    for baud in scan_order:
        try:
            drv = driver_cls(ids=ids, port=port, baudrate=baud)
            if baud != desired_baudrate and auto_configure_baudrate:
                drv.write_register("torque_enable", [0] * len(ids))
                drv.write_register("baud_rate", [XL330_BAUD_TO_REG[desired_baudrate]] * len(ids))
                drv.write_register("return_delay_time", [0] * len(ids))
                time.sleep(0.12)
                drv.close()
                drv = driver_cls(ids=ids, port=port, baudrate=desired_baudrate)
                return drv, desired_baudrate
            return drv, baud
        except Exception as exc:
            last_err = exc
            continue

    raise ConnectionError(
        f"Could not connect to XL330 IDs {list(ids)} on {port} across baudrates {scan_order}. "
        f"Last error: {last_err}"
    )
