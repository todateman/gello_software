"""FEETECH STS3215 (scservo_sdk / feetech-servo-sdk) and mock servo drivers for GELLO CRX.

Uses Feetech STS/SMS Protocol 0 (little-endian, factory default 1,000,000 bps, 12-bit 4096 counts/rev).
Reference Control Table (STS3215):
  - Addr  3 (2B, R ): Model Number (777 for STS3215)
  - Addr  5 (1B, RW): ID (EEPROM, requires Lock=0)
  - Addr  6 (1B, RW): Baud Rate index (0 = 1 Mbps, EEPROM, requires Lock=0)
  - Addr  7 (1B, RW): Return Delay Time (EEPROM)
  - Addr 33 (1B, RW): Operating Mode (0 = Position Servo Mode)
  - Addr 40 (1B, RW): Torque Enable (0 = OFF, 1 = ON, 128 = calibrate current pos as 2048)
  - Addr 42 (2B, RW): Goal Position (0..4095)
  - Addr 55 (1B, RW): EEPROM Lock (0 = unlocked, 1 = locked)
  - Addr 56 (2B, R ): Present Position (0..4095, bit 15 = sign)
"""

from __future__ import annotations

import math
import time
from glob import glob
from threading import Event, Lock, Thread
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from gello_crx_sts3215.config_models import (
    SERVO_PULSES_PER_REV,
    STS3215_ALLOWED_BAUDRATES,
    STS3215_BAUD_TO_REG,
)

# FEETECH STS3215 Control Table addresses
ADDR_STS_MODEL_NUMBER = 3
ADDR_STS_ID = 5
ADDR_STS_BAUD_RATE = 6
ADDR_STS_RETURN_DELAY = 7
ADDR_STS_MODE = 33
ADDR_STS_TORQUE_ENABLE = 40
ADDR_STS_GOAL_POSITION = 42
ADDR_STS_LOCK = 55
ADDR_STS_PRESENT_POSITION = 56
ADDR_STS_PRESENT_VOLTAGE = 62
ADDR_STS_PRESENT_TEMPERATURE = 63

STS_MODEL_NUMBER_3215 = 777


def pulses_to_rad(pulses: np.ndarray | Sequence[int]) -> np.ndarray:
    """Convert 12-bit encoder counts (4096 counts/rev) to radians."""
    return np.asarray(pulses, dtype=float) * (2.0 * math.pi / SERVO_PULSES_PER_REV)


def rad_to_pulses(rad: float) -> int:
    """Convert radians to 12-bit encoder counts (4096 counts/rev)."""
    return int(round(rad * (SERVO_PULSES_PER_REV / (2.0 * math.pi))))


def decode_position(raw: int) -> int:
    """Decode the Present Position register into single-turn counts (0..4095).

    Bit 15 is a sign bit, not two's complement. It is only set if the servo has a position
    offset stored, for example from earlier use in another arm.
    """
    raw = int(raw)
    counts = -(raw & 0x7FFF) if raw & 0x8000 else raw
    return counts % 4096


def detect_serial_ports() -> List[str]:
    """Detect candidate USB-UART adapters (Waveshare CH340/CH343, Seeed XIAO, FE-URT-2, FTDI, CP2102)."""
    patterns = [
        "/dev/serial/by-id/usb-1a86*",
        "/dev/serial/by-id/usb-Silicon_Labs*",
        "/dev/serial/by-id/usb-FTDI*",
        "/dev/serial/by-id/usb-WCH*",
        "/dev/ttyACM*",
        "/dev/ttyUSB*",
    ]
    found: List[str] = []
    for pat in patterns:
        for path in sorted(glob(pat)):
            if path not in found:
                found.append(path)
    return found


class ServoDriverProtocol(Protocol):
    @property
    def ids(self) -> Tuple[int, ...]: ...

    @property
    def error_count(self) -> int: ...

    def get_joints_rad(self) -> np.ndarray: ...

    def set_torque_enable(self, enabled: bool) -> None: ...

    def start_polling(self) -> None: ...

    def stop_polling(self) -> None: ...

    def close(self) -> None: ...


class FakeServoDriver:
    """In-memory mock FEETECH STS3215 driver for simulation, CI, and hardware-free testing."""

    def __init__(
        self, ids: Sequence[int], initial_positions_rad: Optional[Sequence[float]] = None
    ):
        self._ids = tuple(int(i) for i in ids)
        self._error_count = 0
        self._lock = Lock()
        n = len(self._ids)
        init_pulses = (
            [rad_to_pulses(r) % 4096 for r in initial_positions_rad]
            if initial_positions_rad is not None
            else [2048] * n
        )
        if len(init_pulses) != n:
            raise ValueError(f"initial_positions_rad length {len(init_pulses)} != {n}")
        self._positions = list(init_pulses)
        self._torque = [0] * n
        self._eeprom_lock = [1] * n
        self._baud_reg = [STS3215_BAUD_TO_REG[1000000]] * n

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
            # Emulate STS3215 0..4095 single-turn wrapping register accurately!
            self._positions = [rad_to_pulses(r) % 4096 for r in positions_rad]

    def get_joints_rad(self) -> np.ndarray:
        with self._lock:
            return pulses_to_rad(self._positions)

    def set_torque_enable(self, enabled: bool) -> None:
        with self._lock:
            self._torque = [1 if enabled else 0] * len(self._ids)

    def start_polling(self) -> None:
        pass

    def stop_polling(self) -> None:
        pass

    def close(self) -> None:
        pass


class FeetechSTS3215Driver:
    """Real hardware FEETECH STS3215 driver via `feetech-servo-sdk` (`scservo_sdk`, Protocol 0)."""

    def __init__(
        self,
        ids: Sequence[int],
        port: str = "/dev/ttyACM0",
        baudrate: int = 1000000,
        poll_sleep_sec: float = 0.001,
        max_sample_age_sec: float = 0.1,
    ):
        try:
            import scservo_sdk as scs
        except ImportError as exc:
            raise ImportError(
                "feetech-servo-sdk (scservo_sdk) is required for FEETECH STS3215 hardware. "
                "Install with: pip install feetech-servo-sdk"
            ) from exc

        self._scs = scs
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

        self._port_handler = scs.PortHandler(self._port)
        # Protocol end = 0 for STS / SMS series (little-endian)
        self._packet_handler = scs.PacketHandler(0)

        if not self._port_handler.openPort():
            raise ConnectionError(
                f"Failed to open serial port {self._port}. Detected ports: {detect_serial_ports()}"
            )
        if not self._port_handler.setBaudRate(self._baudrate):
            self._port_handler.closePort()
            raise ConnectionError(f"Failed to set baudrate {self._baudrate} on {self._port}")

        # Verify every expected servo responds to ping
        missing: List[int] = []
        for sid in self._ids:
            _, comm_res, _ = self._packet_handler.ping(self._port_handler, sid)
            if comm_res != scs.COMM_SUCCESS:
                missing.append(sid)
        if missing:
            self._port_handler.closePort()
            raise ConnectionError(
                f"Opened {self._port} @ {self._baudrate} bps, but STS3215 IDs {missing} did not answer. "
                "Check 5-7.4V servo power, 5264-3P daisy-chain wiring, and run `gello_setup_motors`."
            )

        # Configure GroupSyncRead for Present Position (2 bytes at addr 56) when SDK provides it
        self._sync_read = None
        if hasattr(scs, "GroupSyncRead"):
            gsr = (
                scs.GroupSyncRead(self._packet_handler, ADDR_STS_PRESENT_POSITION, 2)
                if self._gsr_takes_3_args(scs.GroupSyncRead)
                else scs.GroupSyncRead(
                    self._port_handler, self._packet_handler, ADDR_STS_PRESENT_POSITION, 2
                )
            )
            ok_all = all(gsr.addParam(sid) for sid in self._ids)
            if ok_all:
                self._sync_read = gsr

        # Always start leader servos with torque OFF so operator can move smoothly by hand
        self.set_torque_enable(False)

    @staticmethod
    def _gsr_takes_3_args(cls) -> bool:
        import inspect

        sig = inspect.signature(cls.__init__)
        # self + 3 params (packet_handler, start_addr, data_len) vs self + 4 params
        return len(sig.parameters) == 4

    @property
    def ids(self) -> Tuple[int, ...]:
        return self._ids

    @property
    def error_count(self) -> int:
        return self._error_count

    def set_torque_enable(self, enabled: bool) -> None:
        val = 1 if enabled else 0
        with self._lock:
            for sid in self._ids:
                self._packet_handler.write1ByteTxRx(
                    self._port_handler, sid, ADDR_STS_TORQUE_ENABLE, val
                )

    def _read_positions_pulses_sync(self) -> np.ndarray:
        scs = self._scs
        with self._lock:
            if self._sync_read is not None:
                rc = self._sync_read.txRxPacket()
                if rc == scs.COMM_SUCCESS:
                    vals = []
                    all_ok = True
                    for sid in self._ids:
                        if self._sync_read.isAvailable(sid, ADDR_STS_PRESENT_POSITION, 2):
                            raw = self._sync_read.getData(sid, ADDR_STS_PRESENT_POSITION, 2)
                            vals.append(decode_position(raw))
                        else:
                            all_ok = False
                            break
                    if all_ok:
                        return np.asarray(vals, dtype=int)

            # Robust fallback: sequential 2-byte reads (still ~140+ Hz at 1 Mbps for 7 servos)
            vals = []
            for sid in self._ids:
                raw, rc, _ = self._packet_handler.read2ByteTxRx(
                    self._port_handler, sid, ADDR_STS_PRESENT_POSITION
                )
                if rc != scs.COMM_SUCCESS:
                    raise RuntimeError(
                        f"Failed to read STS3215 ID {sid}: {self._packet_handler.getTxRxResult(rc)}"
                    )
                vals.append(decode_position(raw))
            return np.asarray(vals, dtype=int)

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
                pulses = self._read_positions_pulses_sync()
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
                raise RuntimeError("Timed out waiting for first STS3215 position sample")
            pulses, stamp = sample
            age = time.monotonic() - stamp
            if age > self._max_sample_age_sec:
                raise RuntimeError(f"Latest STS3215 position sample is {age:.2f} s old")
            return pulses_to_rad(pulses)
        return pulses_to_rad(self._read_positions_pulses_sync())

    def close(self) -> None:
        self.stop_polling()
        try:
            self.set_torque_enable(False)
        except Exception:
            pass
        self._port_handler.closePort()


def open_sts3215_driver(
    ids: Sequence[int],
    port: str,
    baudrate: int = 1000000,
    driver_cls=FeetechSTS3215Driver,
) -> Tuple[ServoDriverProtocol, int]:
    """Open an STS3215 bus, trying desired baudrate first and falling back to common STS rates."""
    scan = [baudrate] + [b for b in STS3215_ALLOWED_BAUDRATES if b != baudrate]
    last_err: Optional[Exception] = None
    for b in scan:
        try:
            drv = driver_cls(ids=ids, port=port, baudrate=b)
            return drv, b
        except Exception as exc:
            last_err = exc
    raise ConnectionError(
        f"Could not connect to STS3215 IDs {list(ids)} on {port} across baudrates {scan}. Last error: {last_err}"
    )


def program_single_sts3215_id(
    port: str,
    new_id: int,
    baudrate: int = 1000000,
    set_return_delay_zero: bool = True,
) -> Tuple[int, int]:
    """Find the single connected STS3215 (IDs 1..19), unlock EEPROM, assign new_id, relock, and verify."""
    import scservo_sdk as scs

    ph = scs.PortHandler(port)
    pk = scs.PacketHandler(0)
    if not ph.openPort():
        raise ConnectionError(f"Failed to open {port}")
    if not ph.setBaudRate(baudrate):
        ph.closePort()
        raise ConnectionError(f"Failed to set baudrate {baudrate}")

    try:
        found_ids = []
        for cand in range(1, 20):
            _, rc, _ = pk.ping(ph, cand)
            if rc == scs.COMM_SUCCESS:
                found_ids.append(cand)
        if len(found_ids) == 0:
            raise RuntimeError(
                f"No STS3215 responded on {port} @ {baudrate} bps (checked IDs 1..19)"
            )
        if len(found_ids) > 1:
            raise RuntimeError(
                f"Multiple STS3215 servos detected ({found_ids})! Connect ONLY ONE servo at a time."
            )
        old_id = found_ids[0]
        if old_id != new_id:
            # Unlock EEPROM -> write new ID -> lock EEPROM (STS3215 requirement)
            pk.write1ByteTxRx(ph, old_id, ADDR_STS_TORQUE_ENABLE, 0)
            pk.write1ByteTxRx(ph, old_id, ADDR_STS_LOCK, 0)
            pk.write1ByteTxRx(ph, old_id, ADDR_STS_ID, int(new_id))
            time.sleep(0.05)
            if set_return_delay_zero:
                pk.write1ByteTxRx(ph, int(new_id), ADDR_STS_RETURN_DELAY, 0)
            pk.write1ByteTxRx(ph, int(new_id), ADDR_STS_LOCK, 1)
            time.sleep(0.05)

        # Verify ping at new_id
        model, rc, _ = pk.ping(ph, int(new_id))
        if rc != scs.COMM_SUCCESS:
            raise RuntimeError(f"Verification ping failed for new ID {new_id}")
        return old_id, int(model)
    finally:
        ph.closePort()
