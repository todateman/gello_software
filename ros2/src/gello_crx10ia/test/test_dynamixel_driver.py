"""Unit tests for XL330 FakeDynamixelDriver, pulse conversion, and baudrate scanner."""

import math
from threading import Event, Lock
import time

import pytest

from gello_crx10ia.config_models import XL330_BAUD_TO_REG
from gello_crx10ia.dynamixel_driver import (
    FakeDynamixelDriver,
    XL330Driver,
    OPERATING_MODE_CURRENT_BASED_POSITION,
    open_xl330_driver_with_scan,
    pulses_to_rad,
    rad_to_pulses,
)


def test_pulse_rad_roundtrip_exact_4096():
    assert rad_to_pulses(2.0 * math.pi) == 4096
    assert rad_to_pulses(-math.pi) == -2048
    assert math.isclose(float(pulses_to_rad([4096])[0]), 2.0 * math.pi, abs_tol=1e-12)


def test_fake_driver_virtual_spring_damper_config():
    drv = FakeDynamixelDriver(ids=[1, 2, 3, 4, 5, 6, 7])
    drv.configure_virtual_spring_damper(
        torque_enable=[0, 1, 1, 0, 0, 0, 0],
        kp_p=[0, 120, 80, 0, 0, 0, 0],
        kp_i=[0] * 7,
        kp_d=[40, 80, 80, 40, 30, 20, 0],
        goal_position_rad=[0.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0],
        current_limit_ma=550,
    )
    assert drv.read_register("operating_mode") == [OPERATING_MODE_CURRENT_BASED_POSITION] * 7
    assert drv.read_register("goal_current") == [550] * 7
    assert drv.read_register("torque_enable") == [0, 1, 1, 0, 0, 0, 0]
    assert drv.read_register("kp_p")[1] == 120


def test_baudrate_scan_and_auto_provision():
    state = {"live_baud": 57600, "writes": []}

    class MockBusDriver(FakeDynamixelDriver):
        def __init__(self, ids, port, baudrate):
            if baudrate != state["live_baud"]:
                raise ConnectionError(f"No reply at {baudrate}")
            super().__init__(ids=ids)

        def write_register(self, name, values):
            super().write_register(name, values)
            state["writes"].append((name, list(values)))
            if name == "baud_rate":
                for b, reg in XL330_BAUD_TO_REG.items():
                    if reg == values[0]:
                        state["live_baud"] = b

    drv, active = open_xl330_driver_with_scan(
        ids=[1, 2, 3, 4, 5, 6, 7],
        port="/dev/mock0",
        desired_baudrate=1000000,
        auto_configure_baudrate=True,
        driver_cls=MockBusDriver,
    )
    assert active == 1000000
    assert state["live_baud"] == 1000000
    assert any(w[0] == "baud_rate" for w in state["writes"])
    drv.close()


def test_lost_bus_raises_instead_of_returning_old_sample():
    drv = object.__new__(XL330Driver)  # skip __init__, which needs a serial port
    drv._ids = (1,)
    drv._lock = Lock()
    drv._stop_event = Event()
    drv._thread = None
    drv._sample = None
    drv._error_count = 0
    drv._poll_sleep_sec = 0.001
    drv._max_sample_age_sec = 0.1
    bus = {"alive": True}

    def read_register(name):
        if not bus["alive"]:
            raise RuntimeError("no reply")
        return [1024]

    drv.read_register = read_register
    drv.start_polling()
    try:
        assert drv.get_joints_rad()[0] == pytest.approx(math.pi / 2)
        bus["alive"] = False
        time.sleep(0.25)
        with pytest.raises(RuntimeError, match="old"):
            drv.get_joints_rad()
        bus["alive"] = True
        time.sleep(0.05)
        assert drv.get_joints_rad()[0] == pytest.approx(math.pi / 2)
    finally:
        drv.stop_polling()
