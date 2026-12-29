"""Unit tests for STS3215 position decoding, lost-bus detection and the mock start pose."""

import math
import time
import types
from threading import Event, Lock

import numpy as np
import pytest

from gello_crx_sts3215.config_models import LeaderConfig
from gello_crx_sts3215.servo_driver import FeetechSTS3215Driver, decode_position


@pytest.mark.parametrize(
    "raw,expected",
    [(0, 0), (4095, 4095), (4096, 0), (0x8000 | 10, 4086), (0x8000 | 4096, 0)],
)
def test_decode_position_uses_bit_15_as_sign(raw, expected):
    assert decode_position(raw) == expected


def test_position_offset_does_not_reverse_direction():
    # Moving down through zero: 2, 1, 0, -1, -2 with a sign bit on the negative values
    counts = [decode_position(r) for r in (2, 1, 0, 0x8001, 0x8002)]
    steps = [(b - a + 2048) % 4096 - 2048 for a, b in zip(counts, counts[1:])]
    assert steps == [-1, -1, -1, -1]


def test_lost_bus_raises_instead_of_returning_old_sample():
    drv = object.__new__(FeetechSTS3215Driver)  # skip __init__, which needs a serial port
    drv._ids = (1,)
    drv._lock = Lock()
    drv._stop_event = Event()
    drv._thread = None
    drv._sample = None
    drv._sync_read = None
    drv._error_count = 0
    drv._poll_sleep_sec = 0.001
    drv._max_sample_age_sec = 0.1
    drv._port_handler = None
    drv._scs = types.SimpleNamespace(COMM_SUCCESS=0)
    bus = {"alive": True}
    drv._packet_handler = types.SimpleNamespace(
        read2ByteTxRx=lambda port, sid, addr: (1024, 0, 0) if bus["alive"] else (0, -6, 0),
        getTxRxResult=lambda rc: "no reply",
    )
    drv.start_polling()
    try:
        assert drv.get_joints_rad()[0] == pytest.approx(math.pi / 2)
        bus["alive"] = False
        time.sleep(0.25)
        with pytest.raises(RuntimeError, match="old"):
            drv.get_joints_rad()
        assert drv.error_count > 0
        bus["alive"] = True
        time.sleep(0.05)
        assert drv.get_joints_rad()[0] == pytest.approx(math.pi / 2)
    finally:
        drv.stop_polling()


def test_unimplemented_servo_type_is_rejected():
    with pytest.raises(ValueError, match="servo_type"):
        LeaderConfig(servo_type="dynamixel_xl330").validate()


def test_mock_leader_starts_in_zero_pose(monkeypatch):
    import importlib
    import sys

    from test_ros2_nodes_mocked import PKG_ROOT, _install_fake_ros2
    from gello_crx_sts3215.config_models import load_arm_config

    _install_fake_ros2(monkeypatch)
    sys.modules.pop("gello_crx_sts3215.leader_node", None)
    leader_mod = importlib.import_module("gello_crx_sts3215.leader_node")
    cfg = load_arm_config(PKG_ROOT / "config" / "crx10ia_single.yaml")
    cfg.leader.use_mock = True
    cfg.leader.assembly_offsets_rad = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    node = leader_mod.GelloLeaderNode(arm_cfg=cfg)
    node._on_timer()
    position = node.pubs["leader/joint_states"].messages[-1].position
    np.testing.assert_allclose(position, np.zeros(6), atol=2e-3)
    assert node.pubs["leader/gripper_command"].messages[-1].data == pytest.approx(0.0, abs=2e-3)
    sys.modules.pop("gello_crx_sts3215.leader_node", None)
