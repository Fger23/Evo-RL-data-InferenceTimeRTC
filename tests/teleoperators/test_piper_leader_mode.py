# The simulated arm implements the PiPER SDK method names.
# ruff: noqa: N802

import struct
from types import SimpleNamespace

import pytest

from lerobot.teleoperators.piper_leader import PiperLeader, PiperLeaderConfig, piper_leader
from lerobot.utils import piper_teleop
from lerobot.utils.piper_sdk import PIPER_JOINT_ACTION_KEYS


class Clock:
    def __init__(self):
        self.now = 100.0

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds


class SimulatedPiper:
    def __init__(self, clock):
        self.clock = clock
        self.bus = SimpleNamespace(callback_function=lambda frame: None)
        self.calls = []

    def GetCanBus(self):
        return self.bus

    def ConnectPort(self):
        pass

    def DisconnectPort(self):
        pass

    def emit(self, can_id, data):
        self.clock.sleep(0.001)
        self.bus.callback_function(
            SimpleNamespace(
                arbitration_id=can_id,
                data=data,
                timestamp=self.clock.time(),
                is_rx=True,
                is_extended_id=False,
                is_remote_frame=False,
                is_error_frame=False,
            )
        )

    def emit_joints(self, first_id=0x155, pairs=3):
        for index in range(pairs):
            self.emit(first_id + index, struct.pack(">ii", 1000 * (2 * index + 1), 1000 * (2 * index + 2)))

    def MasterSlaveConfig(self, role, *_):
        self.calls.append(("role", role))
        if role == 0xFC:
            self.emit(0x2A1, bytes(8))
            self.emit_joints(first_id=0x2A5)

    def MotionCtrl_1(self, *, grag_teach_ctrl):
        self.calls.append(("teach", grag_teach_ctrl))

    def MotionCtrl_2(self, ctrl_mode, *_):
        self.calls.append(("motion", ctrl_mode))
        self.emit(0x2A1, bytes([ctrl_mode]) + bytes(7))

    def JointCtrl(self, *targets):
        self.calls.append(("hold", targets))

    def EnablePiper(self):
        return True


@pytest.fixture
def piper(monkeypatch, tmp_path):
    clock = Clock()
    sdk = SimulatedPiper(clock)
    monkeypatch.setattr(piper_leader, "time", clock)
    monkeypatch.setattr(piper_teleop, "time", clock)
    monkeypatch.setattr(piper_leader, "get_piper_sdk", lambda: (lambda **_: sdk, None))
    monkeypatch.setattr(piper_leader, "parse_piper_log_level", lambda _: None)
    leader = PiperLeader(
        PiperLeaderConfig(
            port="can1",
            calibration_dir=tmp_path,
            require_calibration=False,
            startup_sleep_s=0,
            sync_gripper=False,
        )
    )
    yield leader, sdk, clock
    if leader.is_connected:
        leader.disconnect()


@pytest.mark.parametrize("for_policy", [False, True])
def test_fresh_leader_frames_keep_the_fast_path(piper, for_policy):
    leader, sdk, clock = piper
    leader.connect(for_policy=for_policy)
    if for_policy:
        before = clock.time()
        leader.set_manual_control(True)
        assert clock.time() == before

    assert sdk.calls[-1] == ("role", 0xFA)
    sdk.emit_joints()
    assert leader.get_action_if_ready() == dict(zip(PIPER_JOINT_ACTION_KEYS, range(1, 7), strict=True))
    clock.sleep(1)
    assert leader.get_action_if_ready() is None
    leader.set_manual_control(False)
    assert not any(call[0] == "teach" for call in sdk.calls)


def test_missing_joint_frames_request_teach_once_and_still_gate_actions(piper):
    leader, sdk, clock = piper
    leader.connect()
    sdk.emit_joints(pairs=2)
    assert leader.get_action_if_ready() is None
    assert sdk.calls == [("role", 0xFA)]

    clock.sleep(0.26)
    assert leader.get_action_if_ready() is None
    assert sdk.calls == [("role", 0xFA), ("teach", 0x01)]
    sdk.emit(0x157, struct.pack(">ii", 5000, 6000))
    assert leader.get_action_if_ready() is None
    clock.sleep(0.5)
    assert leader.get_action_if_ready() is None
    assert sdk.calls == [("role", 0xFA), ("teach", 0x01)]

    sdk.emit_joints()
    assert leader.get_action_if_ready() == dict(zip(PIPER_JOINT_ACTION_KEYS, range(1, 7), strict=True))
    sdk.calls.clear()
    leader.set_manual_control(False)
    assert sdk.calls == [
        ("teach", 0x02),
        ("role", 0xFC),
        ("hold", (1000, 2000, 3000, 4000, 5000, 6000)),
        ("motion", 0x01),
        ("hold", (1000, 2000, 3000, 4000, 5000, 6000)),
    ]


def test_release_before_fallback_cancels_the_pending_start(piper):
    leader, sdk, clock = piper
    leader.connect()
    leader.set_manual_control(False)
    clock.sleep(1)
    assert not any(call[0] == "teach" for call in sdk.calls)
    leader.set_manual_control(True)
    assert leader.get_action_if_ready() is None
    assert sdk.calls[-1] == ("role", 0xFA)


@pytest.mark.parametrize("for_policy", [False, True])
def test_manual_connect_preserves_the_existing_teaching_stream(piper, monkeypatch, for_policy):
    leader, sdk, clock = piper
    monkeypatch.setattr(sdk, "ConnectPort", sdk.emit_joints)

    leader.connect(for_policy=for_policy, preserve_leader_mode=for_policy)
    leader.set_manual_control(True)
    assert leader.get_action_if_ready() == dict(zip(PIPER_JOINT_ACTION_KEYS, range(1, 7), strict=True))
    clock.sleep(1)
    assert leader.get_action_if_ready() is None
    assert sdk.calls == []


def test_policy_connect_still_restores_can_when_leader_frames_are_present(piper, monkeypatch):
    leader, sdk, _ = piper
    monkeypatch.setattr(sdk, "ConnectPort", sdk.emit_joints)

    leader.connect(for_policy=True)
    assert sdk.calls[0] == ("role", 0xFC)
    assert ("motion", 0x01) in sdk.calls
