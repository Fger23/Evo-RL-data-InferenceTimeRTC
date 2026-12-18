from types import SimpleNamespace

import pytest

from lerobot.motors import MotorCalibration
from lerobot.robots.bi_piper_follower.bi_piper_follower import BiPiperFollower
from lerobot.robots.piper_follower import PiperFollower, PiperFollowerConfig
from lerobot.utils.piper_sdk import PIPER_ACTION_KEYS, PIPER_JOINT_ACTION_KEYS


@pytest.fixture
def make_follower():
    def make(port):
        follower = object.__new__(PiperFollower)
        follower.config = PiperFollowerConfig(port=port, require_calibration=False, mode_refresh_interval_s=0)
        follower.calibration = {}
        follower.cameras = {}
        follower._is_connected = True
        follower._teleop_send_only_mode = False
        follower._teleop_alignment_mode = False
        follower._can_feedback = SimpleNamespace(
            ctrl_mode=lambda: 0x01, joint_positions=lambda: dict.fromkeys(PIPER_JOINT_ACTION_KEYS, 0.0)
        )
        calls = []
        follower.arm = SimpleNamespace(
            MotionCtrl_2=lambda *args: calls.append(("mode", args)),
            JointCtrl=lambda *args: calls.append(("joints", args)),
            GripperCtrl=lambda *args: pytest.fail("Alignment sent a gripper command"),
        )
        return follower, calls

    return make


@pytest.mark.parametrize("speed_ratio", [100, 60])
def test_alignment_sends_full_target_once_and_normal_send_restores_mode(make_follower, speed_ratio):
    follower, calls = make_follower("mock")
    follower.config.speed_ratio = speed_ratio
    targets = (5.25, -3.5, 2.0, 1.0, -8.0, 17.5)
    action = dict(zip(PIPER_JOINT_ACTION_KEYS, targets, strict=True))
    joint_commands = (5250, -3500, 2000, 1000, -8000, 17500)
    assert follower.send_teleop_alignment_target(action) == action
    assert calls == [("mode", (1, 1, speed_ratio, 0)), ("joints", joint_commands)]

    assert follower.send_action(action) == action
    assert calls[2:] == [("mode", (1, 1, speed_ratio, 0xAD)), ("joints", joint_commands)]


def test_alignment_uses_existing_calibration_conversion_and_limits(make_follower):
    follower, calls = make_follower("mock")
    follower.calibration = {
        key: MotorCalibration(id=i, drive_mode=1, homing_offset=0, range_min=-1000, range_max=250)
        for i, key in enumerate(PIPER_ACTION_KEYS)
    }
    assert follower.send_teleop_alignment_target(
        dict.fromkeys(PIPER_JOINT_ACTION_KEYS, -0.5)
    ) == dict.fromkeys(PIPER_JOINT_ACTION_KEYS, -0.25)
    assert calls == [("mode", (1, 1, 100, 0)), ("joints", (250,) * 6)]


def test_alignment_rejects_invalid_targets_and_missing_feedback_before_sending(make_follower):
    follower, calls = make_follower("mock")
    for action in (
        {},
        dict.fromkeys(PIPER_JOINT_ACTION_KEYS, float("nan")),
        dict.fromkeys(PIPER_JOINT_ACTION_KEYS[:-1], 0.0),
        dict.fromkeys(PIPER_ACTION_KEYS, 0.0),
    ):
        with pytest.raises(ValueError):
            follower.send_teleop_alignment_target(action)

    follower._can_feedback.joint_positions = lambda: None
    with pytest.raises(RuntimeError, match="fresh follower joint feedback"):
        follower.send_teleop_alignment_target(dict.fromkeys(PIPER_JOINT_ACTION_KEYS, 0.5))
    assert calls == []


def test_bimanual_alignment_does_not_send_to_an_untargeted_arm(make_follower):
    robot = object.__new__(BiPiperFollower)
    robot.left_arm, left_calls = make_follower("left")
    robot.right_arm, right_calls = make_follower("right")
    action = {f"left_{key}": 0.25 for key in PIPER_JOINT_ACTION_KEYS}
    with pytest.raises(ValueError):
        robot.send_teleop_alignment_target({**action, "right_joint_1.pos": 0.0})
    assert left_calls == right_calls == []

    assert robot.send_teleop_alignment_target(action) == action
    assert left_calls == [("mode", (1, 1, 100, 0)), ("joints", (250,) * 6)]
    assert right_calls == []
