from threading import Event
from types import SimpleNamespace

import pytest

from lerobot.utils.piper_sdk import PIPER_JOINT_ACTION_KEYS
from lerobot.utils.piper_teleop import PiperDirectFollow


def joint_targets(prefix, angle):
    return {f"{prefix}{key}": angle for key in PIPER_JOINT_ACTION_KEYS}


def test_bimanual_direct_follow_sends_only_fresh_changed_groups_and_tracks_applied_targets():
    left = {**joint_targets("left_", 20.125), "left_gripper.pos": 17.0}
    right = joint_targets("right_", -8.125)
    samples = iter(
        [
            None,
            {**left, "right_joint_1.pos": 4.0},
            left,
            {**left, **right},
            None,
            {**joint_targets("left_", float("nan")), **right},
            joint_targets("left_", 31.125),
        ]
    )
    finished = Event()
    commands = []

    def read_action():
        try:
            return next(samples)
        except StopIteration:
            finished.set()
            return None

    def send_action(action):
        commands.append(action)
        return {key: round(value, 1) for key, value in action.items() if not key.endswith("gripper.pos")}

    teleop = SimpleNamespace(get_takeover_action_if_ready=read_action)
    robot = SimpleNamespace(send_action=send_action)
    with PiperDirectFollow(teleop, robot, {}) as follower:
        assert finished.wait(2.0)
        follower.last_action().clear()

    assert commands == [left, right, joint_targets("left_", 31.125)]
    assert follower.last_action() == {**joint_targets("left_", 31.1), **joint_targets("right_", -8.1)}


def test_single_direct_follow_propagates_send_error_without_replay():
    command = joint_targets("", 3.0)
    attempted = Event()
    commands = []

    def send_action(action):
        commands.append(action)
        attempted.set()
        raise ConnectionError("CAN disconnected")

    teleop = SimpleNamespace(get_action_if_ready=lambda: command)
    robot = SimpleNamespace(send_action=send_action)
    with (
        pytest.raises(ConnectionError, match="CAN disconnected"),
        PiperDirectFollow(teleop, robot, {}) as follower,
    ):
        assert attempted.wait(2.0)
    assert commands == [command]
    with pytest.raises(ConnectionError, match="CAN disconnected"):
        follower.last_action()


@pytest.mark.parametrize("flag", ["exit_early", "stop_recording"])
def test_direct_follow_does_not_dispatch_after_episode_stop_during_read(flag):
    events = {}
    commands = []

    def read_action():
        events[flag] = True
        return joint_targets("", 20.0)

    teleop = SimpleNamespace(get_action_if_ready=read_action)
    robot = SimpleNamespace(send_action=commands.append)
    with PiperDirectFollow(teleop, robot, events) as follower:
        follower._thread.join(timeout=2.0)
        assert not follower._thread.is_alive()

    assert commands == []
    assert follower.last_action() == {}


def test_direct_follow_joins_and_does_not_dispatch_if_context_closes_during_read():
    reading = Event()
    commands = []

    def read_action():
        reading.set()
        assert follower._stop.wait(2.0)
        return joint_targets("", 20.0)

    teleop = SimpleNamespace(get_action_if_ready=read_action)
    robot = SimpleNamespace(send_action=commands.append)
    follower = PiperDirectFollow(teleop, robot, {})
    with follower:
        assert reading.wait(2.0)

    assert not follower._thread.is_alive()
    assert commands == []
