"""Exercise standalone setup without importing Linux-only terminal or robot modules."""

import ast
import logging
import sys
from contextlib import nullcontext
from pathlib import Path
from pprint import pformat
from types import SimpleNamespace

import pytest


class IdentityProcessorStep:
    pass


@pytest.fixture
def standalone_functions():
    source = Path(__file__).resolve().parents[2] / "src/lerobot/scripts/lerobot_teleoperate.py"
    parsed = ast.parse(source.read_text(encoding="utf-8"))
    names = {
        "_processor_pipeline_needs_observation",
        "_teleop_needs_robot_observation",
        "_configure_robot_for_lightweight_teleop",
        "teleop_loop",
        "teleoperate",
    }
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    for node in parsed.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
    assert len(nodes) == 1 + len(names)
    namespace = {
        "IdentityProcessorStep": IdentityProcessorStep,
        "LOOP_STATUS_INTERVAL_S": 0.5,
        "asdict": vars,
        "logging": logging,
        "nullcontext": nullcontext,
        "pformat": pformat,
        "sys": sys,
    }
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(source), "exec"),
        namespace,
    )
    return namespace


@pytest.mark.parametrize(
    ("robot_type", "teleop_type", "display_data", "outcome"),
    [
        ("bi_piper_follower", "bi_piper_leader", False, "interrupt"),
        ("bi_piper_follower", "bi_piper_leader", True, "duration"),
        ("bi_piper_follower", "bi_piper_leader", False, "alignment_error"),
        ("so101_follower", "so101_leader", False, "duration"),
        ("piper_follower", "piper_leader", False, "duration"),
    ],
)
def test_standalone_teleoperate_setup_and_cleanup(
    standalone_functions, robot_type, teleop_type, display_data, outcome
):
    calls = []
    uses_direct_follow = teleop_type == "bi_piper_leader"

    class Device:
        def __init__(self, name):
            self.name = name
            self.is_connected = False

        def set_teleop_send_only_mode(self, enabled):
            assert self.name == "robot" and enabled and not self.is_connected
            calls.append("headless")

        def set_teleop_joint_feedback(self):
            assert self.name == "robot" and not self.is_connected
            calls.append("receive joint feedback")

        def connect(self):
            calls.append(f"connect {self.name}")
            self.is_connected = True

        def disconnect(self):
            calls.append(f"disconnect {self.name}")
            self.is_connected = False

    teleop = Device("teleop")
    teleop.uses_firmware_leader_mode = teleop_type in {"piper_leader", "bi_piper_leader"}
    robot = Device("robot")

    def start_piper_teleop(leader, follower):
        assert leader is teleop and follower is robot
        calls.append("shared startup")
        leader.connect()
        follower.set_teleop_joint_feedback()
        follower.connect()
        if outcome == "alignment_error":
            raise RuntimeError("alignment failed")

    class DirectFollow:
        def __init__(self, leader, follower, events):
            assert leader is teleop and follower is robot and events == {}
            assert teleop.is_connected and robot.is_connected

        def __enter__(self):
            calls.append("start worker")
            return self

        def __exit__(self, *exc):
            assert teleop.is_connected and robot.is_connected
            calls.append("join worker")

    def teleop_loop(**kwargs):
        assert isinstance(kwargs.get("piper_direct_follow"), DirectFollow) is uses_direct_follow
        calls.append("loop")
        if outcome == "interrupt":
            raise KeyboardInterrupt

    identity_pipeline = SimpleNamespace(steps=[IdentityProcessorStep()])
    standalone_functions.update(
        init_logging=lambda: None,
        sanity_check_bimanual_piper_pair=lambda *args: None,
        init_rerun=lambda **kwargs: calls.append("display"),
        make_robot_from_config=lambda config: robot,
        make_teleoperator_from_config=lambda config: teleop,
        make_default_processors=lambda: (identity_pipeline,) * 3,
        start_piper_teleop=start_piper_teleop,
        PiperDirectFollow=DirectFollow,
        teleop_loop=teleop_loop,
    )
    cfg = SimpleNamespace(
        robot=SimpleNamespace(type=robot_type),
        teleop=SimpleNamespace(type=teleop_type),
        fps=60,
        teleop_time_s=1.0,
        display_data=display_data,
        display_ip=None,
        display_port=None,
        display_compressed_images=True,
    )

    if outcome == "alignment_error":
        with pytest.raises(RuntimeError, match="alignment failed"):
            standalone_functions["teleoperate"](cfg)
    else:
        standalone_functions["teleoperate"](cfg)

    assert calls[0] == ("display" if display_data else "headless")
    assert calls[-2:] == ["disconnect robot", "disconnect teleop"]
    if uses_direct_follow:
        assert calls[1:5] == ["shared startup", "connect teleop", "receive joint feedback", "connect robot"]
        assert calls[5:-2] == (
            [] if outcome == "alignment_error" else ["start worker", "loop", "join worker"]
        )
    else:
        assert "shared startup" not in calls and "start worker" not in calls
        assert calls[-5:-2] == ["connect teleop", "connect robot", "loop"]


@pytest.mark.parametrize("display_data", [False, True])
def test_direct_standalone_loop_reads_only_worker_targets(standalone_functions, display_data):
    clock = SimpleNamespace(now=0.0)
    action = {"left_joint_1.pos": 12.0}
    obs = {"left_joint_1.pos": 10.0}
    observations = []
    logged = []
    direct_follow = SimpleNamespace(last_action=lambda: action)

    def get_observation():
        observations.append(obs)
        return obs

    standalone_functions.update(
        time=SimpleNamespace(perf_counter=lambda: clock.now, monotonic=lambda: clock.now),
        precise_sleep=lambda elapsed: setattr(clock, "now", clock.now + elapsed),
        log_rerun_data=lambda **kwargs: logged.append(kwargs),
        move_cursor_up=lambda *args: None,
    )
    # A direct loop must neither ask the leader for a new action nor write CAN.
    # The fake objects intentionally do not provide those methods.
    processor = SimpleNamespace(steps=[IdentityProcessorStep()])
    standalone_functions["teleop_loop"](
        teleop=SimpleNamespace(uses_firmware_leader_mode=True),
        robot=SimpleNamespace(action_features=dict.fromkeys(action, float), get_observation=get_observation),
        fps=60,
        display_data=display_data,
        duration=0.01,
        teleop_action_processor=processor,
        robot_action_processor=processor,
        robot_observation_processor=lambda observation: observation,
        piper_direct_follow=direct_follow,
    )
    assert observations == ([obs] if display_data else [])
    if display_data:
        assert logged[0]["action"] == action
        assert logged[0]["observation"] == obs
    else:
        assert logged == []
