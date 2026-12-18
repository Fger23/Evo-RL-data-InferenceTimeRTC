"""Exercise the standalone control clock and its RPC handoff without a physical robot."""

import numpy as np
import pytest

from lerobot.inference_time_rtc.configs import (
    InferenceTimeRTCConfig,
    RTCClientConfig,
    RTCRecoveryConfig,
    RTCRLTConfig,
)
from lerobot.inference_time_rtc.protocol import RTCActionChunk, rlt_row_mask
from lerobot.inference_time_rtc.robot_client import RTCRobotClient
from lerobot.robots.piper_follower.config_piper_follower import PiperFollowerConfig

TARGET = [0.0, 30.0, -25.0, 0.0, 0.0, 0.0]
NEAR = {f"joint_{i}.pos": value for i, value in enumerate(TARGET, 1)}
FAR = {**NEAR, "joint_6.pos": 30.0}


class Sensor:
    name = "piper_follower"
    action_features = observation_features = dict.fromkeys(NEAR, float)
    current = NEAR

    def get_joint_observation(self):
        return self.current.copy()

    def get_observation(self):
        return self.get_joint_observation()

    def send_action(self, command):
        pytest.fail("Dispatched a command from the previous phase")


@pytest.fixture
def client(monkeypatch):
    pytest.importorskip("pinocchio")
    cfg = RTCClientConfig(
        robot=PiperFollowerConfig(port="unused"),
        actions_per_chunk=10,
        rtc=InferenceTimeRTCConfig(execution_horizon=4, queue_threshold=6, inference_delay=1, auto_delay=False),
        rlt=RTCRLTConfig(
            enabled=True, checkpoint="actor.pt", mode="pose", pose_model="piper", pose_target_deg=TARGET,
            pose_enter_mm=10, pose_exit_mm=20, pose_enter_deg=4, pose_exit_deg=8, pose_confirm_frames=1,
        ),
        recovery=RTCRecoveryConfig(enabled=True, prefix_steps=3),
    )
    rtc = RTCRobotClient(cfg, robot=Sensor())
    rtc.chunk_size = 10
    rtc.server_policy_device = "cpu"
    rtc.requests = []

    def exchange(request, begin, ready):
        rtc.requests.append(request)
        rtc.request_id += 1
        mask = rlt_row_mask(cfg.rlt, request, 10, 4)
        raw = np.zeros((10, 6), np.float32)
        raw[mask] = 1
        return RTCActionChunk(
            request.request_id, request.start_step, raw, raw.copy(),
            rlt_applied=bool(mask.any()), rlt_action_mask=mask,
        ), 0.01

    monkeypatch.setattr(rtc, "_exchange_chunk", exchange)
    try:
        yield rtc
    finally:
        rtc.stop()


def tick(client, feedback):
    with client._dispatch_lock:
        client.robot.current = feedback
        client._update_rlt_phase(client.buffer.step, feedback)


def test_pose_rpc_waits_for_first_sample_and_rejects_aba_reply(client, monkeypatch):
    client.request_chunk()
    assert client.requests == []
    tick(client, NEAR)
    client.request_chunk()
    assert client.requests[0].rlt_pose_active is True
    assert client.buffer.reserve().rlt_applied
    exchange = client._exchange_chunk

    def change_during_rpc(*args):
        tick(client, FAR)
        tick(client, NEAR)
        return exchange(*args)

    monkeypatch.setattr(client, "_exchange_chunk", change_during_rpc)
    client.request_chunk()
    assert client.buffer.snapshot() == (1, None, False)
    assert client.buffer.last_request_id == 0
    assert client.refill_event.is_set()
    monkeypatch.setattr(client, "_exchange_chunk", exchange)
    tick(client, FAR)
    client.request_chunk()
    assert client.requests[-1].rlt_pose_active is False
    assert client.requests[-1].prev_chunk_left_over is None
    assert not client.buffer.reserve().rlt_applied


@pytest.mark.parametrize("paused", [False, True])
def test_control_checks_feedback_before_dispatch_or_recovery(client, paused, monkeypatch):
    tick(client, NEAR)
    client.request_chunk()
    if paused:
        client.buffer.reserve(skipped_steps=10, pause_on_exhaustion=True)
        client._request_recovery()
        assert client.requests[-1].rlt_pose_active is True
        assert client._pending_recovery is not None

    # Run exactly one control cycle. No camera read or RPC belongs on this thread.
    with monkeypatch.context() as control:
        control.setattr(client.robot, "get_observation", lambda: pytest.fail("unexpected image capture"))
        waits = iter([False, True])
        control.setattr(client.stop_event, "wait", lambda *_: next(waits))
        client.robot.current = FAR
        client.control_loop()
    assert client._rlt_phase is False and client._pending_recovery is None
    assert client.buffer.qsize() == 0 and client.buffer.motion_paused is paused
    if paused:
        client._request_recovery()
        assert client.requests[-1].rlt_pose_active is False
        assert client._commit_recovery()
        assert not client.buffer.reserve().rlt_applied
