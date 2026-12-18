"""Exercise pose-gated recording over loopback RPCs without connecting to hardware."""

import pickle
import threading

import grpc
import numpy as np
import pytest
from test_recording_client import FakeRobot, MockRTC, running_client, wait_until

from lerobot.inference_time_rtc.configs import RTCRecoveryConfig, RTCRLTConfig
from lerobot.inference_time_rtc.protocol import (
    CHECKPOINT_SELECTION_HEADER,
    CURRENT_POSE_RECOVERY_HEADER,
    POLICY_TYPE_HEADER,
    PROTOCOL_VERSION,
    RLT_HEADER,
    RLT_POSE_HEADER,
    SESSION_HEADER,
    RTCActionChunk,
    rlt_row_mask,
)
from lerobot.transport import services_pb2

JOINTS = {f"joint_{i}.pos": float for i in range(1, 7)}
TARGET = [0.0, 30.0, -25.0, 0.0, 0.0, 0.0]
INSIDE = dict(zip(JOINTS, TARGET, strict=True))
OUTSIDE = {**INSIDE, "joint_1.pos": 30.0}


class PoseRTC(MockRTC):
    """Hold individual replies so phase changes occur at known RPC boundaries."""

    def __init__(self):
        super().__init__()
        self.gates = {}
        self.advertise_pose = True

    def hold(self, request_id):
        self.gates[request_id] = threading.Event()
        return self.gates[request_id]

    def Ready(self, request, context):  # noqa: N802
        metadata = dict(context.invocation_metadata())
        if metadata.get("rtc-command") == "close" and metadata.get(SESSION_HEADER) == self.owner:
            self.pending = None
            self.owner = None
        ready = (
            ("rtc-protocol", PROTOCOL_VERSION),
            (POLICY_TYPE_HEADER, "pi05"),
            (CURRENT_POSE_RECOVERY_HEADER, "1"),
            (CHECKPOINT_SELECTION_HEADER, "1"),
            (RLT_HEADER, "1"),
        )
        if self.advertise_pose:
            ready += ((RLT_POSE_HEADER, "1"),)
        context.send_initial_metadata(ready)
        return services_pb2.Empty()

    def GetActions(self, request, context):  # noqa: N802
        assert self.pending is not None and not self.busy
        self.busy = True
        captured, self.pending = self.pending, None
        try:
            gate = self.gates.get(captured.request_id)
            while gate is not None and not self.release.is_set() and not gate.wait(0.01):
                if not context.is_active():
                    context.abort(grpc.StatusCode.CANCELLED, "Cancelled pose test")
            cfg = self.instructions[-1]
            count = cfg.actions_per_chunk
            reference = np.full((count, len(JOINTS)), captured.request_id, dtype=np.float32)
            if captured.prev_chunk_left_over is not None:
                prefix = captured.prev_chunk_left_over
                reference[: len(prefix)] = prefix
            mask = rlt_row_mask(cfg.rlt, captured, count, cfg.rtc.execution_horizon)
            actions = reference.copy()
            actions[mask] += 100
            result = RTCActionChunk(
                captured.request_id,
                captured.start_step,
                actions,
                actions.copy(),
                rlt_applied=bool(mask.any()),
                rlt_action_mask=mask,
                rlt_reference_actions=reference,
            )
            self.finished.append(captured.request_id)
            return services_pb2.Actions(data=pickle.dumps(result))
        finally:
            self.busy = False


@pytest.fixture
def pose_client(monkeypatch):
    pytest.importorskip("pinocchio")
    monkeypatch.setattr(FakeRobot, "observation_features", JOINTS)
    monkeypatch.setattr(FakeRobot, "action_features", JOINTS)
    config = RTCRLTConfig(
        enabled=True,
        checkpoint="dummy",
        mode="pose",
        pose_model="piper",
        pose_target_deg=TARGET.copy(),
        pose_enter_mm=10.0,
        pose_exit_mm=20.0,
        pose_enter_deg=4.0,
        pose_exit_deg=8.0,
        pose_confirm_frames=1,
    )
    recovery = RTCRecoveryConfig(enabled=True, prefix_steps=3, max_observation_age_s=3.0)
    with running_client(PoseRTC(), rlt=config, recovery=recovery) as pair:
        yield pair


def wait_for(client, condition):
    wait_until(lambda: client.error is not None or condition())
    assert client.error is None


def due(client, observation, timestep):
    client._next_command_at = None
    return client.get_action(observation, "task", timestep)


def start(client, observation):
    client.start()
    client.reset()
    assert due(client, observation, 0) is None
    wait_for(client, lambda: client.action_ready)


def test_pose_mode_requires_server_capability_before_recording(pose_client):
    client, service = pose_client
    service.advertise_pose = False
    with pytest.raises(RuntimeError, match="pose"):
        client.start()
    assert not service.instructions and not service.observations


@pytest.mark.parametrize("before,after,active", [(INSIDE, OUTSIDE, False), (OUTSIDE, INSIDE, True)])
def test_pose_change_drops_live_queue_and_prefix_but_preserves_step(pose_client, before, after, active):
    client, service = pose_client
    refresh = service.hold(1)
    start(client, before)
    assert service.observations[0].rlt_pose_active is (not active)
    assert due(client, before, 1) is not None
    assert client.last_reservation.rlt_applied is (not active)
    assert not client.refresh_hold_target
    assert client._buffer.qsize() > client.cfg.rtc.queue_threshold

    assert due(client, after, 2) is None
    assert client.last_reservation is None and not client.motion_paused
    assert client.refresh_hold_target
    assert client._buffer.snapshot() == (1, None, False)
    assert client._latest_observation.rlt_pose_active is active
    wait_for(client, lambda: len(service.observations) == 2)
    request = service.observations[1]
    assert request.rlt_pose_active is active
    assert request.start_step == 1 and request.episode_step == 2
    assert request.prev_chunk_left_over is None and request.recovery_prefix_steps == 0

    refresh.set()
    wait_for(client, lambda: client.action_ready)
    assert due(client, after, 3)["joint_1.pos"] == (101.0 if active else 1.0)
    assert not client.refresh_hold_target
    assert client.last_reservation.rlt_applied is active
    assert client.last_reservation.step == 1 and client.last_reservation.chunk_index == 0


@pytest.mark.parametrize("reenter", [False, True], ids=["exit", "exit-and-reenter"])
def test_inflight_actor_reply_cannot_refill_queue_even_after_aba(pose_client, reenter):
    client, service = pose_client
    old, fresh = service.hold(1), service.hold(2)
    start(client, INSIDE)
    for step in range(4):
        assert due(client, INSIDE, step) is not None
    wait_for(client, lambda: service.busy)
    assert service.observations[1].rlt_pose_active is True
    assert due(client, OUTSIDE, 4) is None
    if reenter:
        assert due(client, INSIDE, 5) is None
    old.set()
    wait_for(client, lambda: len(service.observations) == 3)
    assert 1 in service.finished
    assert client._buffer.snapshot() == (4, None, False)
    assert not client.action_ready and not client.motion_paused
    request = service.observations[2]
    assert request.rlt_pose_active is reenter
    assert request.episode_step == (5 if reenter else 4)
    assert request.start_step == 4 and request.prev_chunk_left_over is None
    fresh.set()
    wait_for(client, lambda: client.action_ready)
    assert due(client, INSIDE if reenter else OUTSIDE, 6) is not None
    assert client.last_reservation.request_id == 2
    assert client.last_reservation.rlt_applied is reenter


def test_pose_exit_before_recovery_dispatch_requires_fresh_paused_observation(pose_client):
    client, service = pose_client
    old, replacement = service.hold(1), service.hold(3)
    start(client, INSIDE)
    for step in range(4):
        assert due(client, INSIDE, step) is not None
    wait_for(client, lambda: service.busy)
    for step in range(4, 10):
        assert due(client, INSIDE, step) is not None
    assert due(client, INSIDE, 10) is None
    assert client.motion_paused
    assert due(client, INSIDE, 11) is None
    old.set()
    wait_for(client, lambda: client._pending_recovery is not None)
    snapshot, result = client._pending_recovery
    assert snapshot.rlt_pose_active is True and service.observations[2].rlt_pose_active is True
    assert result.request_id == 2 and result.rlt_applied

    # A recovered chunk is only committed on the next get_action. That frame is outside.
    assert due(client, OUTSIDE, 12) is None
    assert client.last_reservation is None and client._pending_recovery is None
    assert client.motion_paused and client._buffer.paused_step() == 11
    assert client.refresh_hold_target
    wait_for(client, lambda: len(service.observations) == 4)
    request = service.observations[3]
    assert request.rlt_pose_active is False and request.observation["joint_1.pos"] == 30.0
    assert request.start_step == 11 and request.episode_step == 12
    assert request.prev_chunk_left_over is None
    assert request.recovery_prefix_steps == request.inference_delay == 3
    replacement.set()
    wait_for(client, lambda: client._pending_recovery is not None)
    assert due(client, OUTSIDE, 13)["joint_1.pos"] == 3.0
    assert not client.motion_paused and not client.last_reservation.rlt_applied
    assert client.last_reservation.request_id == 3 and client.last_reservation.step == 11


def test_takeover_resets_pose_hysteresis_and_prefix(pose_client):
    client, service = pose_client
    start(client, INSIDE)
    # Rotation of link6 alone is in the hysteresis band: stay active, never enter.
    band = {**INSIDE, "joint_6.pos": 6.0}
    assert due(client, band, 1) is not None
    assert client.last_reservation.rlt_applied
    client.pause()
    assert due(client, INSIDE, 2) is None
    client.reset()
    assert due(client, band, 120) is None
    wait_for(client, lambda: client.action_ready)
    resumed = service.observations[-1]
    assert resumed.rlt_pose_active is False
    assert resumed.start_step == 0 and resumed.episode_step == 120
    assert resumed.prev_chunk_left_over is None
    assert due(client, band, 121) is not None
    assert not client.last_reservation.rlt_applied
