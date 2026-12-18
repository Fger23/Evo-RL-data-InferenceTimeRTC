"""Pose gate transport and actor routing with synthetic observations only."""

import pickle
from dataclasses import replace
from types import SimpleNamespace

import grpc
import numpy as np
import pytest
from test_rlt_runtime import fixture_service

from lerobot.inference_time_rtc.configs import InferenceTimeRTCConfig, RTCRLTConfig, RTCServerConfig
from lerobot.inference_time_rtc.policy_server import RTCPolicyServer
from lerobot.inference_time_rtc.protocol import (
    RLT_PHASE_HEADER,
    RLT_POSE_HEADER,
    SESSION_HEADER,
    RTCActionChunk,
    RTCObservation,
    SessionInstructions,
    rlt_row_mask,
    validate_rlt_stage,
)
from lerobot.inference_time_rtc.rlt.runtime import predict_chunk, warmup_head
from lerobot.transport import services_pb2
from lerobot.transport.utils import send_bytes_in_chunks


@pytest.fixture
def pose():
    return RTCRLTConfig(
        enabled=True,
        checkpoint="dummy",
        mode="pose",
        pose_model="piper",
        pose_target_deg=[0.0, 30.0, -25.0, 0.0, 0.0, 0.0],
        pose_enter_mm=10.0,
        pose_exit_mm=20.0,
        pose_enter_deg=4.0,
        pose_exit_deg=8.0,
    )


def observation(active, *, prefix=0, recovery=0):
    return RTCObservation(
        1, 0, {}, np.zeros((prefix, 2), np.float32) if prefix else None, recovery or 1,
        recovery_prefix_steps=recovery, episode_step=987, rlt_pose_active=active,
    )


@pytest.mark.parametrize(
    "active,prefix,recovery,first",
    [(False, 0, 0, 10), (True, 0, 0, 0), (True, 2, 0, 2), (True, 8, 0, 4), (True, 0, 3, 3)],
)
def test_pose_mask_preserves_continuation_and_recovery_prefix(pose, active, prefix, recovery, first):
    request = observation(active, prefix=prefix, recovery=recovery)
    mask = rlt_row_mask(pose, request, count=10, horizon=4)
    np.testing.assert_array_equal(mask, np.arange(10) >= first)
    actions = np.zeros((10, 2), np.float32)
    result = RTCActionChunk(1, 0, actions, actions, rlt_applied=active, rlt_action_mask=mask)
    validate_rlt_stage(result, request, pose, 4)
    # A stale response from the opposite phase must fail even for the same step.
    with pytest.raises(ValueError, match="pose gate"):
        validate_rlt_stage(result, replace(request, rlt_pose_active=not active), pose, 4)


def test_legacy_step_request_and_wrong_mode():
    step = RTCRLTConfig(enabled=True, checkpoint="dummy", start_step=985, end_step=990)
    legacy = observation(None)
    del legacy.rlt_pose_active
    del step.mode
    np.testing.assert_array_equal(rlt_row_mask(step, legacy, 10, 4), np.arange(10) < 3)
    for cfg in (step, RTCRLTConfig()):
        with pytest.raises(ValueError, match="rlt_pose_active"):
            rlt_row_mask(cfg, observation(False), 10, 4)


def test_server_advertises_pose_and_rejects_missing_or_non_boolean_gates_before_queueing(pose):
    service = RTCPolicyServer(RTCServerConfig(checkpoint_root="."))
    service.instructions = SessionInstructions(
        {}, ("j1", "j2"), 30, InferenceTimeRTCConfig(auto_delay=False), rlt=pose
    )
    service.session_id = "test"
    ready = {}

    def abort(code, reason):
        assert code == grpc.StatusCode.INVALID_ARGUMENT
        raise ValueError(reason)

    context = SimpleNamespace(
        invocation_metadata=lambda: ((SESSION_HEADER, "test"),),
        send_initial_metadata=ready.update,
        abort=abort,
    )
    service.Ready(services_pb2.Empty(), context)
    assert ready[RLT_PHASE_HEADER] == "1"
    assert RLT_POSE_HEADER == "rtc-rlt-pose-gate" and ready[RLT_POSE_HEADER] == "1"

    def send(request):
        payload = send_bytes_in_chunks(pickle.dumps(request), services_pb2.Observation)
        service.SendObservations(payload, context)

    for invalid in (None, 0, 1, "true", np.bool_(False)):
        with pytest.raises(ValueError, match="rlt_pose_active"):
            send(observation(invalid))
        assert service.pending is None and service.last_request_id == -1
    send(observation(False))
    assert service.pending.observation.rlt_pose_active is False


def test_pose_warmup_uses_synthetic_gate_and_does_not_latch_actor_on(tmp_path, pose):
    service, instructions, physical = fixture_service(tmp_path)
    instructions.rlt = pose
    instructions.lerobot_features = {"observation.state": {"names": list(instructions.action_names)}}
    service.config.warmup_task = "synthetic"
    seen = []

    def actor(tokens, proprio, reference, protected_steps, action_mask):
        seen.append(protected_steps)
        np.testing.assert_array_equal(action_mask[0], np.arange(10) >= protected_steps)
        return reference + action_mask.unsqueeze(-1).float()

    service.rlt_head = SimpleNamespace(config=SimpleNamespace(token_pool_size=4), predict_chunk=actor)
    warmup_head(service, instructions, is_active=lambda: True)
    assert seen == [0, 0, 0, 4, 4, 4]
    off = predict_chunk(service, observation(False), instructions)
    assert not off.rlt_applied and not off.rlt_action_mask.any() and not service.predict_calls[-1]
    np.testing.assert_array_equal(off.processed_actions, physical)
    on = predict_chunk(service, observation(True, recovery=3), instructions)
    assert on.rlt_applied and seen[-1] == 3
    np.testing.assert_array_equal(on.processed_actions[:3], physical[:3])
    assert np.all(on.processed_actions[3:] > physical[3:])
