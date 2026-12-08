"""Exercise real gRPC transport without model weights or connected hardware."""

import pickle
import threading
import time
from concurrent import futures
from types import SimpleNamespace

import draccus
import grpc
import numpy as np
import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature, RTCAttentionSchedule
from lerobot.inference_time_rtc import policy_server as server_module
from lerobot.inference_time_rtc.action_buffer import RTCActionBuffer
from lerobot.inference_time_rtc.configs import InferenceTimeRTCConfig, RTCClientConfig, RTCServerConfig
from lerobot.inference_time_rtc.policy_server import RTCPolicyServer
from lerobot.inference_time_rtc.protocol import (
    PROTOCOL_VERSION,
    SESSION_HEADER,
    RTCActionChunk,
    RTCObservation,
)
from lerobot.inference_time_rtc.robot_client import RTCRobotClient
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.robots.piper_follower.config_piper_follower import PiperFollowerConfig
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import send_bytes_in_chunks
from lerobot.utils.constants import ACTION


def chunk(request_id=0, start_step=0, length=50):
    raw = np.arange(length * 2, dtype=np.float32).reshape(length, 2)
    return RTCActionChunk(request_id, start_step, raw, raw + 100)


def test_bootstrap_and_normalized_prefix():
    buffer = RTCActionBuffer()
    for _ in range(100):
        assert buffer.advance() is None
    assert buffer.merge(chunk()) == 0
    np.testing.assert_array_equal(buffer.advance(), [100, 101])
    step, prefix, started = buffer.snapshot()
    assert step == 1 and started
    np.testing.assert_array_equal(prefix[0], [2, 3])
    prefix[:] = -1
    assert buffer.snapshot()[1][0, 0] == 2  # snapshots cannot mutate the queue


def test_merge_uses_elapsed_command_slots_and_never_averages():
    buffer = RTCActionBuffer()
    buffer.merge(chunk())
    buffer.advance()
    step, _, _ = buffer.snapshot()
    buffer.advance(skipped_steps=2)
    assert buffer.merge(chunk(1, step)) == 3
    np.testing.assert_array_equal(buffer.advance(), [106, 107])
    assert buffer.merge(chunk(0, 0)) is None  # late results never overwrite a newer chunk


def test_queue_underrun_still_advances_timeline():
    buffer = RTCActionBuffer()
    buffer.merge(chunk(length=2))
    buffer.advance()
    buffer.advance()
    assert buffer.advance() is None
    assert buffer.snapshot()[0] == 3
    assert buffer.snapshot()[1] is None
    with pytest.raises(RuntimeError, match="Entire RTC chunk expired"):
        buffer.merge(chunk(1, 0, length=2))


@pytest.mark.parametrize(
    "prefix_length,actual_delay,horizon",
    [(35, 29, 25), (21, 27, 21), (35, 25, 25)],
)
def test_late_splice_is_rejected_without_changing_pending_actions(prefix_length, actual_delay, horizon):
    buffer = RTCActionBuffer()
    buffer.merge(chunk())
    for _ in range(50 - prefix_length):
        buffer.advance()
    start_step, _, _ = buffer.snapshot()
    for _ in range(actual_delay):
        buffer.advance()
    before = buffer.snapshot()
    with pytest.raises(RuntimeError, match="RTC prefix continuity lost"):
        buffer.merge(chunk(1, start_step), prefix_horizon=horizon)
    assert buffer.last_request_id == 0
    assert buffer.snapshot()[0] == before[0]
    if before[1] is None:
        assert buffer.snapshot()[1] is None
    else:
        np.testing.assert_array_equal(buffer.snapshot()[1], before[1])
    assert buffer.last_splice.actual_delay == actual_delay
    assert buffer.last_splice.effective_horizon == horizon


def test_splice_diagnostics_compare_old_and_new_at_same_future_slot():
    buffer = RTCActionBuffer()
    buffer.merge(chunk())
    for _ in range(15):
        buffer.advance()
    start_step, _, _ = buffer.snapshot()
    for _ in range(24):
        buffer.advance()
    old_target = buffer.processed[39].copy()
    incoming = chunk(1, start_step)
    assert buffer.merge(incoming, prefix_horizon=25) == 24
    np.testing.assert_array_equal(
        buffer.last_splice.overlap_delta, incoming.processed_actions[24] - old_target
    )
    np.testing.assert_array_equal(buffer.advance(), incoming.processed_actions[24])


@pytest.mark.parametrize(
    "options",
    [
        {"enabled": False},
        {"execution_horizon": 0},
        {"queue_threshold": 19},
        {"inference_delay": -1},
        {"inference_delay": 20},
        {"latency_window": 0},
        {"max_guidance_weight": float("nan")},
        {"max_guidance_weight": float("inf")},
    ],
)
def test_invalid_rtc_options(options):
    with pytest.raises(ValueError):
        InferenceTimeRTCConfig(**options)


def test_nested_linux_cli_and_chunk_constraints():
    cfg = draccus.parse(
        RTCClientConfig,
        args=[
            "--robot.type=bi_piper_follower",
            "--robot.left_arm_config.port=can3",
            "--robot.right_arm_config.port=can2",
            "--rtc.enabled=true",
            "--rtc.execution_horizon=20",
            "--rtc.prefix_attention_schedule=EXP",
            "--rtc.auto_delay=false",
            "--rtc.inference_delay=8",
            "--actions_per_chunk=50",
            "--policy_device=cuda:2",
        ],
    )
    assert cfg.robot.left_arm_config.port == "can3"
    assert cfg.policy_device == "cuda:2"
    assert cfg.rtc.prefix_attention_schedule == RTCAttentionSchedule.EXP
    assert not cfg.rtc.auto_delay and cfg.rtc.inference_delay == 8
    with pytest.raises(ValueError, match="queue_threshold"):
        cfg.rtc.validate_chunk_size(30)


class IdentityProcessor:
    def __call__(self, value):
        return value

    def reset(self):
        pass


class MutatingPostprocessor(IdentityProcessor):
    def __call__(self, value):
        return value.add_(100)


class MockPolicy:
    def __init__(self):
        self.config = SimpleNamespace(
            chunk_size=50,
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
            image_features={},
            rtc_config=None,
        )
        self.calls = []
        self.delay = 0
        self.fail = False
        self.moves = []

    def to(self, device):
        self.moves.append(device)
        return self

    def init_rtc_processor(self):
        self.rtc_processor = self.config.rtc_config

    def reset(self):
        pass

    def predict_action_chunk(self, observation, **kwargs):
        self.calls.append(kwargs)
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("model failure")
        return torch.arange(100, dtype=torch.float32).reshape(1, 50, 2)


class MockRobot:
    observation_features = {"j1": float, "j2": float}
    action_features = {"j1": float, "j2": float}

    def __init__(self):
        self.connected = False
        self.actions = []
        self.capture_delay = 0

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def get_observation(self):
        time.sleep(self.capture_delay)
        return {"j1": 0.0, "j2": 0.0}

    def send_action(self, action):
        assert self.connected
        self.actions.append((time.monotonic(), action))
        return action


@pytest.fixture
def remote():
    policy = MockPolicy()
    service = RTCPolicyServer(
        RTCServerConfig("unused", policy_device="cpu"),
        components=(policy, IdentityProcessor(), MutatingPostprocessor()),
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    stub = services_pb2_grpc.AsyncInferenceStub(channel)
    yield service, policy, stub, f"127.0.0.1:{port}"
    service.shutdown_event.set()
    channel.close()
    server.stop(0).wait()


def client(remote, **kwargs):
    robot = MockRobot()
    cfg = RTCClientConfig(robot=PiperFollowerConfig(port="unused"), server_address=remote[3], **kwargs)
    return RTCRobotClient(cfg, robot=robot)


def test_grpc_config_prefix_and_processed_actions_round_trip(remote):
    service, policy, stub, _ = remote
    robot_client = client(remote)
    try:
        robot_client.start()
        assert service.policy.config.rtc_config is not robot_client.config.rtc
        assert policy.rtc_processor.enabled
        robot_client.request_chunk()
        np.testing.assert_array_equal(robot_client.buffer.advance(), [100, 101])
        assert not robot_client.latencies  # cold startup excluded
        robot_client.request_chunk()
        prefix = policy.calls[1]["prev_chunk_left_over"]
        assert prefix.device.type == "cpu"
        np.testing.assert_array_equal(prefix[0].numpy(), [2, 3])
        assert len(robot_client.latencies) == 1
        with pytest.raises(grpc.RpcError) as error:
            stub.GetActions(services_pb2.Empty(), metadata=robot_client.metadata, timeout=2)
        assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    finally:
        robot_client.stop()
    assert not robot_client.robot.connected
    assert service.session_id is None


def test_duplicate_requests_session_ownership_and_reconnect(remote):
    first = client(remote)
    second = client(remote)
    try:
        first.start()
        with pytest.raises(grpc.RpcError) as error:
            second.start()
        assert error.value.code() == grpc.StatusCode.ALREADY_EXISTS
        first.request_chunk()
        request = RTCObservation(0, 0, {"j1": 0, "j2": 0}, None, 10)
        with pytest.raises(grpc.RpcError) as error:
            remote[2].SendObservations(
                send_bytes_in_chunks(pickle.dumps(request), services_pb2.Observation),
                metadata=first.metadata,
                timeout=2,
            )
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        first.stop()
        second.start()
        second.request_chunk()
        assert second.buffer.qsize() == 50
    finally:
        first.stop()
        second.stop()


def test_old_setup_is_rejected_without_changing_existing_config(remote):
    with pytest.raises(grpc.RpcError) as error:
        remote[2].SendPolicyInstructions(
            services_pb2.PolicySetup(data=pickle.dumps({"old": True})),
            metadata=((SESSION_HEADER, "test"),),
            timeout=2,
        )
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert remote[0].instructions is None


def test_control_continues_during_camera_capture(remote):
    robot_client = client(remote, fps=100)
    robot_client.start()
    robot_client.request_chunk()
    robot_client.robot.capture_delay = 0.12
    worker = threading.Thread(target=robot_client.request_chunk)
    control = threading.Thread(target=robot_client.control_loop)
    try:
        worker.start()
        control.start()
        worker.join(timeout=3)
        assert not worker.is_alive()
        # Many commands were issued while the observation thread was blocked.
        assert len(robot_client.robot.actions) >= 6
        assert robot_client.buffer.last_request_id == 1
        assert robot_client.buffer.snapshot()[0] > 0
    finally:
        robot_client.stop_event.set()
        control.join(timeout=2)
        robot_client.stop()


def test_worker_model_error_stops_client_and_releases_session(remote):
    robot_client = client(remote, duration_s=2)
    remote[1].fail = True
    with pytest.raises(RuntimeError, match="RTC inference stopped"):
        robot_client.run()
    assert not robot_client.robot.connected
    assert remote[0].session_id is None
    assert not robot_client.worker.is_alive()


def test_client_rejects_logged_late_splice_and_stops_worker(remote, caplog):
    robot_client = client(
        remote,
        rtc=InferenceTimeRTCConfig(
            inference_delay=22, execution_horizon=25, queue_threshold=35, auto_delay=False
        ),
    )
    try:
        robot_client.start()
        robot_client.request_chunk()
        for _ in range(15):
            robot_client.buffer.advance()

        def capture_while_29_slots_elapse():
            for _ in range(29):
                robot_client.buffer.advance()
            return {"j1": 0.0, "j2": 0.0}

        robot_client.robot.get_observation = capture_while_29_slots_elapse
        with caplog.at_level("INFO"):
            robot_client._inference_loop()
        assert robot_client.stop_event.is_set()
        assert "actual_delay=29 >= effective_horizon=25" in str(robot_client.error)
        assert robot_client.buffer.last_request_id == 0
        assert "max_abs_overlap_delta=" in caplog.text
        assert "joint=j1" in caplog.text
        assert not robot_client.robot.actions
    finally:
        robot_client.stop()


def test_control_queue_exhaustion_stops_without_automatic_resumption(remote):
    robot_client = client(remote, fps=100, duration_s=1)
    try:
        robot_client.start()
        robot_client.buffer.merge(chunk(length=2))
        with pytest.raises(RuntimeError, match="RTC action queue exhausted"):
            robot_client.control_loop()
        assert robot_client.stop_event.is_set()
        # Missed deadlines may legitimately skip a slot; no later chunk may
        # resume sending after the loop stops.
        sent_before_stop = len(robot_client.robot.actions)
        assert 1 <= sent_before_stop <= 2
        robot_client.request_chunk()  # an in-flight result cannot restart a stopped loop
        assert robot_client.buffer.last_request_id == 0
        assert len(robot_client.robot.actions) == sent_before_stop
    finally:
        robot_client.stop()


def test_bootstrap_wait_is_not_treated_as_queue_exhaustion(remote):
    robot_client = client(remote, fps=100, duration_s=0.03)
    try:
        robot_client.start()
        robot_client.control_loop()
        assert not robot_client.robot.actions
        assert not robot_client.stop_event.is_set()
    finally:
        robot_client.stop()


def test_first_chunk_arriving_after_empty_reservation_is_not_an_underrun(remote, monkeypatch):
    robot_client = client(remote, fps=100, duration_s=0.1)
    reserve = robot_client.buffer.advance

    def reserve_then_receive(*args, **kwargs):
        action = reserve(*args, **kwargs)
        if not robot_client.buffer.started:
            robot_client.buffer.merge(chunk())
        return action

    monkeypatch.setattr(robot_client.buffer, "advance", reserve_then_receive)
    try:
        robot_client.start()
        robot_client.control_loop()
        assert robot_client.robot.actions
        assert not robot_client.stop_event.is_set()
    finally:
        robot_client.stop()


def test_auto_delay_includes_recent_latency_and_can_be_fixed(remote):
    robot_client = client(remote)
    robot_client.chunk_size = 50
    robot_client.latencies.extend([0.2, 0.4])
    assert robot_client._delay_steps() == 12
    robot_client.config.rtc.auto_delay = False
    assert robot_client._delay_steps() == 10
    robot_client.channel.close()


def test_nonfinite_and_mismatched_actions_are_rejected():
    result = chunk()
    result.original_actions[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        result.validate()
    with pytest.raises(ValueError, match="matching"):
        RTCActionChunk(0, 0, np.zeros((2, 2)), np.zeros((2, 3))).validate()


def test_ordinary_server_protocol_rejected_before_robot_connect(remote):
    class OrdinaryService(services_pb2_grpc.AsyncInferenceServicer):
        def Ready(self, request, context):  # noqa: N802
            return services_pb2.Empty()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(OrdinaryService(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    robot_client = client(remote)
    robot_client.channel.close()
    robot_client.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    robot_client.stub = services_pb2_grpc.AsyncInferenceStub(robot_client.channel)
    try:
        with pytest.raises(RuntimeError, match="requires lerobot.inference_time_rtc"):
            robot_client.run()
        assert not robot_client.robot.connected
    finally:
        server.stop(0).wait()


def test_protocol_capability_is_explicit(remote):
    _, call = remote[2].Ready.with_call(services_pb2.Empty(), timeout=2)
    assert dict(call.initial_metadata())["rtc-protocol"] == PROTOCOL_VERSION


def test_real_rtc_guidance_runs_inside_remote_no_grad_path(remote):
    class FlowPolicy(MockPolicy):
        def init_rtc_processor(self):
            self.rtc_processor = RTCProcessor(self.config.rtc_config)

        def predict_action_chunk(self, observation, **kwargs):
            value = torch.ones(1, 50, 2)
            velocity = self.rtc_processor.denoise_step(
                x_t=value,
                prev_chunk_left_over=kwargs["prev_chunk_left_over"],
                inference_delay=kwargs["inference_delay"],
                execution_horizon=kwargs["execution_horizon"],
                time=0.5,
                original_denoise_step_partial=lambda x: x * 0.5,
            )
            return value - 0.1 * velocity

    remote[0].policy = FlowPolicy()
    robot_client = client(remote)
    try:
        robot_client.start()
        robot_client.request_chunk()
        first = robot_client.buffer.snapshot()[1]
        robot_client.buffer.advance()
        robot_client.request_chunk()
        guided = robot_client.buffer.snapshot()[1]
        assert not np.allclose(first[0], guided[0])
        assert np.isfinite(guided).all()
    finally:
        robot_client.stop()


def test_expired_abandoned_pending_request_does_not_block_new_session(remote):
    first = client(remote)
    second = client(remote)
    try:
        first.start()
        request = RTCObservation(0, 0, {"j1": 0, "j2": 0}, None, 10)
        remote[2].SendObservations(
            send_bytes_in_chunks(pickle.dumps(request), services_pb2.Observation),
            metadata=first.metadata,
            timeout=2,
        )
        remote[0].last_activity -= remote[0].config.session_timeout_s + 1
        second.start()
        second.request_chunk()
        assert second.buffer.qsize() == 50
    finally:
        first.stop()
        second.stop()


def test_partial_robot_connection_is_cleaned_up(remote):
    robot_client = client(remote)

    def fail_after_connect():
        robot_client.robot.connected = True
        raise RuntimeError("camera unavailable")

    robot_client.robot.connect = fail_after_connect
    with pytest.raises(RuntimeError, match="camera unavailable"):
        robot_client.run()
    assert not robot_client.robot.connected


def test_successful_run_stops_worker_and_releases_robot(remote):
    robot_client = client(remote, fps=100, duration_s=0.35)
    robot_client.run()
    assert len(robot_client.robot.actions) > 5
    assert not robot_client.robot.connected
    assert not robot_client.worker.is_alive()
    assert remote[0].session_id is None


@pytest.mark.parametrize("preload_device", [None, "cpu"])
def test_model_preload_overrides_runtime_settings_and_tokenizer(monkeypatch, preload_device):
    saved_config = SimpleNamespace(
        type="pi05",
        device="cuda:0",
        compile_model=True,
        gradient_checkpointing=True,
        rtc_config=InferenceTimeRTCConfig(),
    )
    model = torch.nn.Linear(2, 2)
    loaded = {}

    def from_pretrained(path, config):
        loaded["path"] = path
        loaded["config"] = config
        model.config = config
        return model

    def processors(config, **kwargs):
        loaded["processors"] = kwargs
        return IdentityProcessor(), MutatingPostprocessor()

    def read_config(path, **kwargs):
        loaded["config_overrides"] = kwargs
        return saved_config

    monkeypatch.setattr(server_module.PreTrainedConfig, "from_pretrained", read_config)
    monkeypatch.setattr(
        server_module, "get_policy_class", lambda name: SimpleNamespace(from_pretrained=from_pretrained)
    )
    monkeypatch.setattr(server_module, "make_pre_post_processors", processors)
    policy, _, _ = server_module.load_policy(
        RTCServerConfig("checkpoint", policy_device=preload_device, tokenizer_name_or_path="/linux/tokenizer")
    )
    assert loaded["path"] == "checkpoint"
    assert policy.weight.device.type == "cpu" and not policy.weight.requires_grad
    assert not loaded["config"].compile_model and not loaded["config"].gradient_checkpointing
    assert loaded["config"].rtc_config is None
    assert loaded["config_overrides"] == {"cli_overrides": ["--device=cpu"]}
    assert loaded["processors"]["preprocessor_overrides"]["tokenizer_processor"] == {
        "tokenizer_name": "/linux/tokenizer"
    }


@pytest.mark.parametrize("device", ["cuda:-1", "cuda:1x", "gpu:0", "", "mps"])
def test_invalid_client_device_syntax(device):
    with pytest.raises(ValueError, match="policy_device"):
        RTCClientConfig(robot=PiperFollowerConfig(port="unused"), policy_device=device)


def test_server_device_validation_has_no_silent_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert RTCPolicyServer._resolve_device("cuda:2") == "cuda:2"
    assert RTCPolicyServer._resolve_device("cuda") == "cuda:0"
    with pytest.raises(ValueError, match="unavailable"):
        RTCPolicyServer._resolve_device("cuda:3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        RTCPolicyServer._resolve_device("cuda:0")
    assert RTCPolicyServer._resolve_device("cpu") == "cpu"


def mock_gpu_moves(remote, monkeypatch):
    calls = []
    monkeypatch.setattr(remote[0], "_resolve_device", lambda device: device)
    monkeypatch.setattr(remote[0], "_clear_cuda_cache", lambda device: None)

    def processors(config, policy_config, device):
        calls.append(device)
        return IdentityProcessor(), MutatingPostprocessor()

    monkeypatch.setattr(server_module, "make_processors", processors)
    return calls


def test_client_selects_gpu_and_reconnect_can_choose_another(remote, monkeypatch):
    processors = mock_gpu_moves(remote, monkeypatch)
    first = client(remote, policy_device="cuda:2")
    second = client(remote, policy_device="cuda:1")
    try:
        first.start()
        assert first.server_policy_device == remote[0].device == "cuda:2"
        assert remote[0].policy.config.device == "cuda:2"
        assert first.robot.connected
        with pytest.raises(grpc.RpcError) as error:
            second.start()
        assert error.value.code() == grpc.StatusCode.ALREADY_EXISTS
        assert not second.robot.connected
        assert remote[0].device == "cuda:2"
        first.stop()
        second.start()
        assert second.server_policy_device == "cuda:1"
        assert remote[1].moves == ["cuda:2", "cpu", "cuda:1"]
        assert processors == ["cuda:2", "cuda:1"]
    finally:
        first.stop()
        second.stop()


def test_invalid_server_gpu_is_rejected_before_robot_connect(remote, monkeypatch):
    def invalid(device):
        raise ValueError("Server GPU is unavailable")

    monkeypatch.setattr(remote[0], "_resolve_device", invalid)
    robot_client = client(remote, policy_device="cuda:999")
    try:
        with pytest.raises(grpc.RpcError) as error:
            robot_client.start()
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert not robot_client.connection_attempted
        assert not robot_client.robot.connected
        assert remote[0].session_id is None
    finally:
        robot_client.stop()


def test_gpu_oom_restores_cpu_and_allows_new_session(remote, monkeypatch):
    mock_gpu_moves(remote, monkeypatch)
    original_to = remote[1].to

    def move(device):
        if device == "cuda:2":
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return original_to(device)

    monkeypatch.setattr(remote[1], "to", move)
    failed = client(remote, policy_device="cuda:2")
    recovered = client(remote, policy_device="cpu")
    try:
        with pytest.raises(grpc.RpcError) as error:
            failed.start()
        assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        assert not failed.connection_attempted
        assert remote[0].device == "cpu" and remote[0].session_id is None
        recovered.start()
        recovered.request_chunk()
        assert recovered.buffer.qsize() == 50
    finally:
        failed.stop()
        recovered.stop()


def test_default_device_is_decided_at_handshake(remote, monkeypatch):
    assert RTCServerConfig("unused").policy_device is None
    remote[0].config.policy_device = None
    requested = []

    def resolve(device):
        requested.append(device)
        return "cpu"

    monkeypatch.setattr(remote[0], "_resolve_device", resolve)
    robot_client = client(remote)
    try:
        robot_client.start()
        assert requested == ["cuda:0"]
    finally:
        robot_client.stop()
