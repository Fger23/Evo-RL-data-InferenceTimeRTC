"""Run robot commands independently from RTC observation capture and RPCs."""

import logging
import math
import pickle  # nosec: trusted-network transport, same as async_inference
import threading
import time
import uuid
from collections import deque

import draccus
import grpc
import numpy as np

from lerobot.async_inference.helpers import map_robot_keys_to_lerobot_features
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.robots import (  # noqa: F401
    bi_piper_follower,
    bi_so_follower,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    piper_follower,
    so_follower,
)
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks

from .action_buffer import RTCActionBuffer
from .configs import RTCClientConfig
from .logging_utils import configure_logging
from .protocol import PROTOCOL_VERSION, SESSION_HEADER, RTCActionChunk, RTCObservation, SessionInstructions

logger = logging.getLogger(__name__)


class RTCRobotClient:
    def __init__(self, config: RTCClientConfig, *, robot=None):
        self.config = config
        self.robot = robot if robot is not None else make_robot_from_config(config.robot)
        self.buffer = RTCActionBuffer()
        self.stop_event = threading.Event()
        self.refill_event = threading.Event()
        self.refill_event.set()
        self.worker = None
        self.error = None
        self.connected = False
        self.connection_attempted = False
        self.session_started = False
        self.request_id = 0
        self.latencies = deque(maxlen=config.rtc.latency_window)
        self.metadata = ((SESSION_HEADER, uuid.uuid4().hex),)
        self.channel = grpc.insecure_channel(
            config.server_address, options=grpc_channel_options(enable_retries=False)
        )
        self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)

    def start(self):
        grpc.channel_ready_future(self.channel).result(timeout=self.config.connect_timeout_s)
        _, call = self.stub.Ready.with_call(services_pb2.Empty(), timeout=self.config.connect_timeout_s)
        if dict(call.initial_metadata()).get("rtc-protocol") != PROTOCOL_VERSION:
            raise RuntimeError(
                "This client requires lerobot.inference_time_rtc.policy_server on a separate port"
            )
        available = int(dict(call.initial_metadata())["rtc-chunk-size"])
        requested = available if self.config.actions_per_chunk is None else self.config.actions_per_chunk
        if requested > available:
            raise ValueError(f"actions_per_chunk ({requested}) exceeds model chunk_size ({available})")
        self.config.rtc.validate_chunk_size(requested)
        # Robot feature metadata is available from its configuration before
        # connecting. Prepare the server GPU before activating hardware.
        instructions = SessionInstructions(
            lerobot_features=map_robot_keys_to_lerobot_features(self.robot),
            action_names=tuple(self.robot.action_features),
            fps=self.config.fps,
            rtc=self.config.rtc,
            actions_per_chunk=self.config.actions_per_chunk,
            policy_device=self.config.policy_device,
        )
        _, call = self.stub.SendPolicyInstructions.with_call(
            services_pb2.PolicySetup(data=pickle.dumps(instructions, protocol=pickle.HIGHEST_PROTOCOL)),
            metadata=self.metadata,
            timeout=self.config.rpc_timeout_s,
        )
        self.session_started = True
        server_metadata = dict(call.initial_metadata())
        self.chunk_size = int(server_metadata["rtc-chunk-size"])
        self.server_policy_device = server_metadata["rtc-policy-device"]
        if self.config.policy_device and self.server_policy_device != self.config.policy_device:
            raise RuntimeError("Server did not honor the client-selected policy_device")
        self.config.rtc.validate_chunk_size(self.chunk_size)
        if not self.connected:
            self.connection_attempted = True
            self.robot.connect()
            self.connected = True
        logger.info(
            "RTC connected: server_address=%s server_policy_device=%s chunk=%s fps=%s rtc=%s",
            self.config.server_address,
            self.server_policy_device,
            self.chunk_size,
            self.config.fps,
            self.config.rtc,
        )

    def _delay_steps(self) -> int:
        delay = self.config.rtc.inference_delay
        if self.config.rtc.auto_delay and self.latencies:
            delay = math.ceil(float(np.quantile(self.latencies, 0.95)) * self.config.fps)
        if delay >= self.chunk_size:
            raise RuntimeError("End-to-end RTC latency exceeds the chunk duration; reduce fps or latency")
        return delay

    def request_chunk(self):
        # Capture the origin before acquisition, so the measured latency includes
        # camera reads, image serialization, both RPCs and client deserialization.
        start_step, prefix, started = self.buffer.snapshot()
        begin = time.monotonic()
        observation = self.robot.get_observation()
        observation = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in observation.items()}
        observation["task"] = self.config.task
        delay = self._delay_steps()
        request = RTCObservation(self.request_id, start_step, observation, prefix, delay)
        self.request_id += 1
        self.stub.SendObservations(
            send_bytes_in_chunks(
                pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL), services_pb2.Observation
            ),
            metadata=self.metadata,
            timeout=self.config.rpc_timeout_s,
        )
        response = self.stub.GetActions(
            services_pb2.Empty(), metadata=self.metadata, timeout=self.config.rpc_timeout_s
        )
        result = pickle.loads(response.data)  # nosec
        if not isinstance(result, RTCActionChunk):
            raise ValueError("Server returned an incompatible RTC action payload")
        if result.request_id != request.request_id or result.start_step != start_step:
            raise ValueError("Server returned a mismatched RTC request ID or timeline origin")
        result.validate(len(self.robot.action_features))
        if len(result.original_actions) != self.chunk_size:
            raise ValueError("Server returned an unexpected RTC chunk size")
        elapsed = time.monotonic() - begin
        if self.stop_event.is_set():
            return
        prefix_steps = 0 if prefix is None else len(prefix)
        effective_horizon = min(prefix_steps, self.config.rtc.execution_horizon) if started else None
        try:
            real_delay = self.buffer.merge(result, prefix_horizon=effective_horizon)
        except RuntimeError:
            self._log_splice()
            raise
        self._log_splice()
        # First-call model warmup is not representative of steady-state latency.
        if started:
            self.latencies.append(elapsed)
        logger.info(
            "RTC request=%s latency=%.3fs estimated_delay=%s actual_delay=%s queue=%s",
            result.request_id,
            elapsed,
            delay,
            real_delay,
            self.buffer.qsize(),
        )
        logger.info(
            "RTC prefix request=%s prefix_steps=%s configured_horizon=%s effective_horizon=%s server_device=%s",
            result.request_id,
            prefix_steps,
            self.config.rtc.execution_horizon,
            min(prefix_steps, self.config.rtc.execution_horizon),
            self.server_policy_device,
        )
        if started and math.ceil(elapsed * self.config.fps) >= self.config.rtc.execution_horizon:
            logger.warning(
                "RTC measured latency reaches execution_horizon; review timing offline before further motion"
            )

    def _log_splice(self):
        splice = self.buffer.last_splice
        if splice is None:
            return
        delta = splice.overlap_delta
        index = int(np.argmax(np.abs(delta))) if delta is not None else None
        logger.info(
            "RTC splice request=%s actual_delay=%s effective_horizon=%s old_remaining=%s "
            "max_abs_overlap_delta=%s joint=%s signed_delta=%s (robot command units; same future slot)",
            splice.request_id,
            splice.actual_delay,
            splice.effective_horizon,
            splice.old_remaining,
            None if index is None else float(abs(delta[index])),
            None if index is None else tuple(self.robot.action_features)[index],
            None if index is None else float(delta[index]),
        )

    def _inference_loop(self):
        try:
            while not self.stop_event.is_set():
                self.refill_event.wait(timeout=0.1)
                self.refill_event.clear()
                if self.stop_event.is_set():
                    break
                if self.buffer.qsize() <= self.config.rtc.queue_threshold:
                    self.request_chunk()
                    if self.buffer.qsize() <= self.config.rtc.queue_threshold:
                        self.refill_event.set()
        except Exception as exc:
            if not self.stop_event.is_set():
                self.error = exc
                logger.exception("RTC inference worker failed; stopping command loop")
                self.stop_event.set()

    def control_loop(self):
        interval = 1.0 / self.config.fps
        deadline = time.monotonic()
        started_at = deadline
        while not self.stop_event.is_set():
            if self.config.duration_s is not None and time.monotonic() - started_at >= self.config.duration_s:
                break
            if self.stop_event.wait(max(0, deadline - time.monotonic())):
                break
            now = time.monotonic()
            skipped = max(0, math.floor((now - deadline) / interval))
            try:
                # Test exhaustion under the same lock as command reservation.
                # A first result arriving after an empty reservation is bootstrap,
                # not a loss of continuity.
                action = self.buffer.advance(skipped_steps=skipped, require_continuity=True)
            except RuntimeError:
                self.stop_event.set()
                raise
            if action is not None:
                command = {
                    name: float(value) for name, value in zip(self.robot.action_features, action, strict=True)
                }
                self.robot.send_action(command)
            if self.buffer.qsize() <= self.config.rtc.queue_threshold:
                self.refill_event.set()
            deadline += (skipped + 1) * interval

    def stop(self):
        self.stop_event.set()
        self.refill_event.set()
        if self.session_started:
            try:
                self.stub.Ready(
                    services_pb2.Empty(), metadata=(*self.metadata, ("rtc-command", "close")), timeout=2
                )
            except grpc.RpcError:
                logger.debug("RTC session release failed", exc_info=True)
            self.session_started = False
        self.channel.close()  # Cancel outstanding RPCs before joining the worker.
        if self.worker is not None:
            self.worker.join(timeout=5)
            if self.worker.is_alive():
                logger.error(
                    "Observation worker has not exited; disconnecting robot to interrupt camera reads"
                )
        if self.connection_attempted:
            try:
                self.robot.disconnect()
            except Exception:
                logger.exception("Robot disconnection failed")
            finally:
                self.connected = False
                self.connection_attempted = False

    def run(self):
        try:
            self.start()
            self.worker = threading.Thread(target=self._inference_loop, name="rtc-inference", daemon=True)
            self.worker.start()
            self.control_loop()
        except KeyboardInterrupt:
            logger.info("Stopping RTC client")
        finally:
            self.stop()
        if self.error is not None:
            raise RuntimeError("RTC inference stopped; see the worker error above") from self.error


@draccus.wrap()
def main(config: RTCClientConfig):
    configure_logging("client", config.log_file)
    try:
        RTCRobotClient(config).run()
    except Exception:
        logger.exception("RTC client stopped with an error")
        raise


if __name__ == "__main__":
    main()
