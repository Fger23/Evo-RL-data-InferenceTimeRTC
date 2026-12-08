"""Keep normalized prefixes aligned with the client's command timeline."""

from dataclasses import dataclass
from threading import Lock

import numpy as np

from .protocol import RTCActionChunk


@dataclass(frozen=True)
class RTCSpliceDiagnostics:
    request_id: int
    actual_delay: int
    old_remaining: int
    effective_horizon: int | None
    overlap_delta: np.ndarray | None


class RTCActionBuffer:
    def __init__(self):
        self.lock = Lock()
        self.step = 0
        self.started = False
        self.origin = 0
        self.last_request_id = -1
        self.original: np.ndarray | None = None
        self.processed: np.ndarray | None = None
        self.last_splice: RTCSpliceDiagnostics | None = None

    def _remaining(self) -> int:
        if self.original is None:
            return 0
        return max(0, len(self.original) - (self.step - self.origin))

    def qsize(self) -> int:
        with self.lock:
            return self._remaining()

    def snapshot(self) -> tuple[int, np.ndarray | None, bool]:
        """Atomically copy the unconsumed model-space prefix and its timeline origin."""
        with self.lock:
            prefix = None
            if self._remaining():
                prefix = self.original[self.step - self.origin :].copy()
            return self.step, prefix, self.started

    def merge(self, chunk: RTCActionChunk, *, prefix_horizon: int | None = None) -> int | None:
        """Replace future actions; drop slots elapsed since this request was captured.

        The first chunk starts the timeline on arrival, so model warmup cannot
        expire the entire bootstrap chunk. Subsequent delays include empty slots.
        """
        chunk.validate()
        if prefix_horizon is not None and prefix_horizon < 0:
            raise ValueError("prefix_horizon must be non-negative")
        with self.lock:
            if chunk.request_id <= self.last_request_id:
                return None
            if chunk.start_step > self.step:
                raise ValueError("Action chunk starts in the future")
            delay = self.step - chunk.start_step if self.started else 0
            if delay >= len(chunk.original_actions):
                raise RuntimeError(
                    "Entire RTC chunk expired before arrival; reduce fps or model/network latency"
                )
            remaining = self._remaining()
            delta = None
            if self.started and remaining and self.processed is not None:
                # Compare the old and proposed targets for the same command slot.
                # This is not a measured joint motion or a velocity bound.
                delta = chunk.processed_actions[delay].astype(np.float64) - self.processed[
                    self.step - self.origin
                ].astype(np.float64)
            self.last_splice = RTCSpliceDiagnostics(chunk.request_id, delay, remaining, prefix_horizon, delta)
            if self.started and prefix_horizon is not None and delay >= prefix_horizon:
                raise RuntimeError(
                    f"RTC prefix continuity lost: actual_delay={delay} >= "
                    f"effective_horizon={prefix_horizon}; refusing to replace future actions"
                )
            self.original = chunk.original_actions[delay:].copy()
            self.processed = chunk.processed_actions[delay:].copy()
            self.origin = self.step
            self.last_request_id = chunk.request_id
            self.started = True
            return delay

    def advance(self, skipped_steps: int = 0, *, require_continuity: bool = False) -> np.ndarray | None:
        """Reserve one command slot; missed deadlines never cause catch-up bursts."""
        if skipped_steps < 0:
            raise ValueError("skipped_steps must be non-negative")
        with self.lock:
            if not self.started:
                return None
            self.step += skipped_steps
            index = self.step - self.origin
            self.step += 1
            if self.processed is None or index >= len(self.processed):
                if require_continuity:
                    raise RuntimeError(
                        "RTC action queue exhausted; stopping instead of automatically resuming motion. "
                        "This does not disable motors or replace the hardware emergency stop."
                    )
                return None
            return self.processed[index].copy()
