"""Fresh CAN feedback and joint alignment for PiPER software teleoperation."""

import logging
import math
import struct
import time
from dataclasses import dataclass
from threading import Event, Lock, Thread

from .piper_sdk import PIPER_JOINT_ACTION_KEYS, milli_to_unit

_LEADER_JOINT_IDS = (0x155, 0x156, 0x157)
_FEEDBACK_JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)
_LEADER_GRIPPER_ID = 0x159
_FEEDBACK_GRIPPER_ID = 0x2A8
_STATUS_ID = 0x2A1
_WATCHED_IDS = {
    *_LEADER_JOINT_IDS,
    *_FEEDBACK_JOINT_IDS,
    _LEADER_GRIPPER_ID,
    _FEEDBACK_GRIPPER_ID,
    _STATUS_ID,
}
_MAX_FRAME_AGE_S = 0.15
_MAX_JOINT_FRAME_SKEW_S = 0.03

MAX_TELEOP_JOINT_STEP_DEG = 2.0
_ALIGNMENT_DEG = 3.0
_FOLLOWING_ERROR_DEG = 8.0


@dataclass(frozen=True)
class _ReceivedFrame:
    bus_time: float
    received_at: float
    data: bytes


class PiperTeleopFeedback:
    """Observe the pinned SDK's receive callback without opening another CAN socket.

    The SDK's aggregate joint getter has one timestamp for three independent CAN
    frames. Check each pair separately, so one live pair can't hide two stale pairs.
    """

    def __init__(self, arm):
        self._bus = arm.GetCanBus()
        self._sdk_callback = self._bus.callback_function
        self._frames: dict[int, _ReceivedFrame] = {}
        self._lock = Lock()
        self._bus.callback_function = self._receive

    def close(self):
        self._bus.callback_function = self._sdk_callback

    def _receive(self, frame):
        self._sdk_callback(frame)
        if (
            frame.arbitration_id in _WATCHED_IDS
            and frame.is_rx
            and not (frame.is_extended_id or frame.is_remote_frame or frame.is_error_frame)
            and len(frame.data) == 8
        ):
            packet = _ReceivedFrame(frame.timestamp, time.monotonic(), bytes(frame.data))
            with self._lock:
                self._frames[frame.arbitration_id] = packet

    def _recent(self, ids, since):
        with self._lock:
            frames = [self._frames.get(can_id) for can_id in ids]
        now_bus, now = time.time(), time.monotonic()
        fresh = [frame for frame in frames if self._is_recent(frame, since, now_bus, now)]
        return fresh if len(fresh) == len(ids) else None

    @staticmethod
    def _is_recent(frame, since, now_bus, now):
        return (
            frame is not None
            and now - frame.received_at <= _MAX_FRAME_AGE_S
            and max(since, now_bus - _MAX_FRAME_AGE_S) < frame.bus_time <= now_bus
        )

    def leader_frame_status(self, *, since):
        """Explain why a complete native-leader snapshot is unavailable."""
        with self._lock:
            frames = tuple(self._frames.get(can_id) for can_id in _LEADER_JOINT_IDS)
        now_bus, now = time.time(), time.monotonic()
        return " ".join(
            f"0x{can_id:03X}="
            + (
                "missing"
                if frame is None
                else f"{'fresh' if self._is_recent(frame, since, now_bus, now) else 'stale'} "
                f"({(now_bus - frame.bus_time) * 1000:.1f} ms)"
            )
            for can_id, frame in zip(_LEADER_JOINT_IDS, frames, strict=True)
        )

    def arm_status_detail(self, *, since):
        """Report the most recent status even when it fails the readiness check."""
        with self._lock:
            frame = self._frames.get(_STATUS_ID)
        if frame is None:
            return "no 0x2A1 status frame received"
        now_bus, now = time.time(), time.monotonic()
        state = "fresh" if self._is_recent(frame, since, now_bus, now) else "stale"
        return (
            f"0x2A1 {state} ({(now_bus - frame.bus_time) * 1000:.1f} ms), "
            f"ctrl=0x{frame.data[0]:02X}, arm=0x{frame.data[1]:02X}, "
            f"move=0x{frame.data[2]:02X}, teach=0x{frame.data[3]:02X}"
        )

    def joint_positions(self, *, leader=False, since=0.0):
        frames = self._recent(_LEADER_JOINT_IDS if leader else _FEEDBACK_JOINT_IDS, since)
        if frames is None:
            return None
        stamps = [frame.bus_time for frame in frames]
        if max(stamps) - min(stamps) > _MAX_JOINT_FRAME_SKEW_S:
            return None
        angles = [raw for frame in frames for raw in struct.unpack(">ii", frame.data)]
        if any(abs(raw) > 360_000 for raw in angles):
            return None
        return dict(zip(PIPER_JOINT_ACTION_KEYS, map(milli_to_unit, angles), strict=True))

    def leader_action(self, *, since, sync_gripper):
        joints = self.joint_positions(leader=True, since=since)
        if joints is None:
            return None
        if sync_gripper:
            width = self.gripper_width(leader=True, since=since)
            if width is not None:
                joints["gripper.pos"] = width
        return joints

    def gripper_width(self, *, leader=False, since=0.0):
        frames = self._recent((_LEADER_GRIPPER_ID if leader else _FEEDBACK_GRIPPER_ID,), since)
        if frames is None:
            return None
        data = frames[0].data
        # This driver uses the gripper width protocol. Angle commands must
        # never be interpreted as millimetres on the follower.
        if leader and data[6] not in (0, 1, 2, 3):
            return None
        width = abs(struct.unpack_from(">i", data)[0])
        return milli_to_unit(width) if width <= 150_000 else None

    def ctrl_mode(self, *, since=0.0):
        frames = self._recent((_STATUS_ID,), since)
        # A controller in a fault state is not a valid source for handoff.
        return frames[0].data[0] if frames is not None and frames[0].data[1] == 0 else None


def start_piper_teleop(teleop, robot) -> None:
    """Start native leader feedback and align the followers before teleoperation."""
    teleop.connect(for_policy=True, preserve_leader_mode=True)
    teleop.set_manual_control(True)

    read_action = getattr(teleop, "get_takeover_action_if_ready", None)
    if read_action is None:
        read_action = teleop.get_action_if_ready
        pending = {"leader": set(PIPER_JOINT_ACTION_KEYS)}
    else:
        pending = {side: {f"{side}_{key}" for key in PIPER_JOINT_ACTION_KEYS} for side in ("left", "right")}

    # A resting leader can pause its CAN broadcasts. Capture each side's
    # starting pose while fresh, then hold it fixed throughout alignment.
    targets = {}
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        action = read_action() or {}
        for side, keys in pending.items():
            if keys <= action.keys() and all(math.isfinite(action[key]) for key in keys):
                targets[side] = {key: action[key] for key in keys}
        if targets.keys() == pending.keys():
            break
        time.sleep(0.02)
    else:
        missing = ", ".join(pending.keys() - targets.keys())
        raise RuntimeError(
            "PiPER teleoperation did not receive a complete fresh joint snapshot "
            f"from {missing}. The followers were not connected."
        )

    logging.info("Aligning PiPER followers to the leaders. Keep the leaders stationary during alignment.")
    robot.set_teleop_joint_feedback()
    robot.connect()
    _align_piper_followers(robot, read_action, targets)


def _align_piper_followers(robot, read_leader, targets) -> None:
    """Send one complete pose per follower and verify measured arrival."""
    tolerance_deg = 1.0
    period_s = 0.02
    all_targets = {key: value for target in targets.values() for key, value in target.items()}

    def read_current_pose():
        leader = read_leader() or {}
        if any(
            not math.isfinite(leader[key]) or abs(leader[key] - target) > tolerance_deg
            for key, target in all_targets.items()
            if key in leader
        ):
            raise RuntimeError("PiPER follower alignment stopped because a leader moved during startup.")
        pose = robot.get_teleop_joint_feedback()
        if (
            not pose
            or not all_targets.keys() <= pose.keys()
            or any(not math.isfinite(pose[key]) for key in all_targets)
        ):
            return None
        return pose

    deadline = time.monotonic() + 1.5
    while read_current_pose() is None:
        if time.monotonic() >= deadline:
            raise RuntimeError("PiPER follower alignment needs live joint feedback from every follower.")
        time.sleep(period_s)

    for side, target in targets.items():
        pose = read_current_pose()
        if pose is None:
            raise RuntimeError(f"PiPER {side} follower lost live joint feedback before alignment.")
        gap = max(abs(pose[key] - goal) for key, goal in target.items())
        moving = gap > tolerance_deg
        try:
            if moving:
                robot.send_teleop_alignment_target(target)
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                pose = read_current_pose()
                if pose is None:
                    raise RuntimeError(f"PiPER {side} follower lost live joint feedback during alignment.")
                if all(abs(pose[key] - goal) <= tolerance_deg for key, goal in target.items()):
                    logging.info("PiPER %s follower aligned to leader within %.1f°", side, tolerance_deg)
                    break
                time.sleep(period_s)
            else:
                raise RuntimeError(
                    f"PiPER {side} follower did not reach the leader pose during startup alignment."
                )
        except BaseException:
            if moving:
                try:
                    # Replace the outstanding goal only at the measured pose.
                    pose = robot.get_teleop_joint_feedback()
                    if pose and target.keys() <= pose.keys():
                        robot.send_teleop_alignment_target({key: pose[key] for key in target})
                    else:
                        logging.warning("Cannot verify a position hold for the PiPER %s follower", side)
                except Exception:
                    logging.exception("Failed to hold the PiPER %s follower during aborted alignment", side)
            raise

    final_pose = read_current_pose()
    if final_pose is None or any(
        abs(final_pose[key] - value) > tolerance_deg for key, value in all_targets.items()
    ):
        raise RuntimeError(
            "PiPER follower alignment could not verify that all followers stayed at the leader poses."
        )


class PiperTeleopHandoff:
    """Gate follower dispatch on alignment and keep joint commands near live feedback."""

    def __init__(self, read_joint_feedback):
        self._read_joint_feedback = read_joint_feedback
        self.reset()

    def reset(self):
        self._last_joints = None
        self._blocked_reason = None

    def _wait(self, reason, detail=None):
        if reason != self._blocked_reason:
            logging.warning("PiPER teleop holding: %s", detail or reason)
        self._last_joints = None
        self._blocked_reason = reason

    def prepare(self, action):
        if action is None:
            return self._wait("waiting for fresh leader CAN frames on every arm")

        pose = self._read_joint_feedback()
        if not pose or any(
            not math.isfinite(actual) or key not in action or not math.isfinite(action[key])
            for key, actual in pose.items()
        ):
            return self._wait("waiting for complete joint feedback and targets")

        previous = self._last_joints
        bound = _ALIGNMENT_DEG if previous is None else _FOLLOWING_ERROR_DEG
        farthest = max(pose, key=lambda key: abs(action[key] - pose[key]))
        error = abs(action[farthest] - pose[farthest])
        if error > bound:
            return self._wait(
                "joint alignment",
                f"align leader to follower; {farthest} differs by {error:.1f} degrees (limit {bound:.1f})",
            )

        limited = dict(action)
        for key, actual in pose.items():
            last = actual if previous is None else previous[key]
            if previous is not None and abs(action[key] - last) > _FOLLOWING_ERROR_DEG:
                return self._wait(f"{key} jumped since the last teleop command; realign to resume")
            lo = max(actual, last) - MAX_TELEOP_JOINT_STEP_DEG
            hi = min(actual, last) + MAX_TELEOP_JOINT_STEP_DEG
            if lo > hi:
                return self._wait(f"{key} moved away from the last teleop command; realign to resume")
            limited[key] = min(max(action[key], lo), hi)

        if previous is None:
            logging.info("PiPER teleop following: leader frames are fresh and all joints are aligned")
        self._blocked_reason = None
        self._last_joints = {key: limited[key] for key in pose}
        return limited


class PiperDirectFollow:
    """Forward native leader frames independently of camera and recording work."""

    def __init__(self, teleop, robot, events):
        self._read_action = getattr(teleop, "get_takeover_action_if_ready", None)
        if self._read_action is None:
            self._read_action = teleop.get_action_if_ready
            prefixes = ("",)
        else:
            prefixes = ("left_", "right_")
        self._joint_keys = {
            prefix: frozenset(f"{prefix}{key}" for key in PIPER_JOINT_ACTION_KEYS) for prefix in prefixes
        }
        self._send_action = robot.send_action
        self._events = events
        self._stop = Event()
        self._lock = Lock()
        self._last_action: dict[str, float] = {}
        self._error: BaseException | None = None
        self._thread = Thread(target=self._run, name="piper-direct-follow", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        if exc_type is None:
            self.last_action()

    def last_action(self) -> dict[str, float]:
        with self._lock:
            if self._error is not None:
                raise self._error
            return self._last_action.copy()

    def _stopping(self) -> bool:
        return (
            self._stop.is_set()
            or self._events.get("exit_early", False)
            or self._events.get("stop_recording", False)
        )

    def _run(self) -> None:
        sent_sources: dict[str, dict[str, float]] = {}
        try:
            while not self._stopping():
                source = self._read_action() or {}
                changed = {}
                action = {}
                for prefix, keys in self._joint_keys.items():
                    if not keys <= source.keys():
                        continue
                    side = {key: source[key] for key in keys}
                    gripper = f"{prefix}gripper.pos"
                    if gripper in source:
                        side[gripper] = source[gripper]
                    if side != sent_sources.get(prefix) and all(map(math.isfinite, side.values())):
                        changed[prefix] = side
                        action.update(side)

                if not action:
                    self._stop.wait(0.002)
                    continue
                if self._stopping():
                    break
                applied = self._send_action(action)
                if applied is None:
                    applied = action
                if any(not self._joint_keys[prefix] <= applied.keys() for prefix in changed):
                    raise RuntimeError("PiPER direct follow did not apply a complete joint group.")
                if not sent_sources:
                    logging.info("PiPER direct follow active: dispatching fresh CAN joint targets")
                sent_sources.update(changed)
                with self._lock:
                    self._last_action.update(applied)
        except BaseException as exc:
            with self._lock:
                self._error = exc
            self._stop.set()
