"""Select RLT near a measured PiPER link6 pose, using existing follower feedback."""

import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .configs import RTCRLTConfig


_URDFS = {
    "piper": "piper_description/urdf/piper_no_gripper_description.urdf",
    "piper_x": "piper_x_description/urdf/piper_x_description_no_gripper.urdf",
}


def _joint_keys(arm: str) -> tuple[str, ...]:
    prefix = "" if arm == "single" else f"{arm}_"
    return tuple(f"{prefix}joint_{i}.pos" for i in range(1, 7))


def _finite_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _joint_angles(values, name: str) -> np.ndarray:
    if not isinstance(values, (list, tuple)) or len(values) != 6 or not all(map(_finite_number, values)):
        raise ValueError(f"{name} must contain six finite joint angles in degrees")
    # The follower SDK wrapper substitutes zero when feedback is unavailable.
    if not any(values):
        raise ValueError(f"{name} cannot be all zeros")
    return np.deg2rad(np.asarray(values, dtype=np.float64))


def validate_pose_config(config: "RTCRLTConfig") -> None:
    """Check the pose settings without requiring a robot or Pinocchio on the server."""
    if config.pose_arm not in ("single", "left", "right"):
        raise ValueError("rlt.pose_arm must be single, left or right")
    if not isinstance(config.pose_model, str) or config.pose_model not in _URDFS:
        raise ValueError("rlt.pose_model must be piper or piper_x")
    _joint_angles(config.pose_target_deg, "rlt.pose_target_deg")
    if type(config.pose_confirm_frames) is not int or config.pose_confirm_frames < 1:
        raise ValueError("rlt.pose_confirm_frames must be a positive integer")
    for unit in ("mm", "deg"):
        for boundary in ("enter", "exit"):
            name = f"pose_{boundary}_{unit}"
            value = getattr(config, name)
            if not _finite_number(value) or value <= 0:
                raise ValueError(f"rlt.{name} must be positive and finite")
            if unit == "deg" and value > 180:
                raise ValueError(f"rlt.{name} must be <= 180 degrees")
        if getattr(config, f"pose_exit_{unit}") <= getattr(config, f"pose_enter_{unit}"):
            raise ValueError(f"rlt.pose_exit_{unit} must be greater than rlt.pose_enter_{unit}")


class PoseGate:
    """Stateful hysteresis in the selected arm's base frame. Call once per fresh observation."""

    def __init__(self, config: "RTCRLTConfig"):
        validate_pose_config(config)
        try:
            import pinocchio as pin
        except ImportError as exc:
            raise ImportError("RLT pose mode requires Pinocchio (pin 3.x) on the robot client") from exc

        self._config = config
        self._pin = pin
        self._keys = _joint_keys(config.pose_arm)
        urdf = Path(__file__).resolve().parents[1] / "assets" / _URDFS[config.pose_model]
        self._model = pin.buildModelFromUrdf(str(urdf))
        if self._model.nq != 6 or list(self._model.names)[1:] != [f"joint{i}" for i in range(1, 7)]:
            raise ValueError(f"Unexpected PiPER joint order in {urdf}")
        self._data = self._model.createData()
        self._frame = self._model.getFrameId("link6")
        if self._frame >= self._model.nframes:
            raise ValueError(f"Missing link6 frame in {urdf}")
        # Pinocchio reuses its Data buffers. Keep an independent copy of the target.
        self._target = self._pose(_joint_angles(config.pose_target_deg, "rlt.pose_target_deg")).copy()
        self.reset()

    def reset(self) -> None:
        self.active = False
        self._consecutive = 0
        self.distance_mm = math.inf
        self.angle_deg = math.inf

    def _pose(self, q_rad: np.ndarray):
        self._pin.framesForwardKinematics(self._model, self._data, q_rad)
        return self._data.oMf[self._frame]

    def update(self, observation: Mapping[str, object]) -> bool:
        """Require consecutive in-range observations for entry, but exit on the first violation."""
        try:
            if not isinstance(observation, Mapping):
                raise ValueError("RLT pose feedback must be an observation mapping")
            for key in self._keys:
                if key not in observation:
                    raise ValueError(f"Missing RLT pose feedback: {key}")
            actual = self._pose(_joint_angles([observation[k] for k in self._keys], "RLT pose feedback"))
            self.distance_mm = 1000.0 * float(np.linalg.norm(actual.translation - self._target.translation))
            relative = self._target.rotation.T @ actual.rotation
            self.angle_deg = math.degrees(float(np.linalg.norm(self._pin.log3(relative))))
            if not (math.isfinite(self.distance_mm) and math.isfinite(self.angle_deg)):
                raise ValueError("Non-finite RLT pose error")
        except ValueError:
            self.reset()
            raise

        cfg = self._config
        if self.active:
            if self.distance_mm > cfg.pose_exit_mm or self.angle_deg > cfg.pose_exit_deg:
                self.active = False
                self._consecutive = 0
        elif self.distance_mm <= cfg.pose_enter_mm and self.angle_deg <= cfg.pose_enter_deg:
            self._consecutive += 1
            self.active = self._consecutive >= cfg.pose_confirm_frames
        else:
            self._consecutive = 0
        return self.active


def make_pose_gate(config: "RTCRLTConfig", robot) -> PoseGate | None:
    """Reject a mismatched robot or observation schema before running the controller."""
    if not config.enabled or config.mode != "pose":
        return None

    name = getattr(robot, "name", None)
    if name in ("piper_follower", "piperx_follower", "bi_piper_follower", "bi_piperx_follower"):
        model = "piper_x" if "piperx" in name else "piper"
        if model != config.pose_model:
            raise ValueError(f"{name} requires rlt.pose_model={model}")
        allowed = ("left", "right") if name.startswith("bi_") else ("single",)
        if config.pose_arm not in allowed:
            raise ValueError(f"{name} requires rlt.pose_arm in {allowed}")

    if hasattr(robot, "observation_features"):
        features = robot.observation_features
        for key in _joint_keys(config.pose_arm):
            if not isinstance(features, Mapping) or key not in features:
                raise ValueError(f"Missing RLT pose joint in robot.observation_features: {key}")
    return PoseGate(config)
