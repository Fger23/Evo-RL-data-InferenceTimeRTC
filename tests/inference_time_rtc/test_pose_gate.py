"""Offline tests for the PiPER pose gate using real URDFs and joint feedback in degrees."""

import importlib.util
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.inference_time_rtc.configs import RTCRLTConfig
from lerobot.inference_time_rtc.pose_gate import PoseGate, make_pose_gate, validate_pose_config

requires_fk = pytest.mark.skipif(importlib.util.find_spec("pinocchio") is None, reason="Client FK needs pin")
TARGET = [10.0, 45.0, -50.0, 30.0, -15.0, 12.0]


def config(**overrides):
    options = dict(
        enabled=True,
        checkpoint="dummy",
        mode="pose",
        pose_model="piper",
        pose_target_deg=TARGET.copy(),
        pose_enter_mm=1.0,
        pose_exit_mm=4.0,
        pose_enter_deg=5.0,
        pose_exit_deg=9.0,
    )
    return RTCRLTConfig(**{**options, **overrides})


def feedback(prefix="", *, joint5_delta=0.0, joint6_delta=0.0):
    angles = TARGET.copy()
    angles[4] += joint5_delta
    angles[5] += joint6_delta
    return {f"{prefix}joint_{i}.pos": q for i, q in enumerate(angles, start=1)}


def test_config_validation_needs_no_pinocchio(monkeypatch):
    monkeypatch.setitem(sys.modules, "pinocchio", None)
    cfg = config()
    validate_pose_config(cfg)
    with pytest.raises(ImportError, match="Pinocchio"):
        PoseGate(cfg)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pose_arm", "both"),
        ("pose_model", None),
        ("pose_model", "piperx"),
        ("pose_target_deg", None),
        ("pose_target_deg", [1] * 5),
        ("pose_target_deg", [1] * 7),
        ("pose_target_deg", [0] * 6),
        ("pose_target_deg", [math.nan] + TARGET[1:]),
        ("pose_target_deg", [True] + TARGET[1:]),
        ("pose_enter_mm", None),
        ("pose_enter_mm", 0),
        ("pose_enter_mm", math.nan),
        ("pose_exit_mm", None),
        ("pose_exit_mm", 1.0),
        ("pose_exit_mm", math.inf),
        ("pose_enter_deg", None),
        ("pose_enter_deg", -1),
        ("pose_enter_deg", 181),
        ("pose_exit_deg", None),
        ("pose_exit_deg", 4),
        ("pose_exit_deg", 181),
        ("pose_confirm_frames", True),
        ("pose_confirm_frames", 1.5),
        ("pose_confirm_frames", 0),
    ],
)
def test_bad_config(field, value):
    with pytest.raises(ValueError, match=field):
        config(**{field: value})


@pytest.mark.parametrize("model,radius_mm", [("piper", math.hypot(0.088259, 91)), ("piper_x", 35.0)])
@requires_fk
def test_link6_fk_matches_urdf_wrist_geometry(model, radius_mm):
    gate = PoseGate(config(pose_model=model, pose_confirm_frames=1))
    assert gate.update(feedback()) is True
    assert gate.distance_mm == pytest.approx(0)
    assert gate.angle_deg == pytest.approx(0)
    # Joint 5 sweeps the link6 origin on a circle. This tests units and model selection.
    gate.update(feedback(joint5_delta=5))
    assert gate.distance_mm == pytest.approx(2 * radius_mm * math.sin(math.radians(2.5)))
    assert gate.angle_deg == pytest.approx(5)
    # Joint 6 only rotates the link6 frame. A change across 180 degrees takes the short arc.
    wrapped = feedback()
    wrapped["joint_6.pos"] = -175.0 if model == "piper_x" else -100.0
    assert not gate.update(wrapped)
    assert gate.distance_mm == pytest.approx(0, abs=1e-8)
    assert gate.angle_deg == pytest.approx(173 if model == "piper_x" else 112)


@pytest.mark.parametrize("arm,other", [("left", "right"), ("right", "left")])
@requires_fk
def test_only_selected_arm_counts(arm, other):
    gate = PoseGate(config(pose_arm=arm, pose_confirm_frames=1))
    bad = feedback(f"{other}_", joint6_delta=15)
    assert gate.update({**bad, **feedback(f"{arm}_"), f"{arm}_gripper.pos": 0.0})
    with pytest.raises(ValueError, match=f"{arm}_joint_1.pos"):
        gate.update({**bad, **feedback()})
    assert not gate.active


@requires_fk
def test_consecutive_entries_hysteresis_and_immediate_exits():
    gate = PoseGate(config())
    assert not gate.active
    near = feedback()
    # Moving joint 5 by one degree moves link6 by ~1.59 mm on the standard PiPER.
    middle = feedback(joint5_delta=1)
    assert not gate.update(near)
    assert not gate.update(middle)
    assert not gate.update(near)
    assert gate.update(near)
    assert gate.update(middle)
    assert gate.update(feedback(joint6_delta=7))
    assert not gate.update(feedback(joint6_delta=10))
    assert gate.angle_deg == pytest.approx(10)
    assert not gate.update(near)
    assert gate.update(near)
    assert not gate.update(feedback(joint5_delta=4))
    assert gate.distance_mm > 4
    assert gate.angle_deg < 5


@requires_fk
def test_reset_clears_partial_confirmation_and_active_state():
    gate = PoseGate(config(pose_confirm_frames=3))
    assert not gate.update(feedback())
    gate.reset()
    assert [gate.update(feedback()) for _ in range(3)] == [False, False, True]
    gate.reset()
    assert not gate.active
    assert not gate.update(feedback())


@pytest.mark.parametrize("value", [None, False, "2", np.nan, -np.inf, np.array([0.1])])
@requires_fk
def test_invalid_feedback_disarms_and_requires_new_confirmation(value):
    gate = PoseGate(config())
    assert not gate.update(feedback())
    assert gate.update(feedback())
    with pytest.raises(ValueError, match="feedback"):
        gate.update({**feedback(), "joint_3.pos": value})
    assert not gate.active
    assert not gate.update(feedback())
    assert gate.update(feedback())


@requires_fk
def test_unavailable_feedback_must_not_activate_even_with_wide_limits():
    gate = PoseGate(config(pose_confirm_frames=1, pose_enter_mm=999, pose_exit_mm=1000))
    for malformed in (None, {}, dict.fromkeys(feedback(), 0.0)):
        assert gate.update(feedback())
        with pytest.raises(ValueError, match="feedback"):
            gate.update(malformed)
        assert not gate.active


@pytest.mark.parametrize(
    "name,arm,model,prefix",
    [
        ("piper_follower", "single", "piper", ""),
        ("piperx_follower", "single", "piper_x", ""),
        ("bi_piper_follower", "left", "piper", "left_"),
        ("bi_piperx_follower", "right", "piper_x", "right_"),
    ],
)
@requires_fk
def test_factory_checks_robot_model_and_arm(name, arm, model, prefix):
    robot = SimpleNamespace(name=name, observation_features=dict.fromkeys(feedback(prefix), float))
    gate = make_pose_gate(config(pose_arm=arm, pose_model=model), robot)
    assert isinstance(gate, PoseGate)
    other = "piper" if model == "piper_x" else "piper_x"
    with pytest.raises(ValueError, match="pose_model"):
        make_pose_gate(config(pose_arm=arm, pose_model=other), robot)
    with pytest.raises(ValueError, match="pose_arm"):
        make_pose_gate(config(pose_arm="right" if arm == "single" else "single", pose_model=model), robot)


def test_factory_checks_all_six_features_before_loading_fk(monkeypatch):
    monkeypatch.setitem(sys.modules, "pinocchio", None)
    features = dict.fromkeys(feedback("right_"), float)
    del features["right_joint_6.pos"]
    robot = SimpleNamespace(observation_features=features)
    with pytest.raises(ValueError, match="right_joint_6.pos"):
        make_pose_gate(config(pose_arm="right"), robot)


def test_factory_skips_disabled_and_step_modes_without_pinocchio(monkeypatch):
    monkeypatch.setitem(sys.modules, "pinocchio", None)
    assert make_pose_gate(RTCRLTConfig(), object()) is None
    step = RTCRLTConfig(enabled=True, checkpoint="dummy", start_step=1, end_step=3)
    assert make_pose_gate(step, object()) is None
