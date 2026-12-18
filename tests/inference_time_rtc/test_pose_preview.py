"""Offline pose preview on synthetic PKL recordings only. No robot or network calls."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.datasets.pkl_dataset import PklDataset
from lerobot.inference_time_rtc.pose_preview import main


@pytest.fixture
def capture(tmp_path):
    root = tmp_path / "trusted"
    root.mkdir()
    # Deliberately interleave other channels and reverse the selected joint order.
    names = ["left_joint_1.pos", "right_gripper.pos"] + [f"right_joint_{i}.pos" for i in range(6, 0, -1)]
    meta = SimpleNamespace(
        root=root, repo_id="local/synthetic", fps=30, info={"robot_type": "bi_piper_follower"},
        features={"observation.state": {"names": names, "dtype": "float32"}},
        _close_writer=lambda: None,
    )
    writer = PklDataset(meta, image_encoding="raw", shard_mb=0.0005)
    try:
        for angle in (30, 12, 12, 17, 21, 12, 12):
            state = np.array([99, 8, angle, -15, 30, -50, 45, 10], dtype=np.float32)
            writer.add_frame({"observation.state": state})
        writer.save_episode()
    finally:
        writer.finalize()
    assert len(list(root.rglob("part-*.pkl"))) > 1
    return root


def run(root, *overrides):
    main([
        "--capture", str(root), "--attempt", "0", "--target-frame", "2",
        "--arm", "right", "--model", "piper", "--enter-mm", "10", "--exit-mm", "20",
        "--enter-deg", "4", "--exit-deg", "8", "--confirm-frames", "2", *overrides,
    ])


def test_preview_extracts_by_name_and_reports_half_open_intervals(capture, capsys):
    pytest.importorskip("pinocchio")
    run(capture)
    result = capsys.readouterr().out
    assert "--rlt.pose_target_deg='[10.0,45.0,-50.0,30.0,-15.0,12.0]'" in result
    assert "[2,4) [6,7)" in result
    run(capture, "--confirm-frames", "3")
    assert "none" in capsys.readouterr().out


@pytest.mark.parametrize(
    "flag,value,reason",
    [
        ("--target-frame", "-1", "non-negative"),
        ("--target-frame", "7", "outside"),
        ("--arm", "left", "exactly once"),
        ("--model", "piper_x", "pose_model"),
        ("--attempt", "1", "ready.json"),
        ("--capture", "https://example.invalid/sample", "local capture"),
    ],
)
def test_invalid_arguments(capture, capsys, flag, value, reason):
    with pytest.raises(SystemExit, match="2"):
        run(capture, flag, value)
    assert reason in capsys.readouterr().err


def test_rejects_open_capture(capture, capsys):
    (capture / "capture.closed.json").unlink()
    with pytest.raises(SystemExit, match="2"):
        run(capture)
    assert "capture.closed.json" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["traversal", "symlink", "count", "crc"])
def test_rejects_unsafe_or_corrupt_capture(capture, capsys, bad):
    folder = capture / "episodes" / "attempt-000000"
    ready = folder / "ready.json"
    info = json.loads(ready.read_text())
    part = folder / info["shards"][0]
    if bad == "traversal":
        info["shards"][0] = "../../capture.pkl"
        reason = "shard names"
    elif bad == "symlink":
        part.unlink()
        part.symlink_to(capture / "capture.pkl")
        reason = "unsafe capture file"
    elif bad == "count":
        info["frames"] += 1
        reason = "Frame count"
    else:
        part.write_bytes(part.read_bytes()[:-1])
        reason = "Truncated"
    ready.write_text(json.dumps(info))
    with pytest.raises(SystemExit, match="2"):
        run(capture)
    out = capsys.readouterr()
    assert reason in out.err
    assert not out.out
