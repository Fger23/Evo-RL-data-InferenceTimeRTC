"""Replay the link6 pose gate on a completed local Evo PKL attempt. Only load trusted pickles."""

import argparse
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lerobot.datasets.pkl_dataset import iter_records

from .configs import RTCRLTConfig
from .pose_gate import _joint_keys, make_pose_gate


def _capture_file(path: Path) -> Path:
    # Paths below the resolved capture root must not traverse symlinks.
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or unsafe capture file: {path}")
    return path


def _read_angles(args, keys):
    if args.attempt < 0 or args.target_frame < 0:
        raise ValueError("attempt and target-frame must be non-negative")
    if "://" in args.capture or args.capture.startswith(("//", "\\\\")) or ".." in Path(args.capture).parts:
        raise ValueError("Expected a trusted local capture directory")
    root = Path(args.capture).expanduser().resolve()
    folder = root / "episodes" / f"attempt-{args.attempt:06d}"
    closed = json.loads(_capture_file(root / "capture.closed.json").read_text(encoding="utf-8"))
    ready = json.loads(_capture_file(folder / "ready.json").read_text(encoding="utf-8"))
    if not 0 <= ready["episode_index"] < closed["committed_episodes"]:
        raise ValueError("Attempt is not a committed episode")
    if not 0 <= args.target_frame < ready["frames"]:
        raise ValueError("target-frame outside this attempt")
    shards = ready["shards"]
    if not shards or shards != [f"part-{i:06d}.pkl" for i in range(len(shards))]:
        raise ValueError("Invalid or out-of-order shard names")
    parts = [_capture_file(folder / name) for name in shards]

    with _capture_file(root / "capture.pkl").open("rb") as stream:
        info = pickle.load(stream)
    if info["format"] not in ("evo-pkl-v1", "evo-pkl-v2"):
        raise ValueError("Unsupported capture format")
    names = info["features"]["observation.state"]["names"]
    if not isinstance(names, (list, tuple)) or any(names.count(key) != 1 for key in keys):
        raise ValueError(f"Expected each {args.arm} joint exactly once in observation.state names")
    columns = [names.index(key) for key in keys]
    angles = []
    for part in parts:
        for packet in iter_records(part):
            if packet["frame_index"] != len(angles):
                raise ValueError(f"Frame order mismatch at frame {len(angles)}")
            state = np.asarray(packet["frame"]["observation.state"])
            if state.shape != (len(names),) or state.dtype.kind not in "fiu":
                raise ValueError(f"Invalid observation.state at frame {len(angles)}")
            angles.append(state[columns].tolist())
    if len(angles) != ready["frames"]:
        raise ValueError("Frame count differs from ready.json")
    return info.get("robot_type"), angles


def preview(args):
    keys = _joint_keys(args.arm)
    robot_type, angles = _read_angles(args, keys)
    target = angles[args.target_frame]
    cfg = RTCRLTConfig(
        enabled=True, mode="pose", checkpoint="<offline>",
        pose_arm=args.arm, pose_model=args.model, pose_target_deg=target,
        pose_enter_mm=args.enter_mm, pose_exit_mm=args.exit_mm,
        pose_enter_deg=args.enter_deg, pose_exit_deg=args.exit_deg,
        pose_confirm_frames=args.confirm_frames,
    )
    gate = make_pose_gate(cfg, SimpleNamespace(name=robot_type))
    intervals = []
    start = None
    for i, row in enumerate(angles):
        try:
            active = gate.update(dict(zip(keys, row, strict=True)))
        except ValueError as exc:
            raise ValueError(f"Frame {i}: {exc}") from exc
        if active and start is None:
            start = i
        elif not active and start is not None:
            intervals.append((start, i))
            start = None
    if start is not None:
        intervals.append((start, len(angles)))
    print(f"--rlt.pose_target_deg='{json.dumps(target, separators=(',', ':'))}'")
    spans = " ".join(f"[{a},{b})" for a, b in intervals)
    print(f"Active intervals (zero-based capture frames): {spans or 'none'}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Preview PiPER link6 pose gating offline. Only use trusted local captures: "
        "unpickling can execute arbitrary code."
    )
    parser.add_argument("--capture", required=True, help="Closed Evo PKL capture directory")
    parser.add_argument("--attempt", type=int, required=True, help="Number in attempt-NNNNNN")
    parser.add_argument("--target-frame", type=int, required=True, help="Zero-based pre-insertion frame")
    parser.add_argument("--arm", choices=("single", "left", "right"), required=True)
    parser.add_argument("--model", choices=("piper", "piper_x"), required=True)
    for name in ("enter-mm", "exit-mm", "enter-deg", "exit-deg"):
        parser.add_argument(f"--{name}", type=float, required=True)
    parser.add_argument("--confirm-frames", type=int, default=2)
    try:
        preview(parser.parse_args(argv))
    except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
