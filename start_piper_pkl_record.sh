#!/usr/bin/env bash
set -eo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
check=false
if [[ ${1:-} == --check ]]; then
    check=true
    shift
fi
if (( $# > 1 )); then
    printf 'Usage: %s [--check] [capture_name]\n' "$0" >&2
    exit 2
fi
run=${1:-Remove1112_7}
if [[ ! $run =~ ^[[:alnum:]_][[:alnum:]_.-]*$ ]]; then
    printf 'Capture name must be a single name, such as Remove1112_7.\n' >&2
    exit 2
fi

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate "$HOME/anaconda3/envs/evo-rl"
cd "$repo"
export PYTHONPATH="$repo/src"
capture="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}/piper/$run"

args=(
    --robot.type=bi_piper_follower
    --robot.id=my_bi_piper_follower
    --robot.left_arm_config.port=can3
    --robot.right_arm_config.port=can2
    --robot.left_arm_config.require_calibration=false
    --robot.right_arm_config.require_calibration=false
    "--robot.left_arm_config.cameras={fixed: {type: intelrealsense, serial_number_or_name: '263122074897', width: 640, height: 480, fps: 30}, wrist: {type: intelrealsense, serial_number_or_name: '263122072536', width: 640, height: 480, fps: 30}}"
    "--robot.right_arm_config.cameras={wrist: {type: intelrealsense, serial_number_or_name: '262722075213', width: 640, height: 480, fps: 30}}"
    --teleop.type=bi_piper_leader
    --teleop.id=my_bi_piper_leader
    --teleop.left_arm_config.port=can1
    --teleop.right_arm_config.port=can0
    --teleop.left_arm_config.require_calibration=false
    --teleop.right_arm_config.require_calibration=false
    --display_data=false
    --play_sounds=false
    "--dataset.repo_id=piper/$run"
    "--dataset.root=$capture"
    '--dataset.single_task=Remove the card from the slot and insert it into the card reader.'
    --dataset.num_episodes=50
    --dataset.fps=30
    --dataset.episode_time_s=240
    --dataset.storage=pkl
    --dataset.push_to_hub=false
    "--log_file=$repo/logs/piper_pkl_${run}_$(date +%Y%m%d_%H%M%S).log"
)

if "$check"; then
    exec python -B - "${args[@]}" <<'PY'
import sys

import draccus

from lerobot.scripts.lerobot_human_inloop_record import RecordConfig

cfg = draccus.parse(RecordConfig, args=sys.argv[1:])
print(f"Config OK: {cfg.dataset.repo_id}, {cfg.dataset.fps} FPS, {cfg.dataset.storage}")
print(f"Capture directory: {cfg.dataset.root}")
PY
fi

if [[ -e $capture ]]; then
    printf 'Capture directory already exists: %s\nRun again with a new capture name.\n' "$capture" >&2
    exit 1
fi

controllers=$(ps -eo pid,comm,args | awk '
    $2 !~ /^(awk|bash|sh|sshd)$/ &&
    /lerobot-(human-inloop-record|record|teleoperate)|lerobot[.](inference_time_rtc[.](rollout|robot_client)|async_inference[.]robot_client|scripts[.]lerobot_(human_inloop_record|record|teleoperate))/ {
        print $1, $2
    }')
if [[ -n $controllers ]]; then
    printf 'Another recording or robot client is already running:\n%s\n' "$controllers" >&2
    exit 1
fi

printf 'Capture directory: %s\nWaiting up to 60 seconds for live teach frames on can1 and can0.\n' "$capture"
python -B -u - <<'PY'
from contextlib import ExitStack
import select
import socket
import struct
import time

joint_ids = (0x155, 0x156, 0x157)
ports = ("can1", "can0")
with ExitStack() as stack:
    links = {}
    for port in ports:
        link = stack.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
        link.bind((port,))
        links[link] = port

    last = {port: {} for port in ports}
    both_since = None
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        readable, _, _ = select.select(list(links), [], [], 0.05)
        for link in readable:
            message, _, flags, _ = link.recvmsg(16)
            can_id, size, _ = struct.unpack("=IB3x8s", message)
            if size == 8 and can_id in joint_ids and not flags & socket.MSG_DONTROUTE:
                last[links[link]][can_id] = time.monotonic()

        now = time.monotonic()
        if all(now - last[port].get(can_id, float("-inf")) < 0.15 for port in ports for can_id in joint_ids):
            if both_since is None:
                both_since = now
            elif now - both_since >= 0.3:
                print("Both PiPER leaders are streaming. Starting PKL recording.")
                break
        else:
            both_since = None
    else:
        for port in ports:
            print(f"{port}: last seen joint IDs: {[hex(can_id) for can_id in last[port]]}")
        raise SystemExit("Leader joint streams did not become stable. Recorder was not started.")
PY

exec python -B -m lerobot.scripts.lerobot_human_inloop_record "${args[@]}"
