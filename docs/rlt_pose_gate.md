# 按 PiPER 末端位姿自动启停 RLT

适用于固定插座、抓取姿态变化小、希望只在预插和插入阶段使用已训练 Actor 的任务。控制端支持 `lerobot.inference_time_rtc.rollout` 和 `lerobot.inference_time_rtc.robot_client`。默认仍按步数切换。已有步数命令无需修改。

## 1. 先确定参考位姿

从一次成功轨迹中选出插头已经靠近插座、准备精细对准的那一帧。选用**从臂实测**的 `joint_1.pos` 到 `joint_6.pos`，单位为度，按编号排列。双臂使用插接侧的 `left_` 或 `right_` 前缀。排除夹爪、主臂、模型预测和归一化后的数据。

客户端用 Pinocchio 和仓库内对应 URDF，把目标和实时关节角分别转换成同一机械臂基座坐标系下的 `link6` 法兰位姿。位置误差取两点的直线距离，单位 mm。朝向误差取两旋转之间的最短转角，单位 °。双臂选择一侧判定，开关影响整段 Actor 输出，包括另一侧动作。

法兰和插头尖端之间的相对位置需要稳定。抓取滑移、插座移动、换夹具或底座移动后应重新检查参考位姿。这个功能只决定何时调用 Actor，无法测量实际孔位偏差或判断插接力。

| 现场配置 | `pose_model` | `pose_arm` |
| --- | --- | --- |
| `piper_follower` | `piper` | `single` |
| `bi_piper_follower` | `piper` | `left` 或 `right` |
| `piperx_follower` | `piper_x` | `single` |
| `bi_piperx_follower` | `piper_x` | `left` 或 `right` |

## 2. 用旧数据离线预览

在一号天贝执行。下方假设双臂普通 PiPER 使用右臂，目标是录制尝试 0 的第 140 帧。按实际情况替换。**示例阈值仅用于演示，尚未经真机标定。**

```bash
source /home/apex/anaconda3/etc/profile.d/conda.sh
conda activate /home/apex/anaconda3/envs/evo-rl
cd /home/apex/code/Evo-RL-data-InferenceTimeRTC
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python -m lerobot.inference_time_rtc.pose_preview \
  --capture /path/to/finished_capture \
  --attempt 0 --target-frame 140 \
  --arm right --model piper \
  --enter-mm 10 --exit-mm 20 \
  --enter-deg 4 --exit-deg 8 --confirm-frames 2
```

仅使用自己信任的本地 PKL 录制目录。反序列化不可信的 pickle 文件可能执行代码。目录应有 `capture.pkl`、`capture.closed.json` 和 `episodes/attempt-000000/ready.json`。按目录名选 `--attempt`，帧号从 0 开始。工具读取 `observation.state` 的名称和数值，不连接机器人或策略服务器。

第一行输出可直接复制的 `--rlt.pose_target_deg='[...]'`。第二行给出这次轨迹上的预计开启区间。例如 `[140,143)` 表示第 140、141、142 帧开启。出现 `none` 时检查目标帧、选臂、阈值和连续帧数。预览只回放几何条件，不模拟推理时延、接管或机械臂实际动作。每次预览都会从指定轨迹的目标帧重新提取参考值。

没有 PKL 时，可从同一组从臂原始观测手工抄录六个角度。上线前请先确认型号、选臂、关节顺序和单位。

## 3. 替换原命令的 RLT 参数

客户端和策略服务器都需要本分支代码。更新并重启策略服务器，再启动客户端。旧服务器缺少 `rtc-rlt-pose-gate=1` 能力声明时，位姿模式会在连接硬件前报错。步数模式不要求这个新能力。Pinocchio 3.x 仅在位姿客户端和离线预览时加载。

沿用 [rlt 操作指南第 1.8 节](../rlt操作指南.md) 的模型、相机、机械臂、RTC 和数据集参数。保留 `--rtc.auto_delay=false`。已有 Actor 与底座、归一化、动作顺序、帧率、S-G 和 RTC 参数匹配时，切换触发方式无需重新训练。`rlt_head` 仍指向服务器 `checkpoint_root` 下的绝对路径。

删掉原先读取 `rlt_start` 和 `rlt_end` 的两行，用以下命令输入预览输出的方括号及其中数字。

```bash
read -r -p "预插参考关节角（六个度数，含方括号） " rlt_target
```

把原启动命令末尾从 `--rlt.enabled` 开始的部分换成下面的参数。也可直接用预览输出的完整第一行替换 `--rlt.pose_target_deg` 所在行。

```bash
  --rlt.enabled=true \
  --rlt.checkpoint="$rlt_head" \
  --rlt.mode=pose \
  --rlt.pose_model=piper \
  --rlt.pose_arm=right \
  --rlt.pose_enter_mm=10 \
  --rlt.pose_exit_mm=20 \
  --rlt.pose_enter_deg=4 \
  --rlt.pose_exit_deg=8 \
  --rlt.pose_confirm_frames=2 \
  --rlt.pose_target_deg="$rlt_target"
```

使用 `lerobot_record` 的嵌套远程策略配置时，选择 `--remote_policy.backend=rtc`，相应字段前缀改成 `--remote_policy.rlt.`。不要同时设置步数和位姿参数。

### 切换规则与调参

- **开启**需要距离和转角同时小于等于各自进入阈值，连续满足 `pose_confirm_frames` 帧。默认 2 帧，中途超出任一进入阈值会重新计数。
- **关闭**只要距离或转角有一项严格大于退出阈值，即在当帧退出。两项退出阈值都必须大于对应的进入阈值。阈值为正数，角度上限为 180°。在两组阈值之间保持当前状态。
- 先检查预览区间能否覆盖预插、对准和插入全过程。若插到一半就退出，检查插入深度是否超过退出半径。若太早开启，先试着缩小进入半径。退回时再次满足条件会重新开启，没有单次触发限制。
- 切换时旧队列、旧前缀和待提交的恢复动作会作废，迟到的旧请求结果也会丢弃。录制端锁存切换时的实测位置等待新动作，独立推理端暂停发送新动作，可能产生短暂停顿。已下发给控制器的指令不会被撤销。正常续接和恢复请求仍保护 RTC 前缀。
- 关节字段缺失、值非有限或六关节全零时，门控报错并停止本次推理流程。该检查不能识别所有传感器故障，例如 SDK 重复返回旧的有效读数。首次真机验证应降低速度，确保可人工接管，先在接触前确认切换位置。

### 如何确认生效

客户端搜索 `RLT pose`，可看到初始化和切换时的 `episode_step`、`enabled`、`distance_mm`、`angle_deg`。服务端搜索 `mode=pose` 和 `actor_rows`。门控已开时，等待或受保护前缀中的动作仍可能没有使用 Actor。是否实际应用以动作记录的 `rlt_applied` 和数据集的 `complementary_info.rlt_applied` 为准。

无需按键启停 Actor。录制时 `r` 继续标注训练区间，`i` 仍用于人工接管。接管和重置会清除门控状态，释放后需要重新满足进入条件。自动切换不会替你生成 `rlt_phase` 标注。

## 4. 回到步数模式或关闭 RLT

移除所有 `--rlt.pose_*` 参数，恢复原来的步数设置。`--rlt.mode=step` 可以省略。区间为左闭右开，原有队列与前缀处理方式不变。

```bash
  --rlt.enabled=true \
  --rlt.checkpoint="$rlt_head" \
  --rlt.mode=step \
  --rlt.start_step=100 \
  --rlt.end_step=250
```

只运行基础 VLA 时，把这一组参数替换为 `--rlt.enabled=false`。
