# TeleAvatar V2 — End-Effector (EE) Deployment (ROS2)

TeleAvatar V2 EE (ROS2) controls both arms in **SE(3) task space** (shoulder-base frame, position + rot6d orientation) with normalized gripper triggers (`[0, 1]`). All three stereo cameras arrive tiled in a single RTP/H.265 video stream decoded with GStreamer, while target poses are interpolated at 200 Hz and published directly to `/api/<arm>/target_pose`. `main.py` defaults to **read-only (`--no-publish`)** — pass `--publish` explicitly to move the robot.

- **Training configs**: `pi0_teleavatar_v2_ee` / `pi05_teleavatar_v2_ee` / `pi05_teleavatar_v2_ee_rtc` / `pi0_teleavatar_v2_ee_low_mem_finetune`
- **Data config class**: `LeRobotTeleavatarV2EEDataConfig`
- **Policy module**: [`teleavatar_v2_ee_policy.py`](../../src/openpi/policies/teleavatar_v2_ee_policy.py)
- **Dataset conversion**: [rosbag_to_dataset_TA2](https://github.com/dexteleop/rosbag_to_dataset_TA2)

For installation, the fine-tuning workflow, and shared conventions, see the [main README](../../README.md).

## 📑 Table of Contents

- [Client Dependencies](#-client-dependencies)
- [Robot-Side Setup](#-robot-side-setup)
  - [1. Switch the Robot to API Mode](#1-switch-the-robot-to-api-mode)
  - [2. Point the Video Stream at Your Host](#2-point-the-video-stream-at-your-host)
  - [3. Bridge ROS2 Topics with zenoh](#3-bridge-ros2-topics-with-zenoh)
- [Deployment Data Flow](#-deployment-data-flow)
- [Deployment Steps](#-deployment-steps)
  - [1. Zero the Robot (Client)](#1-zero-the-robot-client)
  - [2. Start the Policy Server (Server)](#2-start-the-policy-server-server)
  - [3. Run the ROS2 EE Client (Client)](#3-run-the-ros2-ee-client-client)
- [ROS2 Topics](#-ros2-topics)
- [Camera Format](#-camera-format)
- [State/Action Format & Safety Limits](#-stateaction-format--safety-limits)

## 📦 Client Dependencies

Create and activate the ROS2 Humble conda environment from [`environment.yml`](../../environment.yml), then install `openpi-client`:

```bash
conda env create -n teleavatar_client -f environment.yml
conda activate teleavatar_client
pip install -e packages/openpi-client
# Only if created from an older environment.yml:
conda install -c conda-forge pygobject gst-python gstreamer \
    gst-plugins-base gst-plugins-good gst-plugins-bad gst-libav
```

Self-check (`nvidia-smi` and all GStreamer plugins must succeed):

```bash
nvidia-smi
for e in rtph265depay h265parse nvh265dec videoconvert appsink; do
  gst-inspect-1.0 "$e" >/dev/null && echo "$e OK" || echo "$e MISSING"
done
```

## 🔌 Robot-Side Setup

Before deploying, switch the robot out of VR mode and connect your client host to the same LAN. This setup is one-time and persists across reboots; find the robot's IP (`<ROBOT_IP>`) in remoteApp.

### 1. Switch the Robot to API Mode

In the **System Config** panel (via remoteApp or a display on the robot), set **Run mode** to **API** and enable both arms in **EE / task-space** mode, then click **Save config** and **Apply**.

### 2. Point the Video Stream at Your Host

In the same panel, set **remote IP** to your client host's IP on the same subnet. The robot pushes the combined RTP/H.265 camera stream to your host on port `8890` by default (see [Camera Format](#-camera-format)).

### 3. Bridge ROS2 Topics with zenoh

With ROS2 Humble and `zenoh-bridge-ros2dds` installed on the client host and `<ROBOT_IP>:9000` (TCP) reachable, start the bridge and keep it running:

```bash
export ROS_DOMAIN_ID=29
export ROS_DISTRO=humble
zenoh-bridge-ros2dds -e tcp/<ROBOT_IP>:9000
```

Verify from another terminal:

```bash
export ROS_DOMAIN_ID=29
ros2 topic list
ros2 topic echo /right_arm/current_ee_pose
```

> Keep the bridge terminal open and export `ROS_DOMAIN_ID=29` in every terminal that runs `robot_zero_ee` or `main`.

## 🔄 Deployment Data Flow

```text
cameras (RTP/H.265 stream :8890) ┐
                                 ├→  ros2_interface  →  main.py (EE)  ──WebSocket──▶  serve_policy.py
EE poses (ROS2)                  ┘                         ▲                                │
                                                           └───────── 20D EE actions ◀──────┘
                                                           │
                                                           ▼
                                      /api/{left,right}_arm/target_pose  (200 Hz SE(3) poses)
                                      /api/{left,right}_gripper/cmd      (trigger commands [0, 1])
                                      /api/fsm/enable                    (enable heartbeat)
```

> `serve_policy.py` runs on the **server** (`uv` environment); `robot_zero_ee` and `main` run on the **client** (conda + ROS2 environment).

## 🚀 Deployment Steps

### 1. Zero the Robot (Client)

```bash
export ROS_DOMAIN_ID=29
python -m examples.teleavatar_v2_ee.robot_zero_ee
```

Both arms must report valid EE poses before enable is sent. By default grippers open to `0.0` (pass `--gripper-trigger None` to leave them untouched). Wait for zeroing to finish before starting `main`.

### 2. Start the Policy Server (Server)

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_teleavatar_v2_ee \
    --policy.dir=<CHECKPOINT_DIR>
```

For Real-Time Chunking, add `--rtc.enabled --rtc.mode=GUIDED` (or `TRAINED` for `*_rtc` checkpoints; see [Real-Time Chunking](../../docs/real_time_chunking.md)) and pass `--rtc` to the client.

### 3. Run the ROS2 EE Client (Client)

First run a read-only dry-run to validate observations, policy outputs, and safety limits without moving the robot:

```bash
export ROS_DOMAIN_ID=29
python -m examples.teleavatar_v2_ee.main \
    --remote-host <SERVER_IP> --remote-port 8000 \
    --prompt "pick up the block" --no-publish --max-steps 45
```

Then run live execution with `--publish` (add `--rtc` when the server uses `--rtc.enabled`):

```bash
export ROS_DOMAIN_ID=29
python -m examples.teleavatar_v2_ee.main \
    --remote-host <SERVER_IP> --remote-port 8000 \
    --prompt "pick up the block" --publish
```

## 📡 ROS2 Topics

Topics used by [`ros2_interface.py`](ros2_interface.py):

| Topic | Direction | Message Type | Description |
| --- | --- | --- | --- |
| `/{left,right}_arm/current_ee_pose` | Robot → Client | `geometry_msgs/msg/Pose` | Measured end-effector pose in each arm's shoulder-base frame |
| `/api/{left,right}_arm/target_pose` | Client → Robot | `geometry_msgs/msg/Pose` | Interpolated SE(3) target pose commands (200 Hz default) |
| `/api/{left,right}_gripper/cmd` | Client → Robot | `std_msgs/msg/Float32` | Normalized gripper force trigger in `[0, 1]` |
| `/api/fsm/enable` | Client → Robot | `std_msgs/msg/Float32` | API FSM enable heartbeat (`1.0` while active, `0.0` on stop) |

## 📷 Camera Format

All three cameras are side-by-side stereo; a single eye is cropped from each before being fed to the model. At inference, the robot tiles all six eyes into a single 1280×2720 (W×H) RTP/H.265 stream (default port `8890`, ~45 fps), which [`policy_video.py`](policy_video.py) decodes with GStreamer (`nvh265dec`), crops to the matching single-eye views, and letterboxes to 224×224:

| Observation / dataset key | Model input key | Training stereo crop (`TeleavatarEEInputs`) | Inference RTP crop (H×W) |
| --- | --- | --- | --- |
| `head_camera` | `base_0_rgb` | 3840×1920 → left eye (1920×1920, right-side-up) | `head_left_eye` (960×960) |
| `left_color` | `left_wrist_0_rgb` | 2560×800 → right eye (1280×800, inner) | `left_wrist_right_eye` (400×640) |
| `right_color` | `right_wrist_0_rgb` | 2560×800 → left eye (1280×800, inner) | `right_wrist_left_eye` (400×640) |

> The V2 head camera is mounted right-side-up (`rotate_head_camera=False` by default in `LeRobotTeleavatarV2EEDataConfig`); keep training and inference consistent.

## 📐 State/Action Format & Safety Limits

- **18D State**: `[left pos (3), left rot6d (6), right pos (3), right rot6d (6)]` in each arm's shoulder-base frame.
- **20D Action**: `[left pos (3), left rot6d (6), left gripper trigger (1), right pos (3), right rot6d (6), right gripper trigger (1)]` (absolute waypoints per arm; trigger in `[0, 1]`).
- **Safety limits (`--limits`)**: Workspace, per-step, velocity, tracking, and gripper bounds are configured under `--limits`. Pass `--limits.right-to-left-pose X Y Z QX QY QZ QW` to enable dual-arm TCP separation checks.
- **Interpolation**: Target poses are interpolated linearly in position with shortest-arc SLERP orientation at 200 Hz by default.
