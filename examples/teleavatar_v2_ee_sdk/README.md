# TeleAvatar V2 — End-Effector (EE) SDK Deployment

TeleAvatar V2 EE SDK removes the ROS2 dependency and controls both arms directly in **SE(3) task space** (shoulder-base frame, position + orientation) over the **TeleAvatar SDK**. It consumes 18D measured end-effector states, executes 20D action chunks with linear/SLERP interpolation, and enforces workspace, speed, tracking, and optional dual-arm separation bounds. All client entry points default to **read-only (`--no-publish`)** — pass `--publish` explicitly to move the robot.

- **Training configs**: `pi0_teleavatar_v2_ee` / `pi05_teleavatar_v2_ee` / `pi05_teleavatar_v2_ee_rtc` / `pi0_teleavatar_v2_ee_low_mem_finetune`
- **Data config class**: `LeRobotTeleavatarV2EEDataConfig`
- **Policy module**: [`teleavatar_v2_ee_policy.py`](../../src/openpi/policies/teleavatar_v2_ee_policy.py)
- **SDK submodule**: `third_party/horus_sdk_demo` ([dexteleop/horus_sdk_demo](https://github.com/dexteleop/horus_sdk_demo))
- **Dataset conversion**: [rosbag_to_dataset_TA2](https://github.com/dexteleop/rosbag_to_dataset_TA2)

For installation, the fine-tuning workflow, and shared conventions, see the [main README](../../README.md).

## 📑 Table of Contents

- [Prerequisites & Build](#-prerequisites--build)
- [Certificates & Robot-Side Setup](#-certificates--robot-side-setup)
- [Deployment Data Flow](#-deployment-data-flow)
- [Deployment Steps](#-deployment-steps)
  - [1. Zero the Robot (Client)](#1-zero-the-robot-client)
  - [2. Start the Policy Server (Server)](#2-start-the-policy-server-server)
  - [3. Run the Robot Client (Client)](#3-run-the-robot-client-client)
- [Camera Format](#-camera-format)
- [State/Action Format & Safety Limits](#-stateaction-format--safety-limits)
- [Troubleshooting](#-troubleshooting)

## 📦 Prerequisites & Build

The SDK client runs on Linux x86_64 with Python 3.11 managed by [uv](https://docs.astral.sh/uv/). Install the system build dependencies:

```bash
sudo apt install build-essential cmake ninja-build libssl-dev git-lfs
```

From the `openpi` repository root, fetch the SDK submodule, sync the shared SDK client environment, and build the native extension (pass `--horus-demo-dir <PATH>` only when using a custom SDK checkout):

```bash
git lfs install
git submodule update --init third_party/horus_sdk_demo
uv sync --project examples/teleavatar_v2_sdk
bash examples/teleavatar_v2_sdk/native/build.sh --python examples/teleavatar_v2_sdk/.venv/bin/python
```

Verify the native extension offline (no robot required):

```bash
uv run --project examples/teleavatar_v2_sdk python -c 'from examples.teleavatar_v2_sdk.lib.sdk_loader import offline_self_check; print(offline_self_check())'
```

## 🔐 Certificates & Robot-Side Setup

Place your PKI files in a directory `<PKI_DIR>`:

```text
<PKI_DIR>/
  ca.pem      # CA root certificate (shipped at third_party/horus_sdk_demo/pki/ca.pem)
  cert.pem    # Client certificate chain (required for default mTLS)
  key.pem     # Client private key (required for default mTLS)
```

- Pass `--cert-path` / `--key-path` if your certificate files use different names, or `--tls one_way_tls` to verify only the robot certificate with `ca.pem`.
- `--cert-environment` defaults to `TEST`; pass `--cert-environment PROD` to `main` and `zero_ee_sdk` when using production robot certificates.
- Ensure `<ROBOT_IP>:4433` (UDP) is reachable from the client host, and switch control authority to AI/SDK on the robot before running `--publish` (read-only observation works while VR holds control, whereas motion commands are ignored).

## 🔄 Deployment Data Flow

```text
TeleAvatar V2 (SDK :4433)
  ├─ composite video ──▶ PyAV decoder (3 cropped eyes) ─┐
  ├─ EE poses        ──▶ 18D measured EE state         ─┴─▶ main.py ──WebSocket──▶ serve_policy.py
  │                                                            ▲                         │
  │                                                            └── 20D EE actions ◀──────┘
  │                                                            │
  └─ arm EE pose + gripper commands (200 Hz guard) ◀───────────┘
```

> `serve_policy.py` runs in the **server** (`uv`) environment; `zero_ee_sdk` and `main` run from the `openpi` root via `uv run --project examples/teleavatar_v2_sdk python -m ...`. Both may run on the same host or on separate hosts.

## 🚀 Deployment Steps

> **Tip**: Before moving the robot, you can verify connectivity, EE pose feedback, and video decoding read-only with `uv run --project examples/teleavatar_v2_sdk python -m examples.teleavatar_v2_ee_sdk.main --address <ROBOT_IP> --pki-dir <PKI_DIR> --observe-only`.

### 1. Zero the Robot (Client)

`zero_ee_sdk` defaults to a read-only dry-run (omit `--publish` to inspect start/target EE poses first). Pass `--publish` to ease both arms to the preset EE home pose with a neutral gripper trigger (`0.10`):

```bash
uv run --project examples/teleavatar_v2_sdk python -m examples.teleavatar_v2_ee_sdk.zero_ee_sdk \
    --address <ROBOT_IP> --pki-dir <PKI_DIR> --publish
```

> Wait for `zero_ee_sdk` to finish before starting `main`.

### 2. Start the Policy Server (Server)

```bash
# Open-loop EE server
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_teleavatar_v2_ee \
    --policy.dir=<CHECKPOINT_DIR>

# Real-Time Chunking (RTC) EE server (use --rtc.mode=TRAINED for pi05_teleavatar_v2_ee_rtc)
uv run scripts/serve_policy.py \
    --rtc.enabled --rtc.mode=GUIDED \
    policy:checkpoint \
    --policy.config=pi05_teleavatar_v2_ee \
    --policy.dir=<CHECKPOINT_DIR>
```

`--policy.config` must match the checkpoint's training config. See [Real-Time Chunking](../../docs/real_time_chunking.md) for RTC details.

### 3. Run the Robot Client (Client)

First run a read-only dry-run to validate observations, policy outputs, and safety limits without moving the robot:

```bash
uv run --project examples/teleavatar_v2_sdk python -m examples.teleavatar_v2_ee_sdk.main \
    --address <ROBOT_IP> --pki-dir <PKI_DIR> \
    --remote-host <SERVER_IP> --remote-port 8000 \
    --prompt "pick up the block" --no-publish --max-steps 45
```

Then run live execution with `--publish` (add `--rtc` when the server uses `--rtc.enabled`):

```bash
uv run --project examples/teleavatar_v2_sdk python -m examples.teleavatar_v2_ee_sdk.main \
    --address <ROBOT_IP> --pki-dir <PKI_DIR> \
    --remote-host <SERVER_IP> --remote-port 8000 \
    --prompt "pick up the block" --publish
```

Press `Ctrl+C` at any time to stop smoothly and safely release both arms and grippers.

| Flag | Default | Purpose |
| --- | --- | --- |
| `--publish` / `--no-publish` | `False` | Enable live robot motion (read-only by default) |
| `--control-frequency` | `45.0` | Policy control rate in Hz (interpolated at 200 Hz) |
| `--open-loop-horizon` | `30` | Steps executed per chunk when `--rtc` is off |
| `--rtc` | `False` | Enable Real-Time Chunking (requires server `--rtc.enabled`) |
| `--image-size` | `224` | Client-side letterbox size (`0` sends native crop resolutions) |
| `--video-decoder` | `auto` | Video decoder backend: `auto`, `hevc_cuvid` (GPU), or `hevc` (CPU) |

## 📷 Camera Format

The robot tiles all three stereo cameras into a single 1280×2720 (W×H) H.265 stream; the client crops the three single-eye views that match training:

| Policy observation key | Stream sub-view | Cropped size (H×W) | Description |
| --- | --- | --- | --- |
| `head_camera` | `head_left_eye` | 960×960 | Head left eye (right-side-up) |
| `left_color` | `left_wrist_right_eye` | 400×640 | Left wrist inner eye |
| `right_color` | `right_wrist_left_eye` | 400×640 | Right wrist inner eye |

By default (`--image-size 224`), crops are letterboxed to 224×224 on the client before sending over WebSocket to save bandwidth; pass `--image-size 0` to send native crop resolutions.

## 📐 State/Action Format & Safety Limits

- **18D State**: `[left pos (3), left rot6d (6), right pos (3), right rot6d (6)]` in each arm's shoulder-base frame.
- **20D Action**: `[left pos (3), left rot6d (6), left gripper trigger (1), right pos (3), right rot6d (6), right gripper trigger (1)]` (absolute waypoints per arm; trigger in `[0, 1]`).
- **Safety limits (`--limits`)**: Workspace bounds, per-step translation/rotation, linear/angular velocity, tracking error, and gripper trigger limits are configured under `--limits`. Pass `--limits.right-to-left-pose X Y Z QX QY QZ QW` to enable dual-arm TCP separation checks (skipped when omitted).
- **Pose-only diagnostics**: Pass `--pose-only` with `--observe-only` to inspect measured EE poses without waiting for composite video.

## 🔧 Troubleshooting

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| Build fails with `file format not recognized` on `.so` | Git LFS binaries in `third_party/horus_sdk_demo` were not fetched | Run `git lfs install && git -C third_party/horus_sdk_demo lfs pull` and re-run `build.sh`. |
| Certificate error or `Certificate environment mismatch` | Wrong filenames, expired cert, or `PROD` cert used with default `TEST` | Place valid `ca.pem`/`cert.pem`/`key.pem` in `<PKI_DIR>` (or pass `--cert-path`/`--key-path`) and pass `--cert-environment PROD` if applicable. |
| Commands send cleanly but arms stay still | Robot control authority is still held by VR | Switch control authority to AI/SDK on the robot before running `--publish`. |
| `Stale EE feedback` or `Measured EE takeoff step exceeded` | Robot FK node stopped, or first waypoint is too far from current pose | Check live EE poses with `--observe-only --pose-only`; zero the robot close to the start pose and confirm `--policy.config` matches the checkpoint. |
