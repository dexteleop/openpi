# TeleAvatar V2 — Joint SDK Deployment

TeleAvatar V2 Joint SDK removes the ROS2 dependency and connects directly to the robot over the **TeleAvatar SDK**. It receives the tiled 1280×2720 H.265 camera stream and joint state feedback, and sends 200 Hz interpolated bimanual joint targets, gripper commands, and optional chassis velocity commands with built-in safety guards. All client entry points default to **read-only (`--no-publish`)** — pass `--publish` explicitly to move the robot.

- **Training configs**: `pi0_teleavatar_v2` / `pi05_teleavatar_v2` / `pi05_teleavatar_v2_chassis` / `pi0_teleavatar_v2_rtc` / `pi05_teleavatar_v2_rtc` / `pi0_teleavatar_v2_low_mem_finetune`
- **Data config class**: `LeRobotTeleavatarV2DataConfig`
- **Policy module**: [`teleavatar_v2_policy.py`](../../src/openpi/policies/teleavatar_v2_policy.py)
- **SDK submodule**: `third_party/horus_sdk_demo` ([dexteleop/horus_sdk_demo](https://github.com/dexteleop/horus_sdk_demo))
- **Dataset conversion**: [rosbag_to_dataset_TA2](https://github.com/dexteleop/rosbag_to_dataset_TA2)

For installation, the fine-tuning workflow, and the shared data format, see the [main README](../../README.md).

## 📑 Table of Contents

- [Prerequisites & Build](#-prerequisites--build)
- [Certificates & Robot-Side Setup](#-certificates--robot-side-setup)
- [Deployment Data Flow](#-deployment-data-flow)
- [Deployment Steps](#-deployment-steps)
  - [1. Zero the Robot (Client)](#1-zero-the-robot-client)
  - [2. Start the Policy Server (Server)](#2-start-the-policy-server-server)
  - [3. Run the Robot Client (Client)](#3-run-the-robot-client-client)
- [Camera Format](#-camera-format)
- [Gripper Mapping & Chassis Axes](#-gripper-mapping--chassis-axes)
- [Rollout Recording](#-rollout-recording)
- [Troubleshooting](#-troubleshooting)

## 📦 Prerequisites & Build

The SDK client runs on Linux x86_64 with Python 3.11 managed by [uv](https://docs.astral.sh/uv/). Install the system build dependencies:

```bash
sudo apt install build-essential cmake ninja-build libssl-dev git-lfs
```

From the `openpi` repository root, fetch the SDK submodule, sync the client environment, and build the native extension (pass `--horus-demo-dir <PATH>` only when using a custom SDK checkout):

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

- Pass `--advanced.cert-path` / `--advanced.key-path` if your certificate files use different names, or `--advanced.tls one_way_tls` to verify only the robot certificate with `ca.pem`.
- `--cert-environment` defaults to `TEST`; pass `--cert-environment PROD` to `main.py` and `zero_sdk.py` when using production robot certificates.
- Ensure `<ROBOT_IP>:4433` (UDP) is reachable from the client host, and switch control authority to AI/SDK on the robot before running `--publish` (read-only observation works while VR holds control, whereas motion commands are ignored).

## 🔄 Deployment Data Flow

```text
TeleAvatar V2 (SDK :4433)
  ├─ composite video ──▶ PyAV decoder (3 cropped eyes) ─┐
  ├─ joint states    ──▶ 14D joint positions           ─┴─▶ main.py ──WebSocket──▶ serve_policy.py
  │                                                            ▲                         │
  │                                                            └── 16D / 19D actions ◀───┘
  │                                                            │
  └─ arm + gripper (+ chassis) commands (200 Hz guard) ◀───────┘
```

> `serve_policy.py` runs in the **server** (`uv`) environment; `zero_sdk.py` and `main.py` run from the `openpi` root via `uv run --project examples/teleavatar_v2_sdk python ...`. Both may run on the same host or on separate hosts.

## 🚀 Deployment Steps

`main.py --help` lists the daily connection, playback and recording flags. Use `main.py --help-advanced` for the full list. Advanced flags take a dotted prefix, for example `--advanced.sensor-timeout 3`, `--advanced.rtc-inference-delay 2` or `--advanced.perf-trace trace.jsonl`.

> **Tip**: Before moving the robot, you can verify connectivity, joint feedback, and camera crops read-only with `uv run --project examples/teleavatar_v2_sdk python examples/teleavatar_v2_sdk/main.py --observe-only --address <ROBOT_IP> --pki-dir <PKI_DIR> --max-steps 45 --advanced.screenshot-dir /tmp/teleavatar-eyes`.

### 1. Zero the Robot (Client)

`zero_sdk.py` defaults to a read-only dry-run (omit `--publish` to inspect travel distance first). Pass `--publish` to move both arms smoothly to the home pose:

```bash
uv run --project examples/teleavatar_v2_sdk python examples/teleavatar_v2_sdk/zero_sdk.py \
    --address <ROBOT_IP> --pki-dir <PKI_DIR> \
    --max-joint-vel 0.4 --duration 5.0 --publish
```

`--duration` sets the minimum travel time. If the velocity-limited trajectory exceeds `--total-timeout` (default 25 s), increase the timeout or adjust `--max-joint-vel`. Wait for homing to finish before starting playback.

`zero_sdk.py --help` lists the everyday homing flags. Use `zero_sdk.py --help-advanced` for session settings and tuning, including `--advanced.control-frequency`.

### 2. Start the Policy Server (Server)

```bash
# Open-loop server
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_teleavatar_v2 \
    --policy.dir=<CHECKPOINT_DIR>

# Real-Time Chunking (RTC) server (use --rtc.mode=TRAINED for *_rtc checkpoints)
uv run scripts/serve_policy.py \
    --rtc.enabled --rtc.mode=GUIDED \
    policy:checkpoint \
    --policy.config=pi05_teleavatar_v2 \
    --policy.dir=<CHECKPOINT_DIR>
```

`--policy.config` must match the checkpoint's training config. See [Real-Time Chunking](../../docs/real_time_chunking.md) for RTC details.

### 3. Run the Robot Client (Client)

First run a read-only dry-run to validate observations, policy output shape, and safety checks without moving the robot:

```bash
uv run --project examples/teleavatar_v2_sdk python examples/teleavatar_v2_sdk/main.py \
    --address <ROBOT_IP> --pki-dir <PKI_DIR> \
    --remote-host <SERVER_IP> --remote-port 8000 \
    --prompt "pick up the block" --no-publish --max-steps 45
```

Then run live execution with `--publish` (add `--rtc` when the server uses `--rtc.enabled`, or `--enable-chassis --chassis-limits 0.1 0.1 0.2` for a 19D chassis policy):

```bash
uv run --project examples/teleavatar_v2_sdk python examples/teleavatar_v2_sdk/main.py \
    --address <ROBOT_IP> --pki-dir <PKI_DIR> \
    --remote-host <SERVER_IP> --remote-port 8000 \
    --prompt "pick up the block" --publish
```

Press `Ctrl+C` at any time for a clean zero-velocity hold and safe release.

| Flag | Default | Purpose |
| --- | --- | --- |
| `--publish` / `--no-publish` | `False` | Enable live robot motion (read-only by default) |
| `--advanced.control-frequency` | `45.0` | Policy control rate in Hz (interpolated at 200 Hz) |
| `--advanced.open-loop-horizon` | `10` | Steps executed per chunk when `--rtc` is off |
| `--advanced.smooth-takeoff` / `--advanced.no-smooth-takeoff` | `True` | Ramp smoothly from hold pose to the first policy target before playback |
| `--advanced.takeoff-ramp-vel` | `1.0` | Max joint speed in rad/s during smooth takeoff ramp |
| `--max-joint-vel` | `7.0` | Per-joint velocity cap in rad/s |
| `--advanced.max-step-rad` | `0.15` | Per-tick step cap in rad |
| `--strict-guards` | `False` | Preflight the full chunk and fail on guard violations. The default shapes each submitted action against fresh feedback and the previous command. |
| `--advanced.ws-request-timeout` | `120.0` | Policy server WebSocket request timeout in seconds |
| `--enable-chassis` | `False` | Enable 19D simultaneous arm + gripper + chassis control |
| `--chassis-limits` | `0.1 0.1 0.2` | Max chassis speeds `[right (m/s), forward (m/s), ccw (rad/s)]` |
| `--advanced.video-decoder` | `auto` | Video decoder backend: `auto`, `hevc_cuvid` (GPU), or `hevc` (CPU) |

## 📷 Camera Format

The robot tiles all three stereo cameras into a single 1280×2720 (W×H) H.265 stream; the client crops the three single-eye views that match training:

| Policy observation key | Stream sub-view | Cropped size (H×W) | Description |
| --- | --- | --- | --- |
| `head_camera` | `head_left_eye` | 960×960 | Head left eye (right-side-up) |
| `left_color` | `left_wrist_right_eye` | 400×640 | Left wrist inner eye |
| `right_color` | `right_wrist_left_eye` | 400×640 | Right wrist inner eye |

By default (`--advanced.resize-images`), crops are letterboxed to 224×224 on the client before sending over WebSocket to save bandwidth; pass `--advanced.no-resize-images` to send native crop resolutions.

## 🤏 Gripper Mapping & Chassis Axes

- **Grippers**: Left/right symmetric piecewise linear curve mapping trigger in `[0, 1]` to effort in Nm (positive = opening, negative = closing, zero crossing at `0.10`):

  ```text
  trigger <  0.10:  effort = +2.0 × (1 − trigger / 0.10)     # opening: +2.0 → 0
  trigger >= 0.10:  effort = −1.6 × (trigger − 0.10) / 0.90  # closing:  0 → −1.6
  ```

  In practice: fully open → `0.0`, grasping → `0.6–1.0` (`1.0` is rated max closing force); avoid `0.10–0.30` near the zero crossing. Policies output Nm and the client converts to trigger `[0, 1]`.
- **Chassis**: 19D action dims `[16, 17, 18]` correspond to `[right_m_s, forward_m_s, ccw_rad_s]`.

## 🎥 Rollout Recording

Add `--record-rollout <DATASET_DIR>` to policy playback to append a LeRobot v2.1 episode. Recording starts after takeoff and uses `--prompt` as the task label.

```bash
uv run --project examples/teleavatar_v2_sdk python examples/teleavatar_v2_sdk/main.py \
    --address <ROBOT_IP> --pki-dir <PKI_DIR> \
    --remote-host <SERVER_IP> --remote-port 8000 \
    --prompt "pick up the block" --publish --rtc \
    --record-rollout ./rollouts --advanced.rollout-video-codec auto
```

Each capture writes to its own `raw/run_<12-character-id>`. After disconnect, export assigns the next episode index and renames the spool to `raw/episode_<index>`. Use `--advanced.no-rollout-keep-raw` to delete the spool after a successful export.

You can start another capture while an interrupted run awaits export. To recover its completed steps offline, pass that run’s directory to `finalize`. For example, replace `run_0123456789ab` with the directory from your capture.

```bash
uv run --project examples/teleavatar_v2_sdk python -m examples.teleavatar_v2_sdk.lib.rollout_recorder finalize \
    ./rollouts ./rollouts/raw/run_0123456789ab --rollout-video-codec auto --video-decoder auto
```

For unfinished captures from older versions already named `raw/episode_<index>`, use that directory with the same command before appending another episode.

## 🔧 Troubleshooting

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| Build fails with `file format not recognized` on `.so` | Git LFS binaries in `third_party/horus_sdk_demo` were not fetched | Run `git lfs install && git -C third_party/horus_sdk_demo lfs pull` and re-run `build.sh`. |
| Certificate error or `Certificate environment mismatch` | Wrong filenames, expired cert, or `PROD` cert used with default `TEST` | Place valid `ca.pem`/`cert.pem`/`key.pem` in `<PKI_DIR>` (or pass `--advanced.cert-path`/`--advanced.key-path`) and pass `--cert-environment PROD` if applicable. |
| `the server refused to accept a new connection` | Another SDK client is still connected to the robot | Close the other client and wait 1–2 s before reconnecting. |
| Commands send cleanly but arms do not move | Robot control authority is still held by VR | Switch control authority to AI/SDK on the robot before running `--publish`. |
| `hevc_cuvid` decoder fails to open | Host lacks NVIDIA NVDEC or CUVID support | Use `--advanced.video-decoder auto` or `--advanced.video-decoder hevc` (CPU decode). |
