# openpi for TeleAvatar Dual-Arm Robots

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-blue.svg)](https://docs.ros.org/en/humble/)

This repository is based on [openpi](https://github.com/Physical-Intelligence/openpi) and targets the TeleAvatar dual-arm robots (TeleAvatar V1 and TeleAvatar V2). It provides open-source base VLA models, the fine-tuning pipeline, and real-robot deployment clients. Depending on your robot's software version, TeleAvatar V2 supports two deployment transports: direct connection via the **TeleAvatar SDK** (no ROS2 required) and **ROS2** (also used for TeleAvatar V1).

> 📖 For the general upstream openpi documentation (PyTorch support, full model list, troubleshooting, etc.), see [README_openpi.md](README_openpi.md).

The following base VLA model weights are provided for fine-tuning:

| Base model | Usage       | Description                                                          | Checkpoint path                            |
| ---------- | ----------- | -------------------------------------------------------------------- | ------------------------------------------ |
| π₀         | Fine-tuning | [π₀ base model](https://www.physicalintelligence.company/blog/pi0)   | `gs://openpi-assets/checkpoints/pi0_base`  |
| π₀.₅       | Fine-tuning | [π₀.₅ base model](https://www.physicalintelligence.company/blog/pi05) | `gs://openpi-assets/checkpoints/pi05_base` |

## 📑 Table of Contents

- [Robot Generations](#-robot-generations)
- [System Requirements](#-system-requirements)
- [Installation](#-installation)
- [Fine-Tuning](#-fine-tuning)
  - [1. Download the Base Model](#1-download-the-base-model)
  - [2. Convert Teleoperation Data to a LeRobot Dataset](#2-convert-teleoperation-data-to-a-lerobot-dataset)
  - [3. Choose and Configure a Training Config](#3-choose-and-configure-a-training-config)
  - [4. Compute Normalization Statistics](#4-compute-normalization-statistics)
  - [5. Launch Training](#5-launch-training)
- [Real-Robot Deployment](#-real-robot-deployment)
  - [Inference Optimization](#inference-optimization)
- [Data Format (Shared)](#-data-format-shared)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

## 🤖 Robot Generations

This repository supports both TeleAvatar generations and multiple deployment transports; each client lives in its own directory. **Choose your training config and deployment client based on your robot's hardware generation and software version.** This document covers only what they **share** (training/server installation, fine-tuning workflow, common data format). For concrete **client installation, deployment procedures, channels/topics, camera formats, and troubleshooting**, see the corresponding client README:

- **TeleAvatar V2 — Joint SDK**: [examples/teleavatar_v2_sdk/README.md](examples/teleavatar_v2_sdk/README.md)
- **TeleAvatar V2 — End-Effector (EE) SDK**: [examples/teleavatar_v2_ee_sdk/README.md](examples/teleavatar_v2_ee_sdk/README.md)
- **TeleAvatar V2 — Joint ROS2**: [examples/teleavatar_v2/README.md](examples/teleavatar_v2/README.md)
- **TeleAvatar V2 — End-Effector (EE) ROS2**: [examples/teleavatar_v2_ee/README.md](examples/teleavatar_v2_ee/README.md)
- **TeleAvatar V1 — Joint ROS2**: [examples/teleavatar_v1/README.md](examples/teleavatar_v1/README.md)

| | TeleAvatar V1 | TeleAvatar V2 (Joint) | TeleAvatar V2 (EE) |
| --- | --- | --- | --- |
| Training configs | `pi0_teleavatar_v1` / `pi05_teleavatar_v1` / `pi0_teleavatar_v1_low_mem_finetune` | `pi0_teleavatar_v2` / `pi05_teleavatar_v2` / `pi05_teleavatar_v2_chassis` / `*_rtc` | `pi0_teleavatar_v2_ee` / `pi05_teleavatar_v2_ee` / `pi05_teleavatar_v2_ee_rtc` |
| Policy module | [`teleavatar_v1_policy.py`](src/openpi/policies/teleavatar_v1_policy.py) | [`teleavatar_v2_policy.py`](src/openpi/policies/teleavatar_v2_policy.py) | [`teleavatar_v2_ee_policy.py`](src/openpi/policies/teleavatar_v2_ee_policy.py) |
| Clients | [`examples/teleavatar_v1/`](examples/teleavatar_v1/) (ROS2) | [`examples/teleavatar_v2_sdk/`](examples/teleavatar_v2_sdk/) (SDK), [`examples/teleavatar_v2/`](examples/teleavatar_v2/) (ROS2) | [`examples/teleavatar_v2_ee_sdk/`](examples/teleavatar_v2_ee_sdk/) (SDK), [`examples/teleavatar_v2_ee/`](examples/teleavatar_v2_ee/) (ROS2) |
| Dataset conversion | [rosbag_to_dataset_TA1](https://github.com/dexteleop/rosbag_to_dataset_TA1) | [rosbag_to_dataset_TA2](https://github.com/dexteleop/rosbag_to_dataset_TA2) | [rosbag_to_dataset_TA2](https://github.com/dexteleop/rosbag_to_dataset_TA2) |
| Cameras | ROS2 FFMPEGPacket topics (upside-down stereo head + mono wrists, PyAV) | Single H.265 composite stream (SDK via PyAV, or RTP via GStreamer) | Single H.265 composite stream (SDK via PyAV, or RTP via GStreamer) |
| Control | `model_joint_cmd` + `arm_pd_controller` (100 Hz PD relay) | Direct joint targets (+ optional chassis `vx/vy/wz` on SDK) | Direct SE(3) end-effector poses in shoulder frame |
| Gripper mapping | Asymmetric ±7 linear curve | Symmetric piecewise curve (zero crossing at trigger = 0.10) | Normalized trigger directly in `[0, 1]` |

## 📋 System Requirements

Running the models in this repository requires an NVIDIA GPU with at least the following specs. The training script does not currently support multi-node training.

| Mode                | Required VRAM | Example GPU        |
| ------------------- | ------------- | ------------------ |
| Inference           | > 8 GB        | RTX 4090           |
| Fine-tuning (LoRA)  | > 22 GB       | RTX 4090 / A100    |
| Fine-tuning (full)  | > 70 GB       | A100 (80GB) / H100 |

Client-side software dependencies depend on your robot's hardware and software version — see the corresponding deployment README under [Robot Generations](#-robot-generations) for client setup. An NVIDIA GPU is recommended on the client for hardware-accelerated video decoding; see the per-client READMEs for exact decoder options.

## 🔧 Installation

This section sets up the **training and policy-server environment** only (used for computing normalization statistics, fine-tuning, and serving checkpoints over WebSocket). For robot-side client setup, follow the deployment README matching your robot's hardware and software version under [Robot Generations](#-robot-generations).

Clone this repository:

```bash
git clone https://github.com/dexteleop/openpi.git
cd openpi
```

We use [uv](https://docs.astral.sh/uv/) to manage Python dependencies:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or, if you don't have curl, use wget
wget -qO- https://astral.sh/uv/install.sh | sh
```

Once `uv` is installed, run the following to set up the environment:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

Note: `GIT_LFS_SKIP_SMUDGE=1` is required to pull LeRobot as a dependency.

## 🚀 Fine-Tuning

### 1. Download the Base Model

Place `pi0_base` (or `pi05_base`) under `~/.cache/openpi/openpi-assets/checkpoints/` ahead of time. Alternatively, the `weight_loader` can pull it directly from `gs://openpi-assets/...` at training time.

### 2. Convert Teleoperation Data to a LeRobot Dataset

Each generation has its own conversion toolkit for turning rosbags into LeRobot datasets:

- **TeleAvatar V1**: [rosbag_to_dataset_TA1](https://github.com/dexteleop/rosbag_to_dataset_TA1)
- **TeleAvatar V2 (Joint & EE)**: [rosbag_to_dataset_TA2](https://github.com/dexteleop/rosbag_to_dataset_TA2)

The converted dataset must follow the state layout and `action` sequence conventions described in [Data Format (Shared)](#-data-format-shared). Camera keys and resolutions are generation-specific — see the per-generation READMEs.

### 3. Choose and Configure a Training Config

[`src/openpi/training/config.py`](src/openpi/training/config.py) pre-defines training configs for V1 and V2; choose based on your model, action space, and VRAM:

| Config | Base model | Action / State space | Fine-tuning | Deployment client |
| --- | --- | --- | --- | --- |
| `pi0_teleavatar_v2` / `pi05_teleavatar_v2` | π₀ / π₀.₅ | 16D Joint + grippers | Full (bs=64) | `teleavatar_v2_sdk` or `teleavatar_v2` |
| `pi05_teleavatar_v2_chassis` | π₀.₅ | 19D Delta joint + grippers + chassis (trained RTC) | Full (bs=64) | `teleavatar_v2_sdk` (`--enable-chassis`, optional `--rtc`) |
| `pi0_teleavatar_v2_rtc` / `pi05_teleavatar_v2_rtc` | π₀ / π₀.₅ | 16D Joint + grippers (trained RTC) | Full (bs=64) | `teleavatar_v2_sdk` or `teleavatar_v2` (`--rtc`) |
| `pi0_teleavatar_v2_low_mem_finetune` | π₀ | 16D Joint + grippers | LoRA (bs=16) | `teleavatar_v2_sdk` or `teleavatar_v2` |
| `pi0_teleavatar_v2_ee` / `pi05_teleavatar_v2_ee` | π₀ / π₀.₅ | 20D EE pose + grippers (18D state) | Full (bs=64) | `teleavatar_v2_ee_sdk` or `teleavatar_v2_ee` |
| `pi05_teleavatar_v2_ee_rtc` | π₀.₅ | 20D EE pose + grippers (trained RTC) | Full (bs=64) | `teleavatar_v2_ee_sdk` or `teleavatar_v2_ee` (`--rtc`) |
| `pi0_teleavatar_v2_ee_low_mem_finetune` | π₀ | 20D EE pose + grippers | LoRA (bs=16) | `teleavatar_v2_ee_sdk` or `teleavatar_v2_ee` |
| `pi0_teleavatar_v1` / `pi05_teleavatar_v1` / `pi0_teleavatar_v1_low_mem_finetune` | π₀ / π₀.₅ | 16D Joint + grippers | Full / LoRA | `teleavatar_v1` |

Edit the corresponding `TrainConfig` to adjust training parameters. **The one field you MUST edit is `repo_id`** — point it at your converted LeRobot dataset; everything else has working defaults.

**TeleAvatar V1 example** (`pi0_teleavatar_v1`):

```python
TrainConfig(
    name="pi0_teleavatar_v1",
    model=pi0_config.Pi0Config(
        action_dim=32,      # keep 32 to match the pi0_base pretrained weights
        action_horizon=30,  # predict 30 action steps per inference
    ),
    data=LeRobotTeleavatarV1DataConfig(
        repo_id="/data/lerobot/teleavatar_v1_pick_place",  # REQUIRED: your local dataset path
        base_config=DataConfig(
            prompt_from_task=True,   # read language instructions from the LeRobot task
            action_sequence_keys=("action",),
        ),
        use_delta_joint_actions=False,  # absolute joint positions (not deltas)
        rotate_head_camera=True,        # V1 head camera is mounted upside-down
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader(
        "gs://openpi-assets/checkpoints/pi0_base/params"
    ),
    batch_size=64,
    num_train_steps=20_000,
),
```

**TeleAvatar V2 example** (`pi0_teleavatar_v2`):

```python
TrainConfig(
    name="pi0_teleavatar_v2",
    model=pi0_config.Pi0Config(
        action_dim=32,      # keep 32 to match the pi0_base pretrained weights
        action_horizon=30,  # predict 30 action steps per inference
    ),
    data=LeRobotTeleavatarV2DataConfig(
        repo_id="/data/lerobot/teleavatar_v2_pick_place",  # REQUIRED: your local dataset path
        base_config=DataConfig(
            prompt_from_task=True,   # read language instructions from the LeRobot task
            action_sequence_keys=("action",),
        ),
        use_delta_joint_actions=False,  # absolute joint positions (not deltas)
        rotate_head_camera=False,       # V2 head camera is mounted right-side-up
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader(
        "gs://openpi-assets/checkpoints/pi0_base/params"
    ),
    batch_size=64,
    num_train_steps=20_000,
),
```

**Key fields**:

- `repo_id`: Path to your local LeRobot dataset. **This is the required change.**
- `prompt_from_task`: When `True`, the language instruction is injected from the dataset's `meta.tasks` by `task_index`; when `False`, every sample uses a fixed placeholder instruction and the language channel is effectively disabled.
- `rotate_head_camera`: Whether to rotate the head camera 180° before the left-eye crop; must match the camera orientation at data-collection time (V1 upside-down → `True`, V2 right-side-up → `False`; both are pre-configured in the corresponding V1/V2 `TrainConfig` entries).
- `use_delta_joint_actions`: Whether to use delta actions for joint positions (grippers always stay absolute). Default `False`.

Checkpoint location and training behavior can be further controlled via `checkpoint_base_dir`, `overwrite`, `resume`, `wandb_enabled`, etc.

### 4. Compute Normalization Statistics

Before launching training, compute the normalization statistics of the training data. Run the script with the config name you just configured:

```bash
uv run scripts/compute_norm_stats.py --config-name pi0_teleavatar_v2
```

For a single non-EE dataset the script writes `assets/<config_name>/<repo_id>/norm_stats.json`. An absolute repo path stores the file in the dataset directory. Setting `assets.assets_dir` changes the root for both computation and loading. Under an explicit root, local datasets mirror their absolute path without the leading slash unless you specify an asset ID. Multi-dataset runs use their configured asset ID. EE configurations use a schema subdirectory and distinguish local dataset paths by digest. Recompute EE statistics with the matching EE config when migrating a dataset.

Training packages the statistics in the checkpoint's `assets/` directory. The standard training loader requires statistics. A missing-stats message during config construction is followed by an error when the loader starts.

### 5. Launch Training

Start training with the following command (for V1, substitute the corresponding `*_v1` config name):

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi0_teleavatar_v2 --exp-name=my_experiment
```

- `--exp-name`: Experiment name, used to distinguish checkpoint save paths across different runs. With the command above, weights are saved under `<checkpoint_base_dir>/pi0_teleavatar_v2/my_experiment/<step>`.
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`: Lets JAX use up to 90% of GPU memory (default 75%) to maximize VRAM utilization.

Training can be monitored on the Weights & Biases dashboard (requires `wandb_enabled=True`).

## 🎮 Real-Robot Deployment

Deployment uses a **policy server + robot client** architecture: the policy server loads the checkpoint and serves inference over WebSocket, while the robot client collects observations, queries actions, and sends commands to the robot. See the matching client README for concrete deployment steps, safety checks, and troubleshooting:

- **TeleAvatar V2 — Joint SDK**: [examples/teleavatar_v2_sdk/README.md](examples/teleavatar_v2_sdk/README.md)
- **TeleAvatar V2 — EE SDK**: [examples/teleavatar_v2_ee_sdk/README.md](examples/teleavatar_v2_ee_sdk/README.md)
- **TeleAvatar V2 — Joint ROS2**: [examples/teleavatar_v2/README.md](examples/teleavatar_v2/README.md)
- **TeleAvatar V2 — EE ROS2**: [examples/teleavatar_v2_ee/README.md](examples/teleavatar_v2_ee/README.md)
- **TeleAvatar V1 — Joint ROS2**: [examples/teleavatar_v1/README.md](examples/teleavatar_v1/README.md)

By default the control loop blocks for a full inference round trip every `--open-loop-horizon` steps. To query the policy asynchronously instead and splice chunks smoothly, see [Real-Time Chunking](docs/real_time_chunking.md).

> General caveat: at serve time, `--policy.config` must match the training config of the checkpoint — the two generations differ in image cropping and gripper conversion, and using the wrong generation fails silently.

### Inference Optimization

The JAX policy server includes built-in inference optimizations for π₀ / π₀.₅ that work **without retraining**:

**1. Lossless optimizations (enabled by default)**

| Optimization | Env toggle (default `1`) | Description |
| --- | --- | --- |
| Batched SigLIP camera encoding | `OPENPI_STACK_CAMS` | Batches same-shape camera views through SigLIP in a single forward pass. |
| XLA SDPA for Gemma prefill | `OPENPI_GEMMA_SDPA` | Uses `jax.nn.dot_product_attention(..., implementation="xla")` during prefix prefill. |
| Precomputed π₀.₅ adaRMS tables | `OPENPI_PRECOMP_ADARMS` | Hoists timestep adaRMS modulation tables outside the denoising loop. |

Set any variable to `0` if you want to benchmark or compare against the unoptimized baseline.

**2. Optional serving flags (`scripts/serve_policy.py`)**

| Flag | Purpose | Requirements |
| --- | --- | --- |
| `--max-token-len <N>` | Losslessly trims unused zero-padding from prompt + state tokens during prefill (e.g. `96` for 14D Joint π₀.₅, `112` for 18D EE π₀.₅). | Any GPU; make sure `<N>` covers your longest prompt + state tokens. |
| `--paligemma-fp8 {off,mlp,all}` | Post-training **MXFP8 quantization** for PaliGemma-2B prefill weights (`mlp` quantizes FFN layers; `all` also quantizes attention projections). Action Expert and SigLIP stay in BF16. Also configurable via `OPENPI_PALIGEMMA_FP8`. | NVIDIA Blackwell GPU + JAX >= 0.8; full (non-LoRA) checkpoints only. |

Example command combining token trimming and MXFP8 quantization:

```bash
uv run scripts/serve_policy.py \
    --max-token-len 96 \
    --paligemma-fp8 all \
    policy:checkpoint \
    --policy.config=pi05_teleavatar_v2 \
    --policy.dir=<CHECKPOINT_DIR>
```

## 📊 Data Format (Shared)

The conventions below apply to both generations; camera formats and gripper curves differ per generation, see the per-generation READMEs. The implementations live in [`teleavatar_v1_policy.py`](src/openpi/policies/teleavatar_v1_policy.py) and [`teleavatar_v2_policy.py`](src/openpi/policies/teleavatar_v2_policy.py).

### State (`observation/state`)

The proprioceptive state stored in the dataset uses a 48-dim base layout of `[positions (16), velocities (16), efforts (16)]` (identical across both generations); arbitrary extra fields (e.g. end-effector poses, chassis motors) may be appended after it. The model reads fixed indices only, so appended fields are ignored automatically. Each 16-dim block shares the same internal layout:

```
[left arm joints 1-7, left gripper, right arm joints 1-7, right gripper]
```

The model actually uses only the **14 joint-position dims**: left arm positions (7) + right arm positions (7), whose indices are identical in all layouts.

### Action (16-dim)

The `action` sequence in the dataset shares the state layout; 16 dims are extracted at training time. The model outputs 16-dim actions:

```
[left arm joint positions (7), left gripper effort (1), right arm joint positions (7), right gripper effort (1)]
```

Grippers are **force-controlled**: the platform accepts a trigger value in `[0, 1]` and maps it to an effort (Nm) through a curve that **differs between the two generations** (see the per-generation READMEs). At training time, `TeleavatarInputs` applies the inverse of the corresponding curve to convert the dataset's gripper efforts to trigger values; at inference, `TeleavatarOutputs` converts the model output back to efforts, which `sdk_interface` / `ros2_interface` finally converts to trigger values for publishing. **Note**: this conversion happens before dataset norm-stats normalization — if you change this logic, you must re-run `scripts/compute_norm_stats.py`.

## 📄 License

This project is licensed under the Apache License 2.0 — see [LICENSE](LICENSE).

## 🙏 Acknowledgments

Built on [openpi](https://github.com/Physical-Intelligence/openpi) by Physical Intelligence (Apache 2.0).
