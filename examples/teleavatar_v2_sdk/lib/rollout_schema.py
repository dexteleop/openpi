"""TeleAvatar's 76-dimensional LeRobot layout and dataset metadata."""

from contextlib import contextmanager
import fcntl
import json
import os
import shutil

import numpy as np

from .gripper import gripper_effort_to_trigger
from .gripper import gripper_trigger_to_effort
from .sdk_video_interface import EYES
from .sdk_video_interface import VIEWS

ROW_WIDTH = 76
JOINT_POSITION = (slice(0, 7), slice(8, 15))
JOINT_VELOCITY = (slice(16, 23), slice(24, 31))
JOINT_EFFORT = (slice(32, 39), slice(40, 47))
GRIPPER_POSITION = (7, 15)
GRIPPER_EFFORT = (39, 47)
EE_POSE = (slice(48, 55), slice(55, 62))
WHEEL_VELOCITY = slice(62, 66)
LIFT = slice(66, 68)
CHASSIS_TARGET = slice(73, 76)
POLICY_CHASSIS = slice(16, 19)

CODECS = ("auto", "h264_nvenc", "libx264", "hevc_nvenc", "libx265")
COLOR_TAGS = ("color_primaries", "color_trc")
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
CROPS = {"observation.images." + camera: EYES[eye] for camera, eye in VIEWS.items()}
COLUMNS = {
    "observation.state": ("float32", ROW_WIDTH),
    "action": ("float32", ROW_WIDTH),
    "timestamp": ("float32", 1),
    **dict.fromkeys(("frame_index", "episode_index", "index", "task_index"), ("int64", 1)),
    "observation.state_seq": ("int64", 1),
    "observation.state_sample_time_us": ("int64", 1),
    "observation.state_recv_mono_s": ("float64", 1),
    "observation.video_seq": ("int64", 1),
    "observation.video_timestamp_us": ("int64", 1),
    "observation.video_recv_mono_s": ("float64", 1),
    "observation.fresh_mask": ("int64", 1),
    "observation.tracking_error": ("float32", 2),
    "action.gripper_trigger": ("float32", 2),
    "action.submit_mono_s": ("float64", 1),
    "action.obs_mono_s": ("float64", 1),
}


def _native_schema():
    import pyarrow as pa

    # Keep the nesting and precision of pybind snapshot(), including the uint64 clocks and sequences.
    u32, u64, f32, f64 = pa.uint32(), pa.uint64(), pa.float32(), pa.float64()
    size = {"struct_size": u32}
    fresh = {**size, "fresh": u32}
    joint = {
        **fresh,
        "dof": u32,
        "sample_time_us": u64,
        **dict.fromkeys(("position", "velocity", "effort"), pa.list_(f64)),
    }
    arm = pa.struct(
        {
            "joint": pa.struct(joint),
            "ee": pa.struct({"position": pa.list_(f64), "orientation": pa.list_(f64)}),
            "gripper": pa.struct({**fresh, "position": f32, "effort": f32}),
            "tracking_error": f32,
            "last_reject": pa.int32(),
            "last_reject_cmd_seq": u64,
        }
    )
    return pa.schema(
        {
            **size,
            "seq": u64,
            "session_epoch": u32,
            "sample_time_us": u64,
            "recv_time_us": u64,
            "recv_mono_s": f64,
            "callback_mono_s": f64,
            "fresh_mask": u32,
            "fsm": pa.int32(),
            "authority_active": u32,
            "fault_active": u32,
            "machine_error_code": pa.int32(),
            "arm": pa.list_(arm),
            "lift": pa.struct({**fresh, "enabled": u32, "position": f32, "velocity": f32}),
            "chassis": pa.struct(
                {
                    **fresh,
                    "enabled": u32,
                    "wheel_velocity": pa.list_(f32),
                    **dict.fromkeys(("target_vx", "target_vy", "target_wz"), f32),
                }
            ),
        }
    )


def _json_value(value):
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


def _dump(value):
    return json.dumps(value, default=_json_value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(_dump(value) + "\n", encoding="utf-8")
    tmp.replace(path)


def _jsonlines(path, *, allow_truncated_tail=False):
    with path.open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if allow_truncated_tail and not line.endswith(b"\n"):
                    return
                raise
            yield row


def _features():
    return {
        **{k: {"dtype": dtype, "shape": [size], "names": None} for k, (dtype, size) in COLUMNS.items()},
        **{
            k: {"dtype": "video", "shape": [y2 - y1, x2 - x1, 3], "names": ["height", "width", "channels"]}
            for k, (x1, y1, x2, y2) in CROPS.items()
        },
    }


def _publish_pending(root):
    # An interrupted multi-file rename is replayable. Publish info.json last.
    pending = root / ".rollout-commit"
    if not pending.exists():
        return None
    # A run marker names the local spool and its final episode index (null means discard).
    move = next(pending.glob("run_*.json"), None)
    info = pending / "meta/info.json"
    for path in sorted(pending.rglob("*")):
        if path.is_file() and path not in (info, move):
            dest = root / path.relative_to(pending)
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.replace(dest)

    source = None
    if move is not None:
        episode = json.loads(move.read_text())
        source = root / "raw" / move.stem
        if episode is not None and source.exists():
            source.rename(source.with_name(f"episode_{episode:06d}"))
    if info.exists():
        info.replace(root / "meta/info.json")
    if source is not None and source.exists():
        shutil.rmtree(source)
    shutil.rmtree(pending)
    return source


@contextmanager
def _directory_lock(path, *, shared=False):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


@contextmanager
def _dataset_lock(root, *, shared=False):
    if not shared:
        root.mkdir(parents=True, exist_ok=True)
    with _directory_lock(root, shared=shared):
        yield None if shared else _publish_pending(root)


def _dataset_info(root, fps):
    expected = {
        "codebase_version": "v2.1",
        "robot_type": "teleavatar_v2",
        "fps": fps,
        "chunks_size": 1000,
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": _features(),
    }
    path = root / "meta/info.json"
    if not path.exists():
        if any((root / name).exists() for name in ("data", "videos", "meta")):
            raise ValueError(f"Missing dataset manifest at {path}")
        return {**expected, "total_episodes": 0, "total_frames": 0, "total_tasks": 0, "total_videos": 0}
    info = json.loads(path.read_text())
    for k, v in expected.items():
        actual = info.get(k)
        if k == "features" and actual:
            actual = {key: {n: val for n, val in ft.items() if n != "info"} for key, ft in actual.items()}
        if actual != v:
            raise ValueError(f"Incompatible LeRobot {k} in {path}")
    return info


def _finite(value):
    return value if value is not None and np.isfinite(value) else 0.0


def _update_poses(state, poses):
    for side, arm in enumerate(state["arm"]):
        ee = arm.get("ee")
        if state["fresh_mask"] & (1 << side) and ee:
            pose = np.asarray([*ee["position"], *ee["orientation"]], dtype=np.float64)
            if pose.shape == (7,) and np.isfinite(pose).all() and np.linalg.norm(pose[3:]) > 1e-6:
                poses[side] = pose


def pack_state(state, poses):
    _update_poses(state, poses)
    row = np.zeros(ROW_WIDTH, dtype=np.float32)
    for side, arm in enumerate(state["arm"]):
        for field, slots in (("position", JOINT_POSITION), ("velocity", JOINT_VELOCITY), ("effort", JOINT_EFFORT)):
            row[slots[side]] = arm["joint"][field][:7]
        gripper = arm.get("gripper") or {}
        row[GRIPPER_POSITION[side]] = _finite(gripper.get("position"))
        row[GRIPPER_EFFORT[side]] = _finite(gripper.get("effort"))
        row[EE_POSE[side]] = poses[side]
    chassis, lift = state.get("chassis") or {}, state.get("lift") or {}
    row[WHEEL_VELOCITY] = [_finite(x) for x in chassis.get("wheel_velocity", [0] * 4)]
    row[LIFT] = [_finite(lift.get(k)) for k in ("position", "velocity")]
    row[CHASSIS_TARGET] = [_finite(chassis.get(k)) for k in ("target_vx", "target_vy", "target_wz")]
    return row


def pack_action(action, grip_trigger=None):
    action = np.asarray(action, dtype=np.float32)
    if action.shape not in ((16,), (19,)):
        raise ValueError(f"Invalid recorded action shape {action.shape}")
    row = np.zeros(ROW_WIDTH, dtype=np.float32)
    for slots in JOINT_POSITION:
        row[slots] = action[slots]
    if grip_trigger is None:
        grip_trigger = [gripper_effort_to_trigger(float(action[i])) for i in GRIPPER_POSITION]
    for index, trigger in zip(GRIPPER_EFFORT, grip_trigger, strict=True):
        row[index] = gripper_trigger_to_effort(trigger)
    if len(action) == 19:
        row[CHASSIS_TARGET] = action[POLICY_CHASSIS]
    return row
