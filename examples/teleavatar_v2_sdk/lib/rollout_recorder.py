"""Native Joint SDK rollout capture and offline LeRobot v2.1 export."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from collections import deque
from contextlib import ExitStack
from contextlib import contextmanager
from contextlib import suppress
import dataclasses
import fcntl
from fractions import Fraction
from itertools import islice
import json
import logging
import math
import os
from pathlib import Path
import queue
import shutil
import tempfile
import threading
import time
import uuid

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .gripper import gripper_effort_to_trigger
from .gripper import gripper_trigger_to_effort
from .sdk_video_interface import EYES
from .sdk_video_interface import VIEWS
from .sdk_video_interface import create_decoder

LOGGER = logging.getLogger(__name__)
CODECS = ("auto", "h264_nvenc", "libx264", "hevc_nvenc", "libx265")
COLOR_TAGS = ("color_primaries", "color_trc")
MAX_QUEUE_ITEMS = 4096
MAX_VIDEO_BYTES = 64 << 20
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
CROPS = {"observation.images." + camera: EYES[eye] for camera, eye in VIEWS.items()}
COLUMNS = {
    "observation.state": ("float32", 76),
    "action": ("float32", 76),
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


def _stage_recovered_jsonl(path, raw_dest, count):
    # A committed raw episode must also be readable by a later, strict external import.
    with path.open("rb") as source:
        source.seek(-1, os.SEEK_END)
        if source.read(1) != b"\n":
            source.seek(0)
            with (raw_dest / path.name).open("wb") as dest:
                dest.writelines(islice(source, count))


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
    if pending.exists():
        files = sorted(p for p in pending.rglob("*") if p.is_file())
        for path in sorted(files, key=lambda p: p.name == "info.json"):
            dest = root / path.relative_to(pending)
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.replace(dest)
        shutil.rmtree(pending)


@contextmanager
def _dataset_lock(root, *, shared=False):
    if not shared:
        root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        if not shared:
            _publish_pending(root)
        yield
    finally:
        os.close(fd)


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


def _parameter_sets(data):
    """Copy Annex-B VPS/SPS/PPS, stopping at the first coded slice."""
    prefix = b"\x00\x00\x01"
    sets = {}
    start = data.find(prefix)
    while start >= 0 and start + 3 < len(data):
        nal_type = (data[start + 3] >> 1) & 63
        if nal_type < 32:
            break
        following = data.find(prefix, start + 3)
        if nal_type in (32, 33, 34):
            begin = start - 1 if start and data[start - 1] == 0 else start
            end = len(data) if following < 0 else following - int(data[following - 1] == 0)
            sets[nal_type] = data[begin:end]
        start = following
    return sets


def _merge_native(parts, dest):
    with pq.ParquetWriter(dest, _native_schema()) as out:
        for part in parts:
            out.write_table(pq.ParquetFile(part).read())


def _preroll_data(data, cached):
    present = _parameter_sets(data)
    if cached.keys() <= present.keys():
        return data
    # A PPS references an SPS, which references a VPS. Restore missing sets in decode order.
    for unit in present.values():
        data = data.replace(unit, b"", 1)
    return b"".join(cached[k] for k in sorted(cached)) + data


class RolloutRecorder:
    def __init__(self, args, interface):
        self.interface = interface
        self.root = Path(args.record_rollout)
        self.fps = round(args.control_frequency)
        self.codec = args.rollout_video_codec
        self.keep_raw = args.rollout_keep_raw
        self.meta = {
            "run_id": uuid.uuid4().hex,
            "config": dataclasses.asdict(args),
            "prompt": args.prompt,
            "control_frequency": args.control_frequency,
            "fps": self.fps,
            "status": "recording",
            "writer_error": None,
            "split_stats": {},
        }
        self.phase = "armed"
        self.guard = threading.Lock()
        self.preroll = deque()
        self.parameter_sets = {}
        self.queue = queue.SimpleQueue()
        self.pending_video_bytes = 0
        self.accepted_steps = 0
        self.video_queue_drops = 0
        self.step_queue_drops = 0
        self.feedback_gaps = 0
        self.writer_error = None
        self.done = threading.Event()
        self.thread = None
        self.writer_stopped = False
        self.owns_raw = False
        self.lock = ExitStack()
        try:
            self.lock.enter_context(_dataset_lock(self.root))
            idx = _dataset_info(self.root, self.fps)["total_episodes"]
            self.raw = self.root / "raw" / f"episode_{idx:06d}"
            if self.raw.exists():
                raise FileExistsError(f"Recover the unfinished rollout with finalize: {self.raw}")
            self.raw.parent.mkdir(exist_ok=True)
            # Initialize Arrow's optional pandas bridge before connecting, outside live playback.
            pa.array([0])
            interface.video.packet_tap = self.on_video_packet
        except BaseException:
            self.lock.close()
            raise

    def on_video_packet(self, packet):
        # The SDK gives feed() a new dict with immutable bytes for each AU. Transfer references only.
        size = len(packet["data"])
        with self.guard:
            if self.phase == "armed":
                if packet["key_frame"]:
                    self.parameter_sets.update(_parameter_sets(packet["data"]))
                    self.preroll.clear()
                    self.pending_video_bytes = 0
                elif not self.preroll:
                    return
                if len(self.preroll) >= 256 or self.pending_video_bytes + size > MAX_VIDEO_BYTES:
                    self.preroll.clear()  # An incomplete GOP cannot seed the decoder.
                    self.pending_video_bytes = 0
                    self.video_queue_drops += 1
                    return
                self.preroll.append(packet)
                self.pending_video_bytes += size
            elif self.phase == "live":
                if self.queue.qsize() >= MAX_QUEUE_ITEMS or self.pending_video_bytes + size > MAX_VIDEO_BYTES:
                    self.video_queue_drops += 1
                    return
                self.pending_video_bytes += size
                self.queue.put(("video", packet))

    def start_live(self, server_metadata):
        if self.phase != "armed":
            raise RuntimeError("Rollout is not armed")
        self.meta.update(server_metadata=server_metadata, session_info=self.interface.robot.session_info())
        self.raw.mkdir()
        self.owns_raw = True
        _write_json(self.raw / "rollout_meta.json", self.meta)
        self.interface.robot.start_feedback()
        self.interface.accepted_submits = 0
        self.interface.capture_submit = True
        with self.guard:
            self.meta["live_start_mono_s"] = time.monotonic()
            self.queue.put(("preroll", self.preroll))
            self.preroll = deque()
            self.phase = "live"
        self.thread = threading.Thread(target=self._write, name="rollout-writer", daemon=True)
        self.thread.start()

    def record_step(self, step, mode, context):
        with self.guard:
            self.accepted_steps += 1
            if self.phase == "live":
                if self.queue.qsize() >= MAX_QUEUE_ITEMS:
                    self.step_queue_drops += 1
                else:
                    self.queue.put(("step", (step, mode, context)))

    def _write(self):
        buffered = []
        parts = []
        try:
            schema = _native_schema()
            with ExitStack() as files:
                hevc = files.enter_context((self.raw / "composite.h265").open("wb", buffering=1 << 20))
                packets = files.enter_context(
                    (self.raw / "video_packets.jsonl").open("w", buffering=256 << 10, encoding="utf-8")
                )
                steps = files.enter_context(
                    (self.raw / "steps_raw.jsonl").open("w", buffering=256 << 10, encoding="utf-8")
                )

                def drain(*, flush=False):
                    gap, batch = self.interface.robot.drain_feedback()
                    self.feedback_gaps += int(gap)
                    buffered.extend(batch)
                    if buffered and (flush or len(buffered) >= 512):
                        # Each completed batch has its own Parquet footer, even after SIGKILL.
                        part = self.raw / f"states_native.{len(parts):08d}.parquet"
                        tmp = part.with_suffix(".tmp")
                        pq.write_table(pa.Table.from_pylist(buffered, schema=schema), tmp)
                        tmp.replace(part)
                        parts.append(part)
                        buffered.clear()

                offset = 0
                deadline = time.monotonic()
                while True:
                    now = time.monotonic()
                    if now >= deadline:
                        drain()
                        hevc.flush()
                        packets.flush()
                        steps.flush()
                        deadline = now + 0.045
                    if self.done.is_set() and self.queue.empty():
                        break
                    try:
                        kind, value = self.queue.get(timeout=max(0, deadline - time.monotonic()))
                    except queue.Empty:
                        continue
                    if kind == "step":
                        step, mode, ctx = value
                        steps.write(_step_json({"step": step, "mode": mode, **ctx}) + "\n")
                    else:
                        for packet in value if kind == "preroll" else (value,):
                            data = packet["data"]
                            if kind == "preroll" and offset == 0:
                                data = _preroll_data(data, self.parameter_sets)
                            meta = {k: v for k, v in packet.items() if k != "data"}
                            meta.update(byte_offset=offset, byte_size=len(data), is_preroll=kind == "preroll")
                            offset += hevc.write(data)
                            packets.write(_dump(meta) + "\n")
                            with self.guard:
                                self.pending_video_bytes -= len(packet["data"])
                drain(flush=True)
            native = self.raw / "states_native.parquet"
            if len(parts) == 1:
                parts[0].replace(native)
            else:
                tmp = native.with_suffix(".tmp")
                _merge_native(parts, tmp)
                tmp.replace(native)
                for part in parts:
                    part.unlink()
        except Exception as exc:
            with self.guard:
                self.writer_error = exc
                self.meta.update(writer_error=repr(exc), status="failed")
                _write_json(self.raw / "rollout_meta.json", self.meta)
            LOGGER.exception("Rollout spool failed at %s", self.raw)
        finally:
            with self.guard:
                if self.phase == "closing":
                    self.lock.close()
                self.phase = "finished"

    def stop_live(self, accepted_steps=0):
        with self.guard:
            self.accepted_steps = max(self.accepted_steps, accepted_steps, self.interface.accepted_submits)
            if self.phase in ("armed", "live"):
                self.phase = "stopped"
            self.preroll.clear()
            self.done.set()
            self.meta.update(
                live_end_mono_s=time.monotonic(),
                accepted_steps=self.accepted_steps,
                video_queue_drops=self.video_queue_drops,
                step_queue_drops=self.step_queue_drops,
            )
            if self.owns_raw:
                _write_json(self.raw / "rollout_meta.json", self.meta)
        self.interface.video.packet_tap = None
        self.interface.capture_submit = False
        if self.thread is None or self.thread.ident is None:
            self.writer_stopped = True
        else:
            self.thread.join()
            self.writer_stopped = True
        if self.owns_raw:
            self.meta.update(
                status="failed" if self.writer_error is not None else "stopped",
                feedback_gaps=self.feedback_gaps,
            )
            with suppress(Exception):
                self.meta["link_stats"] = self.interface.robot.link_stats()
            with suppress(Exception):
                self.meta["video_diagnostics"] = self.interface.video.diagnostics()
            _write_json(self.raw / "rollout_meta.json", self.meta)

    def finish_session(self, reports, *, disconnected):
        try:
            if self.owns_raw:
                if self.thread is not None and not self.writer_stopped:
                    raise RuntimeError(f"Rollout writer did not finish cleanly; raw data preserved at {self.raw}")
                self.meta["stop_report"] = reports
                _write_json(self.raw / "rollout_meta.json", self.meta)
                if self.meta["writer_error"]:
                    raise RuntimeError(f"Rollout writer failed at {self.raw}") from self.writer_error
                steps = self.raw / "steps_raw.jsonl"
                if (
                    self.accepted_steps == 0
                    and self.step_queue_drops == 0
                    and (not steps.exists() or steps.stat().st_size == 0)
                ):
                    shutil.rmtree(self.raw)
                elif disconnected:
                    self.finalize()
                else:
                    print(
                        f"Rollout export skipped because session did not disconnect cleanly; "
                        f"raw data preserved at {self.raw}. Export offline with:\n"
                        f"  python -m examples.teleavatar_v2_sdk.lib.rollout_recorder finalize {self.root} {self.raw}"
                    )
        finally:
            self.interface.video.packet_tap = None
            self.interface.capture_submit = False
            with self.guard:
                if self.thread is None or self.thread.ident is None or self.phase == "finished":
                    self.lock.close()
                else:
                    # Keep offline finalize out until the interrupted join's writer actually exits.
                    self.phase = "closing"
                    self.done.set()

    def finalize(self):
        _finalize(self.root, self.raw, self.codec)
        if not self.keep_raw:
            shutil.rmtree(self.raw)


def _step_json(row):
    try:
        return _dump(row)
    except ValueError:
        # Optional sensor fields can carry IEEE NaNs. Native parquet retains them verbatim.
        return _dump(_sanitize_floats(row))


def _sanitize_floats(value):
    if isinstance(value, dict):
        return {k: _sanitize_floats(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_floats(v) for v in value]
    if isinstance(value, np.ndarray | np.generic):
        return _sanitize_floats(value.tolist())
    return None if isinstance(value, float) and not math.isfinite(value) else value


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
    row = np.zeros(76, dtype=np.float32)
    for side, arm in enumerate(state["arm"]):
        base = 8 * side
        for block, field in enumerate(("position", "velocity", "effort")):
            offset = base + block * 16
            row[offset : offset + 7] = arm["joint"][field][:7]
        gripper = arm.get("gripper") or {}
        row[base + 7] = _finite(gripper.get("position"))
        row[base + 39] = _finite(gripper.get("effort"))
        row[48 + side * 7 : 55 + side * 7] = poses[side]
    chassis, lift = state.get("chassis") or {}, state.get("lift") or {}
    row[62:66] = [_finite(x) for x in chassis.get("wheel_velocity", [0] * 4)]
    row[66:68] = [_finite(lift.get(k)) for k in ("position", "velocity")]
    row[73:76] = [_finite(chassis.get(k)) for k in ("target_vx", "target_vy", "target_wz")]
    return row


def pack_action(action, grip_trigger=None):
    action = np.asarray(action, dtype=np.float32)
    if action.shape not in ((16,), (19,)):
        raise ValueError(f"Invalid recorded action shape {action.shape}")
    row = np.zeros(76, dtype=np.float32)
    row[:7], row[8:15] = action[:7], action[8:15]
    if grip_trigger is None:
        grip_trigger = [gripper_effort_to_trigger(float(action[i])) for i in (7, 15)]
    row[39], row[47] = (gripper_trigger_to_effort(t) for t in grip_trigger)
    if len(action) == 19:
        row[73:76] = action[16:]
    return row


def _native_rows(path):
    # Only the EE poses between control ticks are needed for the freshness fallback.
    columns = ["seq", "arm.list.element.ee", "fresh_mask", "session_epoch"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        yield from batch.to_pylist()


def _step_rows(raw, native_path, info, task_index, meta):
    if drops := meta.get("step_queue_drops", 0):
        raise ValueError(f"Dropped {drops} control steps in {raw}")
    native = _native_rows(native_path)
    sample = next(native, None)
    poses = np.zeros((2, 7))
    rows, alignment = [], []
    steps = _jsonlines(raw / "steps_raw.jsonl", allow_truncated_tail=meta.get("status") == "recording")
    for i, record in enumerate(steps):
        step = record.get("step")
        if type(step) is not int or step != i:
            raise ValueError(f"Noncontiguous control steps in {raw}: expected step {i}, found {step}")
        state, video = record["state"], record["video"] or {}
        while (
            sample is not None and sample["session_epoch"] == state["session_epoch"] and sample["seq"] <= state["seq"]
        ):
            _update_poses(sample, poses)
            sample = next(native, None)
        rows.append(
            {
                "observation.state": pack_state(state, poses),
                "action": pack_action(record["action"], record["grip_trigger"]),
                "timestamp": i / info["fps"],
                "frame_index": i,
                "episode_index": info["total_episodes"],
                "index": info["total_frames"] + i,
                "task_index": task_index,
                "observation.state_seq": state["seq"],
                "observation.state_sample_time_us": state["sample_time_us"],
                "observation.state_recv_mono_s": state["recv_mono_s"],
                "observation.fresh_mask": state["fresh_mask"],
                "observation.tracking_error": [_finite(a.get("tracking_error")) for a in state["arm"]],
                "action.gripper_trigger": record["grip_trigger"],
                "action.submit_mono_s": record["submit_mono_s"],
                "action.obs_mono_s": record["obs_mono_s"],
            }
        )
        alignment.append((video, record["submit_mono_s"]))
    if "accepted_steps" in meta and len(rows) != meta["accepted_steps"]:
        raise ValueError(
            f"Recorded {len(rows)} control steps in {raw}, expected {meta['accepted_steps']} accepted steps"
        )
    if not rows:
        raise ValueError("Cannot finalize an empty episode")
    return rows, alignment


def _write_data(path, rows, selected_packets):
    for row, packet in zip(rows, selected_packets, strict=True):
        row["observation.video_seq"] = packet["seq"]
        row["observation.video_timestamp_us"] = packet["timestamp_us"]
        row["observation.video_recv_mono_s"] = packet["recv_mono_s"]
    columns, stats = {}, {}
    for key, (dtype, size) in COLUMNS.items():
        values = np.asarray([row[key] for row in rows], dtype=dtype)
        columns[key] = pa.array(values) if size == 1 else pa.FixedSizeListArray.from_arrays(values.ravel(), size)
        stats[key] = {
            name: np.atleast_1d(reduce(values, axis=0))
            for name, reduce in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))
        }
        stats[key]["count"] = [len(values)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return stats


def _plane(plane):
    return np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)


def _crop_yuv(frame, rect):
    x, y, right, bottom = rect
    out = av.VideoFrame(right - x, bottom - y, "yuv420p")
    out.colorspace, out.color_range = frame.colorspace, frame.color_range
    out.opaque = frame.opaque
    for name in COLOR_TAGS:
        if hasattr(frame, name):
            setattr(out, name, getattr(frame, name))
    _plane(out.planes[0])[: bottom - y, : right - x] = _plane(frame.planes[0])[y:bottom, x:right]
    for channel in (1, 2):
        if frame.format.name == "nv12":
            src = _plane(frame.planes[1])[y // 2 : bottom // 2, x + channel - 1 : right : 2]
        else:
            src = _plane(frame.planes[channel])[y // 2 : bottom // 2, x // 2 : right // 2]
        _plane(out.planes[channel])[: src.shape[0], : src.shape[1]] = src
    return out


def _packet_id(p):
    return p.get("session_epoch"), p.get("stream_generation"), p.get("seq")


def _offline_decoder(name):
    if name != "hevc":
        return create_decoder(name)
    codec = av.CodecContext.create(name, "r")
    codec.thread_type = "AUTO"
    codec.thread_count = 0
    codec.open()
    return codec


def _decode(raw, packets, stats, video_decoder="auto"):
    """Yield the input watermark and each decoded frame's original packet index."""
    backend = "hevc_cuvid" if video_decoder == "auto" else video_decoder
    try:
        decoder = _offline_decoder(backend)
    except (av.FFmpegError, OSError, ValueError) as exc:
        if video_decoder != "auto":
            raise
        stats["decoder_fallback"] = str(exc)
        backend = "hevc"
        decoder = _offline_decoder(backend)
    stats["decoder"] = backend
    pending = {}
    parameter_sets = {}
    waiting = True

    def decode(unit):
        for frame in decoder.decode(unit):
            pts = frame.pts
            if pts is not None and frame.time_base is not None:
                pts = pts * frame.time_base * 1_000_000
            if frame.is_corrupt or (frame.width, frame.height) != (1280, 2720):
                raise ValueError(f"Invalid composite frame at PTS {pts} in {raw}")
            if pts not in pending:
                raise ValueError(f"Decoded HEVC frame with unmatched PTS {pts} in {raw}")
            # PyAV 14 exposes primaries and transfer characteristics only on the decoder.
            frame.opaque = {name: getattr(decoder, name) for name in COLOR_TAGS if not hasattr(frame, name)}
            yield pending.pop(pts), frame

    with (raw / "composite.h265").open("rb", buffering=1 << 20) as source:
        for i, meta in enumerate(packets):
            size = meta["byte_size"]
            if source.tell() != meta["byte_offset"] or len(data := source.read(size)) != size:
                raise ValueError("Composite and packet index disagree")
            parameter_sets.update(_parameter_sets(data))
            if i:
                prev = packets[i - 1]
                if _packet_id(meta) != (*_packet_id(prev)[:2], prev["seq"] + 1):
                    for idx, frame in decode(None):
                        yield i, idx, frame
                    decoder = _offline_decoder(backend)
                    pending.clear()
                    waiting = True
            if meta["key_frame"]:
                if waiting:
                    data = _preroll_data(data, parameter_sets)
                waiting = False
            if not waiting:
                packet = av.Packet(data)
                # A packet index stays unique when delayed frames share a robot timestamp.
                packet.pts = i if backend == "hevc" else meta["timestamp_us"]
                packet.time_base = Fraction(1, 1_000_000)
                pending[packet.pts] = i
                for idx, frame in decode(packet):
                    yield i, idx, frame
            yield i, None, None
        for idx, frame in decode(None):
            yield len(packets), idx, frame


def _ordered_frames(raw, packets, stats, video_decoder):
    # HEVC outputs display order. Restore receive order using packet PTS, including B frames.
    order = sorted(range(len(packets)), key=lambda i: packets[i]["recv_mono_s"])
    frames = {}
    cursor = 0
    for watermark, index, frame in _decode(raw, packets, stats, video_decoder):
        if index is not None:
            frames[index] = frame
        # As in the live decoder, retire missing AUs beyond its 64-packet reorder window.
        while cursor < len(order) and (order[cursor] in frames or order[cursor] + 64 < watermark):
            yield cursor, frames.pop(order[cursor], None)
            cursor += 1
    for rank in range(cursor, len(order)):
        yield rank, frames.pop(order[rank], None)


def _aligned(raw, packets, alignment, stats, video_decoder):
    stats["video_packets"] = len(packets)
    timeline = sorted(packets, key=lambda p: p["recv_mono_s"])
    by_id = {_packet_id(p): rank for rank, p in enumerate(timeline)}
    times = [p["recv_mono_s"] for p in timeline]
    exact_at, fallback_at = defaultdict(list), defaultdict(list)
    ready = []
    for step, (video, submit) in enumerate(alignment):
        exact = by_id.get(_packet_id(video), -1)
        prior = bisect_right(times, submit) - 1
        exact_at[exact].append(step)
        fallback_at[prior].append(step)
        ready.append(max(exact, prior))
    exact_frames, prior_frames = {}, {}
    step = 0
    first = prev = None
    for rank, frame in _ordered_frames(raw, packets, stats, video_decoder):
        if frame is not None:
            prev = (frame, timeline[rank])
            if first is None:
                first = prev
            for idx in exact_at.pop(rank, ()):
                exact_frames[idx] = prev
        if prev is not None:
            for idx in fallback_at.pop(rank, ()):
                prior_frames[idx] = prev
        while first is not None and step < len(ready) and ready[step] <= rank:
            exact = exact_frames.pop(step, None)
            prior = prior_frames.pop(step, None)
            if exact is not None:
                stats["exact"] += 1
                yield exact
            elif prior is not None:
                stats["prior"] += 1
                yield prior
            else:
                stats["nearest"] += 1
                yield first
            step += 1
    if step != len(alignment):
        raise ValueError(f"No decodable composite for {len(alignment) - step} steps in {raw}")


class _VideoStats:
    def __init__(self):
        self.hist = np.zeros((3, 256), dtype=np.int64)
        self.count = 0

    def add(self, frame):
        stride = max(1, max(frame.width, frame.height) // 150)
        if frame.format.name != "rgb24" and frame.color_range:
            rgb = frame.reformat(format="rgb24", src_color_range=frame.color_range).to_ndarray()
        else:
            rgb = frame.to_ndarray(format="rgb24")
        pixels = rgb[::stride, ::stride]
        for c in range(3):
            self.hist[c] += np.bincount(pixels[:, :, c].ravel(), minlength=256)
        self.count += 1

    def result(self):
        values = np.arange(256) / 255.0
        p = self.hist / self.hist.sum(axis=1, keepdims=True)
        mean = p @ values
        stats = {
            "min": values[np.argmax(self.hist != 0, axis=1)],
            "max": values[255 - np.argmax(self.hist[:, ::-1] != 0, axis=1)],
            "mean": mean,
            "std": np.sqrt((p * (values - mean[:, None]) ** 2).sum(axis=1)),
        }
        return {**{k: v.reshape(3, 1, 1) for k, v in stats.items()}, "count": [self.count]}


class _Encoder:
    def __init__(self, files, path, fps, frame, codec):
        self.time_base = Fraction(1, fps)
        self.reason = None
        path.parent.mkdir(parents=True, exist_ok=True)
        if codec == "auto" and "h264_nvenc" not in av.codecs_available:
            self.reason = "FFmpeg was built without h264_nvenc"
            codec = "libx264"
        for self.codec in ("h264_nvenc", "libx264") if codec == "auto" else (codec,):
            self.container = files.enter_context(av.open(str(path), "w", options={"video_track_timescale": str(fps)}))
            try:
                self.stream = self._open(frame, fps)
            except av.FFmpegError as exc:
                if codec != "auto" or self.codec != "h264_nvenc":
                    raise
                self.reason = str(exc)
                self.container.close()
                continue
            self.container.start_encoding()
            break

    def _open(self, frame, fps):
        stream = self.container.add_stream(self.codec, rate=fps)
        stream.width, stream.height = frame.width, frame.height
        stream.pix_fmt = "yuv420p"
        ctx = stream.codec_context
        stream.time_base = ctx.time_base = self.time_base
        ctx.gop_size = 15
        ctx.max_b_frames = 0
        if frame.colorspace != 2:  # AVCOL_SPC_UNSPECIFIED
            ctx.colorspace = frame.colorspace
        if frame.color_range:
            ctx.color_range = frame.color_range
        for name in COLOR_TAGS:
            value = getattr(frame, name, (frame.opaque or {}).get(name, 2))
            if value != 2:  # AVCOL_PRI_UNSPECIFIED / AVCOL_TRC_UNSPECIFIED
                setattr(ctx, name, value)
        if self.codec in ("libx264", "libx265"):
            ctx.options = {"preset": "veryfast", "crf": "18"}
            ctx.thread_count = 0
            if self.codec == "libx265":
                ctx.options["x265-params"] = "log-level=error"
        ctx.open()
        return stream

    def write(self, frame, index):
        if frame is not None:
            frame.pts, frame.time_base = index, self.time_base
        self.container.mux(self.stream.encode(frame))


def _probe_video(path, length, fps):
    with av.open(str(path)) as container:
        s = container.streams.video[0]
        if s.frames != length or s.base_rate != fps:
            raise ValueError(f"Incorrect CFR video at {path}: {s.frames} frames at {s.base_rate} fps")
        return {
            "video.height": s.height,
            "video.width": s.width,
            "video.codec": s.codec.canonical_name,
            "video.pix_fmt": s.pix_fmt,
            "video.is_depth_map": False,
            "video.fps": int(s.base_rate),
            "video.channels": 3,
            "has_audio": bool(container.streams.audio),
        }


def _transcode(raw, packets, alignment, paths, fps, codec, video_decoder):
    length = len(alignment)
    samples = max(min(length, 100), min(int(length**0.75), 10000))
    sampled = set(np.round(np.linspace(0, length - 1, samples)).astype(int))
    accumulators = {k: _VideoStats() for k in paths}
    split = {"exact": 0, "prior": 0, "nearest": 0}
    selected_packets = []
    last_progress = time.monotonic()
    with ExitStack() as files:
        encoders = {}
        last = None
        for i, (frame, packet) in enumerate(_aligned(raw, packets, alignment, split, video_decoder)):
            selected_packets.append(packet)
            if last is not frame:
                last = frame
                yuv = (
                    frame if frame.format.name in ("yuv420p", "yuvj420p", "nv12") else frame.reformat(format="yuv420p")
                )
                crops = {k: _crop_yuv(yuv, rect) for k, rect in CROPS.items()}
            if i == 0:
                encoders = {k: _Encoder(files, p, fps, crops[k], codec) for k, p in paths.items()}
            for k, encoder in encoders.items():
                if i in sampled:
                    accumulators[k].add(crops[k])
                encoder.write(crops[k], i)
            now = time.monotonic()
            if now - last_progress >= 2.0:
                print(f"Finalizing rollout: {i + 1}/{length} frames ({100 * (i + 1) // length}%)", flush=True)
                last_progress = now
        for encoder in encoders.values():
            encoder.write(None, length)
        split["encoders"] = {k: {"codec": enc.codec, "fallback": enc.reason} for k, enc in encoders.items()}
    return selected_packets, split, {k: a.result() for k, a in accumulators.items()}


def _append_metadata(root, staging, name, row=None):
    dest = staging / "meta" / name
    source = root / "meta" / name
    if source.exists():
        shutil.copyfile(source, dest)
    if row is not None:
        with dest.open("a", encoding="utf-8") as out:
            out.write(_dump(row) + "\n")


def _finalize(root, raw, codec, video_decoder="auto"):
    raw = raw.resolve()
    with ExitStack() as locks:
        if raw.parent.name == "raw" and raw.parent.parent != root.resolve():
            locks.enter_context(_dataset_lock(raw.parent.parent, shared=True))
        _export_episode(root, raw, codec, video_decoder)


def _export_episode(root, raw, codec, video_decoder):
    started = time.monotonic()
    meta_path = raw / "rollout_meta.json"
    meta = json.loads(meta_path.read_text())
    if meta["writer_error"]:
        raise ValueError(f"Incomplete raw spool: {meta['writer_error']}")
    recovering = meta.get("status") == "recording"
    fps = meta["fps"]
    info = _dataset_info(root, fps)
    idx = info["total_episodes"]
    canonical = root / "raw" / f"episode_{idx:06d}"
    importing = raw != canonical.resolve()
    if importing:
        if raw.parent == canonical.parent.resolve():
            if "episode_index" in meta and meta["episode_index"] < idx:
                return  # Idempotent offline retry after the commit.
            raise ValueError(f"Expected next raw episode {canonical}")
        if idx and meta.get("run_id"):
            previous = canonical.parent / f"episode_{idx - 1:06d}" / "rollout_meta.json"
            if previous.is_file() and json.loads(previous.read_text()).get("run_id") == meta["run_id"]:
                return
        if canonical.exists():
            raise FileExistsError(f"Unfinished rollout already exists at {canonical}")
    tasks = list(_jsonlines(root / "meta/tasks.jsonl")) if idx else []
    task = next((t["task_index"] for t in tasks if t["task"] == meta["prompt"]), len(tasks))
    chunk = {"episode_chunk": idx // 1000, "episode_index": idx}
    with tempfile.TemporaryDirectory(dir=root, prefix=".rollout-build-") as tmp:
        staging = Path(tmp) / "episode"
        data = staging / DATA_PATH.format(**chunk)
        paths = {k: staging / VIDEO_PATH.format(video_key=k, **chunk) for k in CROPS}
        raw_dest = staging / canonical.relative_to(root)
        native = raw / "states_native.parquet"
        if recovering and not native.exists():
            raw_dest.mkdir(parents=True)
            native = raw_dest / native.name
            _merge_native(sorted(raw.glob("states_native.*.parquet")), native)
        state_rows = pq.ParquetFile(native).metadata.num_rows
        rows, alignment = _step_rows(raw, native, info, task, meta)
        length = len(alignment)
        packets = list(_jsonlines(raw / "video_packets.jsonl", allow_truncated_tail=recovering))
        selected_packets, split_stats, video_stats = _transcode(
            raw, packets, alignment, paths, fps, codec, video_decoder
        )
        stats = _write_data(data, rows, selected_packets)
        for key, path in paths.items():
            probed = _probe_video(path, length, fps)
            if idx and probed != info["features"][key].get("info"):
                raise ValueError(f"Incompatible video info for {key}")
            info["features"][key]["info"] = probed
        new_task = {"task_index": task, "task": meta["prompt"]} if task == len(tasks) else None
        (staging / "meta").mkdir()
        _append_metadata(root, staging, "tasks.jsonl", new_task)
        _append_metadata(
            root, staging, "episodes.jsonl", {"episode_index": idx, "tasks": [meta["prompt"]], "length": length}
        )
        _append_metadata(
            root, staging, "episodes_stats.jsonl", {"episode_index": idx, "stats": {**stats, **video_stats}}
        )
        info.update(
            total_frames=info["total_frames"] + length,
            total_episodes=idx + 1,
            total_tasks=len(tasks) + int(new_task is not None),
            total_videos=(idx + 1) * len(CROPS),
            total_chunks=chunk["episode_chunk"] + 1,
            splits={"train": f"0:{idx + 1}"},
        )
        _write_json(staging / "meta/info.json", info)
        # Publish the imported raw files and export metadata with the finished episode.
        if importing:
            shutil.copytree(raw, raw_dest, dirs_exist_ok=True)
        else:
            raw_dest.mkdir(parents=True, exist_ok=True)
        if recovering:
            _stage_recovered_jsonl(raw / "steps_raw.jsonl", raw_dest, length)
            _stage_recovered_jsonl(raw / "video_packets.jsonl", raw_dest, len(packets))
        status = "recovered" if meta.get("status") in ("recording", "recovered") else "finalized"
        _write_json(
            raw_dest / "rollout_meta.json", {**meta, "status": status, "episode_index": idx, "split_stats": split_stats}
        )
        staging.rename(root / ".rollout-commit")
        _publish_pending(root)
    if recovering:
        print(f"Recovered {length} contiguous control steps from the interrupted capture at {raw}")
    codecs = ", ".join(sorted({e["codec"] for e in split_stats["encoders"].values()}))
    print(
        f"Episode {idx} saved to {root} | {length} steps, {length / fps:.2f} s, "
        f"{state_rows} native states, {split_stats['video_packets']} video packets | "
        f"alignment exact={split_stats['exact']} prior={split_stats['prior']} nearest={split_stats['nearest']} | "
        f"encoder={codecs}, finalized in {time.monotonic() - started:.2f} s"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True).add_parser("finalize")
    sub.add_argument("dataset_dir", type=Path)
    sub.add_argument("raw_episode_dir", type=Path)
    sub.add_argument("--rollout-video-codec", choices=CODECS, default="auto")
    sub.add_argument("--video-decoder", choices=("auto", "hevc_cuvid", "hevc"), default="auto")
    args = parser.parse_args()
    with _dataset_lock(args.dataset_dir):
        _finalize(args.dataset_dir, args.raw_episode_dir, args.rollout_video_codec, args.video_decoder)


if __name__ == "__main__":
    main()
