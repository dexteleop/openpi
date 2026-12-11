"""Asynchronous live capture of accepted control steps, SDK feedback and video packets."""

from collections import deque
from contextlib import ExitStack
from contextlib import suppress
import dataclasses
import logging
import math
from pathlib import Path
import queue
import shutil
import threading
import time
import uuid

import numpy as np

from .rollout_schema import _dataset_info
from .rollout_schema import _dataset_lock
from .rollout_schema import _directory_lock
from .rollout_schema import _dump
from .rollout_schema import _native_schema
from .rollout_schema import _write_json

LOGGER = logging.getLogger(__name__)
MAX_QUEUE_ITEMS = 4096
MAX_VIDEO_BYTES = 64 << 20


@dataclasses.dataclass(frozen=True)
class StepRecord:
    submit_mono_s: float
    obs_mono_s: float
    action: np.ndarray
    grip_trigger: tuple[float, float]
    state: dict
    video: dict | None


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
    import pyarrow.parquet as pq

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
        import pyarrow as pa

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
        self.raw = self.root / "raw" / f"run_{self.meta['run_id'][:12]}"
        self.raw.parent.mkdir(parents=True, exist_ok=True)
        if (self.root / "meta/info.json").exists():
            _dataset_info(self.root, self.fps)
        # Initialize Arrow's optional pandas bridge before connecting, outside live playback.
        pa.array([0])
        interface.video.packet_tap = self.on_video_packet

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
        self.lock.enter_context(_directory_lock(self.raw))
        self.owns_raw = True
        _write_json(self.raw / "rollout_meta.json", self.meta)
        self.interface.robot.start_feedback()
        with self.guard:
            self.meta["live_start_mono_s"] = time.monotonic()
            self.queue.put(("preroll", self.preroll))
            self.preroll = deque()
            self.phase = "live"
        self.thread = threading.Thread(target=self._write, name="rollout-writer", daemon=True)
        self.thread.start()

    def record_step(self, step, mode, record: StepRecord):
        with self.guard:
            self.accepted_steps += 1
            if self.phase == "live":
                if self.queue.qsize() >= MAX_QUEUE_ITEMS:
                    self.step_queue_drops += 1
                else:
                    self.queue.put(("step", (step, mode, record)))

    def _write(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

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
                        step, mode, record = value
                        steps.write(_step_json({"step": step, "mode": mode, **vars(record)}) + "\n")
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
            self.accepted_steps = max(self.accepted_steps, accepted_steps)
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
            with self.guard:
                if self.thread is None or self.thread.ident is None or self.phase == "finished":
                    self.lock.close()
                else:
                    # Keep offline finalize out until the interrupted join's writer actually exits.
                    self.phase = "closing"
                    self.done.set()

    def finalize(self):
        from .lerobot_export import _export_episode

        with _dataset_lock(self.root):
            self.raw = _export_episode(self.root, self.raw.resolve(), self.codec, "auto", keep_raw=self.keep_raw)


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
