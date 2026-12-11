"""Decode composite access units on one thread. Frame PTS identifies the original packet."""

from collections import Counter
from collections import deque
from contextlib import nullcontext
from fractions import Fraction
import json
import logging
from numbers import Integral
from pathlib import Path
import re
import threading
import time

import av
import numpy as np
from openpi_client import image_tools
from openpi_client.ee_schema import CAMERA_VIEWS

try:
    import cv2
except ImportError:
    cv2 = None

EYES = {
    "head_right_eye": (160, 0, 1120, 960),
    "head_left_eye": (160, 960, 1120, 1920),
    "right_wrist_left_eye": (0, 1920, 640, 2320),
    "right_wrist_right_eye": (640, 1920, 1280, 2320),
    "left_wrist_left_eye": (0, 2320, 640, 2720),
    "left_wrist_right_eye": (640, 2320, 1280, 2720),
}
VIEWS = CAMERA_VIEWS


def crop_eyes(rgb, views=EYES):
    if rgb.shape != (2720, 1280, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 1280x2720 HWC RGB24")
    return {eye: rgb[y1:y2, x1:x2] for eye in views for x1, y1, x2, y2 in (EYES[eye],)}


def _crop_frame_rgb(frame, views, scratch=None):
    """Crop NV12/YUV420p planes before color conversion to avoid full-frame RGB24 allocation."""
    fmt = getattr(getattr(frame, "format", None), "name", None)
    if cv2 is not None and fmt in ("nv12", "yuv420p") and hasattr(frame, "planes"):
        w_full, h_full = frame.width, frame.height
        if (w_full, h_full) != (1280, 2720):
            raise ValueError("Expected 1280x2720 composite frame")
        planes = frame.planes
        y_plane = np.frombuffer(planes[0], dtype=np.uint8).reshape(h_full, planes[0].line_size)[:, :w_full]
        out = {}
        if fmt == "nv12":
            uv_plane = np.frombuffer(planes[1], dtype=np.uint8).reshape(h_full // 2, planes[1].line_size)[:, :w_full]
            for eye in views:
                x1, y1, x2, y2 = EYES[eye]
                w, h = x2 - x1, y2 - y1
                buf = scratch.get(eye) if scratch is not None else None
                if buf is None or buf.shape != (h * 3 // 2, w):
                    buf = np.empty((h * 3 // 2, w), dtype=np.uint8)
                    if scratch is not None:
                        scratch[eye] = buf
                buf[:h] = y_plane[y1:y2, x1:x2]
                buf[h:] = uv_plane[y1 // 2 : y2 // 2, x1:x2]
                out[eye] = cv2.cvtColor(buf, cv2.COLOR_YUV2RGB_NV12)
            return out
        u_plane = np.frombuffer(planes[1], dtype=np.uint8).reshape(h_full // 2, planes[1].line_size)[:, : w_full // 2]
        v_plane = np.frombuffer(planes[2], dtype=np.uint8).reshape(h_full // 2, planes[2].line_size)[:, : w_full // 2]
        for eye in views:
            x1, y1, x2, y2 = EYES[eye]
            w, h = x2 - x1, y2 - y1
            buf = scratch.get(eye) if scratch is not None else None
            if buf is None or buf.shape != (h * 3 // 2, w):
                buf = np.empty((h * 3 // 2, w), dtype=np.uint8)
                if scratch is not None:
                    scratch[eye] = buf
            buf[:h] = y_plane[y1:y2, x1:x2]
            uv_flat = buf[h:].reshape(-1)
            q = (h // 2) * (w // 2)
            uv_flat[:q] = u_plane[y1 // 2 : y2 // 2, x1 // 2 : x2 // 2].reshape(-1)
            uv_flat[q:] = v_plane[y1 // 2 : y2 // 2, x1 // 2 : x2 // 2].reshape(-1)
            out[eye] = cv2.cvtColor(buf, cv2.COLOR_YUV2RGB_I420)
        return out
    return crop_eyes(frame.to_ndarray(format="rgb24"), views)


def create_decoder(name):
    codec = av.CodecContext.create(name, "r")
    codec.thread_count = 1
    flags = av.codec.context.Flags
    codec.flags |= flags.low_delay if name == "hevc_cuvid" else flags.copy_opaque
    codec.open()
    return codec


class SDKH265VideoInterface:
    def __init__(
        self,
        robot,
        *,
        layout_version=None,
        sensor_timeout=2.0,
        resize=False,
        image_size=224,
        video_decoder="hevc",
        decoder_factory=create_decoder,
        clock=time.monotonic,
        keyframes_only=False,
    ):
        self.robot = robot
        self.expected_layout = layout_version
        self.layout = layout_version
        self.timeout = sensor_timeout
        self.resize = resize
        self.image_size = image_size
        self.factory = decoder_factory
        self.clock = clock
        self.keyframes_only = keyframes_only
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.rgb_lock = threading.Lock()
        self.stopping = threading.Event()
        self.thread = None
        self._last_reset_reason = None
        if video_decoder not in ("hevc", "hevc_cuvid", "auto"):
            raise ValueError("Invalid video decoder")
        self.requested = video_decoder
        self.name = "hevc_cuvid" if video_decoder == "auto" else video_decoder
        self.opened_backend = None
        self.fallback_reason = None
        self.codec = None
        self.pending = {}
        self.last_packet = None
        self.display_pts = None
        self.latest = self.cache = None
        self.generation = 0
        self.stats = Counter()
        self.latencies = deque(maxlen=2048)
        self.decode_stamps = deque(maxlen=128)
        self.failure = None
        self.failure_exc = None
        self.packet_tap = None
        self.last_tap_error = None
        self.trace_path = ""
        self.trace_file = None
        self.traced_drops = deque(maxlen=128)
        self._yuv_scratch = {}

    @property
    def decoder_name(self):
        return self.opened_backend or self.name

    def start(self):
        if self.thread is not None:
            raise RuntimeError("Decoder already started")
        self.thread = threading.Thread(target=self._run, name="joint-hevc", daemon=True)
        self.thread.start()

    def stop(self, timeout=1.0):
        self.stopping.set()
        with self.lock:
            self.cond.notify_all()
        if self.thread:
            self.thread.join(timeout)
            if self.thread.is_alive():
                raise TimeoutError("Decoder still draining")
        if not self.rgb_lock.acquire(timeout=timeout):
            raise TimeoutError("RGB converter still draining")
        self.rgb_lock.release()

    def _reset(self, why):
        with self.lock:
            self.display_pts = None
            self.generation += 1
            self.latest = self.cache = None
            self._last_reset_reason = why
            self.stats[why] += 1
            self.robot.decoder_reset(self.generation)
            self.cond.notify_all()
        self.codec = None
        self.pending.clear()

    def _fallback(self, exc):
        self._reset("hardware_fallbacks")
        self.name = "hevc"
        self.fallback_reason = str(exc)
        logging.getLogger(__name__).warning(
            "auto decoder switching hevc_cuvid -> hevc generation=%d: %s", self.generation, exc
        )

    def _run(self):
        try:
            with Path(self.trace_path).open("w", encoding="utf-8") if self.trace_path else nullcontext() as trace:
                self.trace_file = trace
                while not self.stopping.is_set() and not self.robot.latched():
                    frame = self.robot.take_video_frame(50)
                    if trace is not None:
                        drops = self.robot.video_drops()
                        with self.lock:
                            self.traced_drops.extend(drops)
                        for event in drops:
                            print(json.dumps({"native_drop": event}), file=trace, flush=True)
                    if frame is not None:
                        self.feed(frame)
        except Exception as exc:
            with self.lock:
                self.failure_exc = exc
                self.failure = repr(exc)
                self.cond.notify_all()
            logging.getLogger(__name__).exception("Video decoder worker failed")
        finally:
            self._reset("decoder_exited")
            self.trace_file = None

    def feed(self, f):
        """Single-owner decoder entry. Each packet must be a complete access unit."""
        if self.stopping.is_set():
            return
        if self.layout is not None and f["layout_version"] != self.layout:
            with self.lock:
                self.failure_exc = ValueError(
                    f"Locked layout_version mismatch: expected {self.layout}, got {f['layout_version']}"
                )
                self.failure = repr(self.failure_exc)
                self.stopping.set()
            self._reset("invalid_layout")
            return
        self.stats["packets"] += 1
        now = self.clock()
        seq, epoch, generation = f["seq"], f["session_epoch"], f["stream_generation"]
        if self.last_packet is not None:
            old = self.last_packet
            if (
                (not self.keyframes_only and seq != old["seq"] + 1)
                or seq <= old["seq"]
                or (epoch, generation) != (old["session_epoch"], old["stream_generation"])
            ):
                self._reset("discontinuities")
        self.last_packet = {k: v for k, v in f.items() if k != "data"}
        nals = []
        if self.trace_file is not None or (f["key_frame"] and (self.codec is None or len(self.pending) >= 64)):
            data = f["data"]
            nals = [(data[m.end()] >> 1) & 63 for m in re.finditer(b"\x00\x00\x01", data) if m.end() < len(data)]
            if self.trace_file is not None:
                print(
                    json.dumps(dict(self.last_packet, size=len(data), nal_types=nals)), file=self.trace_file, flush=True
                )
        pts = f.get("timestamp_us")
        if isinstance(pts, bool) or not isinstance(pts, Integral) or not 0 < pts < 2**63 or pts in self.pending:
            self._reset("invalid_or_duplicate_pts")
            return
        pts = int(pts)
        if len(self.pending) >= 64:
            self._reset("pts_overflow")
        if (
            self.codec is None
            and f["key_frame"]
            and not ({32, 33, 34}.issubset(nals) and any(16 <= nal <= 21 for nal in nals))
        ):
            self._reset("missing_random_access_headers")
            return
        if (f["width"], f["height"], f["source"]) != (1280, 2720, 2):
            self._reset("invalid_layout")
            return
        tap = self.packet_tap
        if tap is not None:
            try:
                tap(f)
            except Exception as exc:
                self.stats["packet_tap_errors"] += 1
                self.last_tap_error = repr(exc)
        if self.layout is None:
            self.layout = f["layout_version"]
            logging.getLogger(__name__).info("Locked SDK composite video 1280x2720 layout_version=%s", self.layout)
        if not 0 <= now - f["recv_mono_s"] <= self.timeout:
            self._reset("expired_packets")
            return
        if self.codec is None:
            if not f["key_frame"]:
                self.stats["waiting_for_key"] += 1
                return
            try:
                self.codec = self.factory(self.name)
            except (av.FFmpegError, OSError, ValueError) as exc:
                if self.requested != "auto" or self.name != "hevc_cuvid":
                    self._reset("open_errors")
                    raise
                self._fallback(exc)
                self.codec = self.factory(self.name)
            self.opened_backend = self.name
        packet = av.Packet(f["data"])
        packet.pts = pts
        packet.time_base = Fraction(1, 1_000_000)
        if self.name == "hevc":
            packet.opaque = (self.generation, seq, pts)
        self.pending[pts] = self.last_packet
        try:
            frames = list(self.codec.decode(packet))
        except av.error.InvalidDataError:
            self._reset("invalid_bitstream")
            return
        except (av.FFmpegError, OSError) as exc:
            if (
                self.requested == "auto"
                and self.name == "hevc_cuvid"
                and isinstance(exc, av.error.ExternalError | OSError)
            ):
                self._fallback(exc)
                return
            self._reset("decode_errors")
            raise
        for frame in frames:
            self._decoded(frame)

    def _decoded(self, frame):
        pts = frame.pts
        time_base = getattr(frame, "time_base", None)
        if pts is not None and time_base is not None:
            pts = pts * time_base * 1_000_000
        meta = self.pending.pop(pts, None)
        if meta is None:
            self._reset("unmatched_pts")
            return
        if self.name == "hevc" and frame.opaque != (self.generation, meta["seq"], meta["timestamp_us"]):
            self._reset("opaque_mismatch")
            return
        if self.display_pts is not None and pts <= self.display_pts:
            self._reset("display_pts_regression")
            return
        self.display_pts = pts
        now = self.clock()
        age = now - meta["recv_mono_s"]
        if not 0 <= age <= self.timeout:
            self.stats["expired_output"] += 1
            return
        if frame.is_corrupt or (frame.width, frame.height) != (1280, 2720):
            self._reset("invalid_frame")
            return
        with self.lock:
            if self.latest is not None and self.cache is None:
                self.stats["unconsumed"] += 1
            self.latest = (frame, dict(meta, decoded_mono_s=now, decode_generation=self.generation), self.generation)
            self.cache = None
            self._last_reset_reason = None
            self.stats["decoded"] += 1
            self.latencies.append(age * 1000)
            self.decode_stamps.append(now)
            self.cond.notify_all()

    def _available(self, *, gop_wait_s: float = 0.0):
        waiting_gop = False
        wall_deadline = clock_deadline = 0.0
        last_frame_gen = last_resets = None
        while True:
            if self.failure_exc is not None:
                raise self.failure_exc
            if self.stopping.is_set() or self.latest is None:
                transient_gop = waiting_gop or (
                    gop_wait_s > 0 and self._last_reset_reason == "discontinuities" and self.stats["decoded"] > 0
                )
                if transient_gop and not self.stopping.is_set() and not self.robot.latched():
                    if not waiting_gop:
                        waiting_gop = True
                        budget = min(float(gop_wait_s), float(self.timeout))
                        wall_deadline = time.monotonic() + budget
                        clock_deadline = self.clock() + budget
                    remaining = min(wall_deadline - time.monotonic(), clock_deadline - self.clock())
                    if remaining > 0:
                        self.cond.wait(timeout=min(remaining, 0.05))
                        continue
                    if last_frame_gen is not None and last_resets is not None:
                        raise RuntimeError(
                            f"Native GOP discontinuity (frame_gen={last_frame_gen} != queue_resets={last_resets})"
                        )
                raise RuntimeError(
                    f"No decoded image: {self.failure or 'waiting for keyframe'} "
                    f"(decoder={self.name}, packets={self.stats['packets']}, decoded={self.stats['decoded']}, "
                    f"waiting_for_key={self.stats['waiting_for_key']})"
                )
            frame, meta, generation = self.latest
            now = self.clock()
            age = now - meta["recv_mono_s"]
            if not 0 <= age <= self.timeout:
                raise RuntimeError(f"Expired image (age={age:.3f}s > sensor_timeout={self.timeout:.3f}s)")
            resets = self.robot.queue_stats()["resets"]
            if meta["stream_generation"] != resets:
                if gop_wait_s > 0 and not self.robot.latched():
                    if not waiting_gop:
                        waiting_gop = True
                        budget = min(float(gop_wait_s), float(self.timeout))
                        wall_deadline = time.monotonic() + budget
                        clock_deadline = now + budget
                    last_frame_gen, last_resets = meta["stream_generation"], resets
                    remaining = min(wall_deadline - time.monotonic(), clock_deadline - self.clock())
                    if remaining > 0:
                        self.cond.wait(timeout=min(remaining, 0.05))
                        continue
                raise RuntimeError(
                    f"Native GOP discontinuity (frame_gen={meta['stream_generation']} != queue_resets={resets})"
                )
            return frame, meta, generation

    def metadata(self, *, gop_wait_s: float = 0.0):
        with self.lock:
            return self._available(gop_wait_s=gop_wait_s)[1].copy()

    def images(self, *, gop_wait_s: float = 0.0):
        deadline = self.clock() + gop_wait_s
        wall_deadline = time.monotonic() + gop_wait_s
        with self.rgb_lock:
            while True:
                wait_s = 0.0 if gop_wait_s <= 0 else max(0.0, min(deadline - self.clock(), wall_deadline - time.monotonic()))
                with self.lock:
                    frame, meta, generation = self._available(gop_wait_s=wait_s)
                    if self.cache is not None:
                        return self.cache, meta.copy()
                start = self.clock()
                crops = _crop_frame_rgb(frame, VIEWS.values(), self._yuv_scratch)
                images = {}
                for camera, eye in VIEWS.items():
                    img = (
                        image_tools.resize_with_pad(crops[eye], self.image_size, self.image_size)
                        if self.resize
                        else np.ascontiguousarray(crops[eye])
                    )
                    img.flags.writeable = False
                    images[camera] = img
                with self.lock:
                    now = self.clock()
                    if (
                        self.failure_exc is None
                        and not self.stopping.is_set()
                        and self.latest is not None
                        and generation == self.generation
                        and 0 <= now - meta["recv_mono_s"] <= self.timeout
                        and meta["stream_generation"] == self.robot.queue_stats()["resets"]
                    ):
                        self.stats["rgb_conversions"] += 1
                        self.stats["last_rgb_ms"] = (now - start) * 1000
                        if self.latest[0] is frame:
                            self.cache = images
                        return images, meta.copy()
                    if (
                        gop_wait_s > 0
                        and now < deadline
                        and time.monotonic() < wall_deadline
                        and self.failure_exc is None
                        and not self.stopping.is_set()
                        and not self.robot.latched()
                    ):
                        continue
                    self._available(gop_wait_s=0.0)
                    raise RuntimeError("Image expired during RGB conversion")

    def diagnostics(self):
        with self.lock:
            timestamps = tuple(self.decode_stamps)
            span = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0
            return {
                **self.stats,
                "traced_native_drops": list(self.traced_drops),
                "requested_decoder": self.requested,
                "decoder": self.opened_backend,
                "selected_decoder": self.name,
                "decode_generation": self.generation,
                "fallback_reason": self.fallback_reason,
                "last_packet": self.last_packet,
                "last_tap_error": self.last_tap_error,
                "failure": self.failure,
                "decode_fps": (len(timestamps) - 1) / span if span else 0,
                "queue": self.robot.queue_stats(),
                "latency_samples": len(self.latencies),
                "recv_to_decode_ms_p50_p95_p99_max": (
                    np.percentile(self.latencies, [50, 95, 99, 100]).tolist() if self.latencies else []
                ),
            }
