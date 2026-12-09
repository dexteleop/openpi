#!/usr/bin/env python3
"""
Receive a Teleavatar H265 RTP video stream as RGB images.

This mirrors the image-facing part of TeleavatarROS2Interface: decoded frames
are stored in latest_images under a lock, and get_observation() returns image
copies. The interface keeps both the composite frame and six split camera views.
Test-only file writing lives in test.py.
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import logging
import threading
import time
from typing import Dict
from typing import Optional

import numpy as np

try:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import GLib
    from gi.repository import Gst
except ImportError as exc:
    raise RuntimeError(
        "PyGObject/GStreamer Python bindings are required. Install python3-gi "
        "and gir1.2-gstreamer-1.0, or run with a Python that has gi available."
    ) from exc


def _pin_libgcc_unwinder() -> None:
    """Keep libgcc's unwinder ahead of the one GStreamer drags in.

    Gst.init() scans the plugin registry, which loads LLVM's libunwind.so.8 into
    the global symbol scope; its _Unwind_Resume then shadows libgcc's. FastDDS
    throws while opening its shared-memory transport, and unwinding with a
    libunwind resume plus a libgcc personality routine segfaults inside
    rcl_node_init -- so creating any rclpy Node after Gst.init() kills the
    process. Loading libgcc_s globally first keeps that pairing consistent.
    """
    try:
        ctypes.CDLL("libgcc_s.so.1", mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        logging.getLogger(__name__).warning("Could not preload libgcc_s: %s", exc)


_pin_libgcc_unwinder()
Gst.init(None)


TELEAVATAR_SPLIT_REGIONS: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("head_right_eye", (0.1250, 0.0000, 0.8750, 0.3529411765)),
    ("head_left_eye", (0.1250, 0.3529411765, 0.8750, 0.7058823529)),
    ("right_wrist_left_eye", (0.0000, 0.7058823529, 0.5000, 0.8529411765)),
    ("right_wrist_right_eye", (0.5000, 0.7058823529, 1.0000, 0.8529411765)),
    ("left_wrist_left_eye", (0.0000, 0.8529411765, 0.5000, 1.0000)),
    ("left_wrist_right_eye", (0.5000, 0.8529411765, 1.0000, 1.0000)),
)


class RTPH265VideoInterface:
    """Thread-safe image interface backed by a GStreamer RTP/H265 decoder."""

    def __init__(
        self,
        *,
        camera_name: str = "head_camera",
        port: int = 8890,
        payload: int = 96,
        udp_buffer_size: int = 20_000_000,
        decoder: str = "nvh265dec max-display-delay=0",
        log_interval_s: float = 2.0,
        frame_callback: Callable[[np.ndarray, float], None] | None = None,
        packet_stats: bool = True,
    ):
        self.camera_name = camera_name
        self.port = port
        self.payload = payload
        self.udp_buffer_size = udp_buffer_size
        self.decoder = decoder
        self.log_interval_s = log_interval_s
        # Callback timestamps use time.monotonic(); the legacy cache uses wall time.
        # frame_callback receives each owned RGB composite instead of the
        # in-process split cache; keep it short, it runs on the appsink thread.
        self.frame_callback = frame_callback
        self.packet_stats = packet_stats
        self.split_regions = TELEAVATAR_SPLIT_REGIONS
        self.split_image_names = tuple(name for name, _box in self.split_regions)

        self.logger = logging.getLogger(self.__class__.__name__)
        self.lock = threading.Lock()
        self.latest_images: Dict[str, np.ndarray] = {}
        self.image_timestamps: Dict[str, float] = {}

        self._pipeline: Optional[Gst.Pipeline] = None
        self._loop: Optional[GLib.MainLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._first_frame = threading.Event()
        self._eos_or_error = threading.Event()
        self._stop_requested = False

        self._conversion_errors = 0
        self._frame_count = 0
        self._rtp_packet_count = 0
        self.pts_misses = 0
        self._first_encoded_at = None
        self._h265_buffer_count = 0
        self._stats_start_time: Optional[float] = None
        self._last_log_time = time.monotonic()
        self._last_log_frame_count = 0
        # PTS-keyed (not a FIFO deque) so a frame dropped at the leaky appsink can't desync pairing.
        self._decode_start_times: dict[int, float] = {}
        self._latest_decode_latency_ms: Optional[float] = None

    def start(self) -> None:
        """Start receiving images in a background GStreamer thread."""
        if self._thread and self._thread.is_alive():
            return

        self._reset_runtime_state()
        pipeline_description = self._build_pipeline()
        self.logger.info("Starting GStreamer pipeline: %s", pipeline_description)

        pipeline = Gst.parse_launch(pipeline_description)
        if not isinstance(pipeline, Gst.Pipeline):
            raise RuntimeError("GStreamer description did not create a Pipeline")

        appsink = pipeline.get_by_name("decoded_frames")
        if appsink is None:
            raise RuntimeError("Failed to find appsink named decoded_frames")
        appsink.connect("new-sample", self._image_callback)

        rtp_probe = pipeline.get_by_name("rtp_probe")
        if rtp_probe is not None:
            rtp_probe.connect("handoff", self._on_rtp_packet)

        h265_probe = pipeline.get_by_name("h265_probe")
        if h265_probe is not None:
            h265_probe.connect("handoff", self._on_h265_buffer)

        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

        self._pipeline = pipeline
        self._loop = GLib.MainLoop()
        self._first_frame.clear()
        self._eos_or_error.clear()
        self._stop_requested = False

        self._thread = threading.Thread(target=self._run_loop, name="rtp-h265-video", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop receiving images."""
        self._stop_requested = True

        if self._thread is not None:
            # quit() is a no-op on a loop that has not started running yet,
            # so retry until the loop thread actually exits (bounded).
            deadline = time.monotonic() + 2.0
            while self._thread.is_alive() and time.monotonic() < deadline:
                if self._loop is not None and self._loop.is_running():
                    self._loop.quit()
                self._thread.join(timeout=0.1)
            if self._thread.is_alive():
                self.logger.warning("RTP decoder thread did not exit within 2s")

        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None

        self._loop = None
        self.logger.info("Stopped decoder after %d frames", self._frame_count)

    def wait_for_initial_data(self, timeout: float = 10.0) -> bool:
        """Wait for the first decoded image, matching TeleavatarROS2Interface."""
        self.logger.info("Waiting for initial video frame...")
        if self._first_frame.wait(timeout=timeout):
            self.logger.info("Initial video frame received")
            return True

        self.logger.error(
            "Timeout waiting for video after %.1fs: rtp_packets=%s h265_buffers=%d",
            timeout,
            self._rtp_packet_count if self.packet_stats else "probe disabled",
            self._h265_buffer_count,
        )
        return False

    def get_observation(self) -> Optional[dict]:
        """Return current image observation, or None before the first frame."""
        if self.frame_callback is not None:
            raise RuntimeError("Image cache unavailable in frame_callback mode")
        with self.lock:
            if self.camera_name not in self.latest_images:
                return None
            return {"images": {name: image.copy() for name, image in self.latest_images.items()}}

    def get_latest_image(self) -> Optional[np.ndarray]:
        """Return the latest composite RGB image."""
        if self.frame_callback is not None:
            raise RuntimeError("Image cache unavailable in frame_callback mode")
        with self.lock:
            image = self.latest_images.get(self.camera_name)
            return None if image is None else image.copy()

    def get_latest_images(self) -> Dict[str, np.ndarray]:
        """Return all latest images, including the composite and split crops."""
        if self.frame_callback is not None:
            raise RuntimeError("Image cache unavailable in frame_callback mode")
        with self.lock:
            return {name: image.copy() for name, image in self.latest_images.items()}

    def get_latest_images_with_timestamps(self) -> tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """Return latest image copies and their receive timestamps."""
        if self.frame_callback is not None:
            raise RuntimeError("Image cache unavailable in frame_callback mode")
        with self.lock:
            images = {name: image.copy() for name, image in self.latest_images.items()}
            return images, dict(self.image_timestamps)

    def get_image_timestamps(self) -> Dict[str, float]:
        """Return receive timestamps without copying the decoded image buffers."""
        if self.frame_callback is not None:
            raise RuntimeError("Image cache unavailable in frame_callback mode")
        with self.lock:
            return dict(self.image_timestamps)

    def has_initial_frame(self) -> bool:
        return self._first_frame.is_set()

    def stream_ended(self) -> bool:
        """True once the pipeline hit EOS or an unrecoverable error (no new frames will arrive)."""
        return self._eos_or_error.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait for EOS/error. Returns True if the stream ended."""
        return self._eos_or_error.wait(timeout=timeout)

    def _reset_runtime_state(self) -> None:
        self._conversion_errors = 0
        self._frame_count = 0
        self._rtp_packet_count = 0
        self.pts_misses = 0
        self._first_encoded_at = None
        self._h265_buffer_count = 0
        self._stats_start_time = None
        self._last_log_time = time.monotonic()
        self._last_log_frame_count = 0
        self._decode_start_times.clear()
        self._latest_decode_latency_ms = None

    def _build_pipeline(self) -> str:
        caps = (
            "application/x-rtp,"
            "media=video,"
            "clock-rate=90000,"
            "encoding-name=H265,"
            f"payload={self.payload}"
        )
        # The per-packet Python handoff probe is optional: under load it competes
        # with udpsrc for the GIL and can let the socket buffer overflow.
        rtp_probe = "! identity name=rtp_probe signal-handoffs=true silent=true " if self.packet_stats else ""
        decode = (
            f"udpsrc port={self.port} buffer-size={self.udp_buffer_size} caps=\"{caps}\" "
            f"{rtp_probe}"
            "! rtph265depay "
            "! h265parse config-interval=-1 disable-passthrough=true "
            "! video/x-h265,stream-format=byte-stream,alignment=au "
            "! identity name=h265_probe signal-handoffs=true silent=true "
            f"! {self.decoder} "
            # GPU NV12->RGB in CUDA memory + single download; ~3x lower latency than CPU videoconvert.
            "! cudaconvert "
            "! cudadownload "
            "! video/x-raw,format=RGB "
        )
        appsink = (
            "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 "
            "! appsink name=decoded_frames emit-signals=true max-buffers=1 drop=true sync=false"
        )
        return f"{decode} ! {appsink}"

    def _run_loop(self) -> None:
        if self._pipeline is None or self._loop is None:
            raise RuntimeError("Pipeline was not initialized")

        pipeline = self._pipeline
        loop = self._loop
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.logger.error("Failed to set GStreamer pipeline to PLAYING")
            self._eos_or_error.set()
            return

        try:
            # stop() may have been requested before the loop started running;
            # quit() would have been lost, so check the flag first (stop()
            # also keeps retrying quit() until this thread exits).
            if not self._stop_requested:
                loop.run()
        finally:
            pipeline.set_state(Gst.State.NULL)

    def _image_callback(self, sink: Gst.Element) -> Gst.FlowReturn:
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.ERROR
        decoded_at = time.monotonic()
        out_buffer = sample.get_buffer()
        out_pts = out_buffer.pts if out_buffer is not None else Gst.CLOCK_TIME_NONE

        decode_start = self._update_decode_latency(out_pts, decoded_at)
        if self.frame_callback is not None and decode_start is None and self._frame_count:
            self.pts_misses += 1
            if self.pts_misses == 1 or self.pts_misses % 100 == 0:
                self.logger.warning("Dropping unmatched RTP decoded PTS %s (total %d)", out_pts, self.pts_misses)
            return Gst.FlowReturn.OK

        try:
            frame = _sample_to_rgb(sample)
        except Exception:
            self._conversion_errors += 1
            self.logger.exception("Failed to convert decoded sample to RGB (consecutive failures=%d)", self._conversion_errors)
            if self._conversion_errors >= 3:
                self._eos_or_error.set()
                return Gst.FlowReturn.ERROR
            return Gst.FlowReturn.OK

        self._conversion_errors = 0

        if decode_start is None and self._frame_count == 0:
            # Some decoders rewrite the first PTS. The first encoded arrival is
            # a conservative receive time even after a long decoder startup.
            decode_start = self._first_encoded_at
        timestamp = time.time() - (decoded_at - decode_start if decode_start is not None else 0.0)
        if self.frame_callback is not None:
            try:
                self.frame_callback(frame, decode_start if decode_start is not None else decoded_at)
            except Exception:
                self.logger.exception("RTP frame callback failed")
                self._eos_or_error.set()
                return Gst.FlowReturn.ERROR
        else:
            split_frames = self._split_frame(frame)
            with self.lock:
                self.latest_images[self.camera_name] = frame
                self.image_timestamps[self.camera_name] = timestamp
                for name, split_frame in split_frames.items():
                    self.latest_images[name] = split_frame
                    self.image_timestamps[name] = timestamp

        now = time.monotonic()
        self._frame_count += 1
        self._first_frame.set()
        self._log_stats(frame, now)
        return Gst.FlowReturn.OK

    def _on_rtp_packet(self, _identity: Gst.Element, _buffer: Gst.Buffer) -> None:
        self._rtp_packet_count += 1

    def _on_h265_buffer(self, _identity: Gst.Element, buffer: Gst.Buffer) -> None:
        received_at = time.monotonic()
        if self._first_encoded_at is None:
            self._first_encoded_at = received_at
        self._h265_buffer_count += 1
        pts = buffer.pts
        if pts != Gst.CLOCK_TIME_NONE:
            self._decode_start_times[pts] = received_at
            # evict oldest; entries for dropped frames are never popped
            while len(self._decode_start_times) > 512:
                del self._decode_start_times[next(iter(self._decode_start_times))]

    def _update_decode_latency(self, pts: int, decoded_at: float) -> float | None:
        start = self._decode_start_times.pop(pts, None)
        if start is not None:
            self._latest_decode_latency_ms = max(0.0, (decoded_at - start) * 1000.0)
        return start

    def _split_frame(self, frame: np.ndarray) -> Dict[str, np.ndarray]:
        height, width = frame.shape[:2]
        crops: Dict[str, np.ndarray] = {}
        for name, box in self.split_regions:
            x1, y1, x2, y2 = _normalized_box_to_pixels(box, width, height)
            if x2 > x1 and y2 > y1:
                crops[name] = frame[y1:y2, x1:x2].copy()
        return crops

    def _log_stats(self, frame: np.ndarray, now: float) -> None:
        if self._stats_start_time is None:
            self._stats_start_time = now
            self._last_log_time = now
            self._last_log_frame_count = self._frame_count
            return

        elapsed = now - self._last_log_time
        if elapsed < self.log_interval_s:
            return

        frames_since_last_log = self._frame_count - self._last_log_frame_count
        interval_fps = frames_since_last_log / elapsed if elapsed > 0.0 else 0.0
        overall_elapsed = now - self._stats_start_time
        overall_fps = (self._frame_count - 1) / overall_elapsed if overall_elapsed > 0.0 else 0.0
        self._last_log_time = now
        self._last_log_frame_count = self._frame_count

        latency = "n/a" if self._latest_decode_latency_ms is None else f"{self._latest_decode_latency_ms:.1f} ms"
        self.logger.info(
            "camera=%s frames=%d rtp_packets=%s h265_buffers=%d shape=%s fps=%.2f "
            "overall_fps=%.2f decode_latency=%s",
            self.camera_name,
            self._frame_count,
            self._rtp_packet_count if self.packet_stats else "probe disabled",
            self._h265_buffer_count,
            tuple(frame.shape),
            interval_fps,
            overall_fps,
            latency,
        )

    def _on_bus_message(self, _bus: Gst.Bus, message: Gst.Message) -> None:
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            self.logger.error("GStreamer error from %s: %s", message.src.get_name(), error)
            if debug:
                self.logger.error("GStreamer debug info: %s", debug)
            self._eos_or_error.set()
            if self._loop is not None:
                self._loop.quit()
        elif message.type == Gst.MessageType.EOS:
            self._eos_or_error.set()
            if self._loop is not None:
                self._loop.quit()


def _sample_to_rgb(sample: Gst.Sample) -> np.ndarray:
    caps = sample.get_caps()
    if caps is None or caps.get_size() == 0:
        raise RuntimeError("Decoded sample has no caps")

    structure = caps.get_structure(0)
    width = int(structure.get_value("width"))
    height = int(structure.get_value("height"))
    if structure.get_value("format") != "RGB":
        raise RuntimeError(f"Expected RGB sample, got {structure.get_value('format')}")

    buffer = sample.get_buffer()
    if buffer is None:
        raise RuntimeError("Decoded sample has no buffer")

    ok, map_info = buffer.map(Gst.MapFlags.READ)
    if not ok:
        raise RuntimeError("Failed to map decoded frame buffer")

    try:
        row_bytes = width * 3
        raw = np.frombuffer(map_info.data, dtype=np.uint8)
        stride = raw.size // height if raw.size % height == 0 and raw.size // height >= row_bytes else row_bytes
        return raw[: height * stride].reshape((height, stride))[:, :row_bytes].reshape((height, width, 3)).copy()
    finally:
        buffer.unmap(map_info)


def _normalized_box_to_pixels(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        max(0, min(width, round(x1 * width))),
        max(0, min(height, round(y1 * height))),
        max(0, min(width, round(x2 * width))),
        max(0, min(height, round(y2 * height))),
    )
