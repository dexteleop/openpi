from dataclasses import dataclass
from enum import StrEnum
import logging
from pathlib import Path
import threading
import time
from typing import Literal

import numpy as np

from .contract import validate_chunk
from .gripper import gripper_effort_to_trigger
from .joint_safety import JointGuard
from .joint_safety import JointLimits
from .joint_safety import joints
from .sdk_loader import load_sdk
from .sdk_video_interface import SDKH265VideoInterface

LOGGER = logging.getLogger(__name__)


def fresh_joint_feedback(state, cache, stamp, now, timeout):
    for side, arm in enumerate(state["arm"]):
        joint = arm["joint"]
        if state["fresh_mask"] & (64 << side) and joint["fresh"] and joint["dof"] == 7:
            cache[side] = joint, stamp
    oldest = min((entry[1] for entry in cache if entry is not None), default=stamp)
    if all(entry is not None and 0 <= now - entry[1] <= timeout for entry in cache):
        return [entry[0] for entry in cache], oldest
    return None, oldest


class Phase(StrEnum):
    READ_ONLY = "READ_ONLY"
    ADMITTING = "ADMITTING"
    HOLDING = "HOLDING"
    CONTROLLING = "CONTROLLING"
    LATCHED_STOP = "LATCHED_STOP"


@dataclass
class SDKConnectionConfig:
    address: str = "127.0.0.1"
    listen_port: int = 0
    server_cert: str = ""
    server_key: str = ""
    client_ca: str = ""
    log_dir: str = "/tmp/teleavatar-joint"
    pki_dir: str = "pki"
    tls: str = "mtls"
    cert_environment: str = "TEST"
    platform_code: str = "PC"
    key_path: str = ""
    cert_path: str = ""
    hardware_id: str = ""
    login_url: str = ""
    issue_url: str = ""
    http_timeout_ms: int = 15000

    def _validate_session(self, lease):
        for v in (
            self.control_frequency,
            self.sensor_timeout,
            self.max_sensor_skew,
            self.initial_action_timeout,
            lease,
            self.ready_timeout,
            self.initial_data_timeout,
            self.writer_progress_timeout,
        ):
            if not 0 < v < np.inf:
                raise ValueError("Expected finite positive timing and limits")
        if not 1 <= self.control_frequency <= 200:
            raise ValueError("Control frequency must be in [1, 200] Hz")
        if self.video_decoder not in ("hevc", "hevc_cuvid", "auto") or self.video_queue not in (
            "gop_fifo",
            "latest_keyframe",
        ):
            raise ValueError("Invalid video configuration")
        if not 0 <= self.listen_port <= 65535 or min(self.max_frames, self.max_bytes, self.http_timeout_ms) < 1:
            raise ValueError("Invalid port, queue bounds or HTTP timeout")
        if self.max_source_skew is not None and not 0 < self.max_source_skew < np.inf:
            raise ValueError("Invalid source clock skew bound")
        if not self.allowed_fsm or any(f < 0 or f > 8 or f in (1, 5, 6) for f in self.allowed_fsm):
            raise ValueError("Unsafe dual-arm FSM whitelist")


@dataclass
class JointSDKConfig(SDKConnectionConfig):
    publish: bool = False
    enable_chassis: bool = False
    chassis_limits: tuple[float, float, float] = (0.1, 0.1, 0.2)
    control_frequency: float = 45.0
    sensor_timeout: float = 2.0
    max_sensor_skew: float = 0.3
    max_source_skew: float | None = None
    initial_action_timeout: float = 5.0
    action_lease: float = 2.0
    writer_progress_timeout: float = 0.25
    ready_timeout: float = 8.0
    initial_data_timeout: float = 10.0
    max_joint_vel: float = 7.0
    takeoff_max_vel: float | None = None
    max_step_rad: float = 0.15
    max_takeoff_dev_rad: float = 0.50
    max_command_dev_rad: float = 0.45
    max_tracking_error_rad: float = 0.50
    soft_margin: float = 0.0
    clip_to_limits: bool = True
    hard_limit_tolerance: float = 0.05
    measured_limit_tolerance: float = 0.02
    allowed_fsm: tuple[int, ...] = (0, 4, 7, 8)
    require_authority_flag: bool = False
    layout_version: int | None = None
    resize_images: bool = True
    video_decoder: Literal["hevc", "hevc_cuvid", "auto"] = "auto"
    video_queue: str = "gop_fifo"
    max_frames: int = 16
    max_bytes: int = 16 << 20
    strict_video_continuity: bool = False
    strict_manifest: bool = False
    strict_contract: bool = False
    strict_guards: bool = False

    def validate(self):
        self._validate_session(self.action_lease)
        if len(self.chassis_limits) != 3 or not all(0 < v < np.inf for v in self.chassis_limits):
            raise ValueError("Three finite positive chassis limits required")
        if self.takeoff_max_vel is not None and not 0 < self.takeoff_max_vel <= self.max_joint_vel:
            raise ValueError("Invalid takeoff speed bound")
        if self.hard_limit_tolerance < 0 or self.measured_limit_tolerance < 0:
            raise ValueError("Invalid limit tolerance")
        if self.max_joint_vel / self.control_frequency < self.max_step_rad:
            LOGGER.warning(
                "max_joint_vel / control_frequency (%.4f rad) < max_step_rad (%.4f rad); velocity limit will cap steps",
                self.max_joint_vel / self.control_frequency,
                self.max_step_rad,
            )
        if self.max_tracking_error_rad < self.max_command_dev_rad:
            LOGGER.warning(
                "max_tracking_error_rad (%.4f rad) < max_command_dev_rad (%.4f rad)",
                self.max_tracking_error_rad,
                self.max_command_dev_rad,
            )

    def native_config(self, limits: JointLimits | None = None):
        cfg = {
            "publish": self.publish,
            "chassis": self.enable_chassis,
            "chassis_limits": self.chassis_limits,
            "strict_video_continuity": self.strict_video_continuity,
            "sensor_timeout": self.sensor_timeout,
            "max_vel": self.max_joint_vel,
            "takeoff_vel": self.takeoff_max_vel or self.max_joint_vel,
            "max_step": self.max_step_rad,
            "soft_margin": self.soft_margin,
            "measured_limit_tolerance": self.measured_limit_tolerance,
            "takeoff": self.max_takeoff_dev_rad,
            "command_deviation": self.max_command_dev_rad,
            "tracking": self.max_tracking_error_rad,
            "ramp": 1 / self.control_frequency,
            "lease": self.action_lease,
            "initial_timeout": self.initial_action_timeout,
            "progress_timeout": self.writer_progress_timeout,
            "allowed_fsm": self.allowed_fsm,
            "require_authority_flag": self.require_authority_flag,
            "video_queue": self.video_queue,
            "max_frames": self.max_frames,
            "max_bytes": self.max_bytes,
        }
        if limits is not None:
            cfg["joint_lower"] = limits.lower.tolist()
            cfg["joint_upper"] = limits.upper.tolist()
            cfg["joint_vel_limit"] = limits.velocity.tolist()
        return cfg


class SDKInterface:
    """Shared Horus session, sensor synchronization, confirmed hold and teardown."""

    def __init__(self, config, robot, video, clock, *, state_only):
        self.config = config
        self.clock = clock
        self.robot = robot
        self.video = video
        self.state_only = state_only
        self.phase_lock = threading.Lock()
        self._phase = Phase.READ_ONLY
        self.identity = None
        self.state_epoch = None
        self.sequence = None
        self._last_fresh_ee = None
        self._last_fresh_joint = [None, None]
        self.generation = None
        self.video_generation = None
        self.dry_last = None
        self.first_action = None
        self.last_obs_metrics = None
        self._last_skew_warn = -np.inf
        self.lock = threading.RLock()
        self.stop_lock = threading.Lock()
        self.close_lock = threading.Lock()
        self.shutdown = threading.Event()
        self.watch = None
        self.closed = False
        self.report = None
        self.failure = None

    @property
    def phase(self):
        with self.phase_lock:
            if self.robot.latched():
                self._phase = Phase.LATCHED_STOP
            return self._phase

    @phase.setter
    def phase(self, phase):
        with self.phase_lock:
            if self._phase == Phase.LATCHED_STOP or self.robot.latched():
                self._phase = Phase.LATCHED_STOP
                if phase != Phase.LATCHED_STOP:
                    raise RuntimeError("Output latched during transition")
            else:
                self._phase = phase

    def connect(self):
        c = self.config
        cert = {
            k: getattr(c, k)
            for k in (
                "pki_dir",
                "cert_environment",
                "platform_code",
                "key_path",
                "cert_path",
                "hardware_id",
                "http_timeout_ms",
            )
        }
        for k in ("login_url", "issue_url"):
            if getattr(c, k):
                cert[k] = getattr(c, k)
        if c.tls == "mtls_auto_enroll" and c.cert_environment == "PROD" and not (c.login_url and c.issue_url):
            raise ValueError("PROD enrollment requires explicit PROD login and issue URLs")
        self.robot.connect(
            {
                k: getattr(c, k)
                for k in ("address", "listen_port", "log_dir", "tls", "server_cert", "server_key", "client_ca")
            },
            cert,
        )
        if not self.robot.wait_ready(int(c.ready_timeout * 1000)) and not getattr(c, "observe_only", False):
            raise TimeoutError(f"Session not ready: {self.robot.events()}")
        try:
            s = self.robot.session_info()
        except RuntimeError:
            if not getattr(c, "observe_only", False):
                raise
        else:
            self.identity = (s["generation"], s["session_epoch"])
        if not self.state_only:
            self.video.start()

    def _check_output(self):
        if self.shutdown.is_set() or self.robot.latched():
            cause = self.failure or ", ".join(self.robot.events()) or "session stopped"
            raise RuntimeError(f"Output latched: {cause.removeprefix('Output latched: ')}")

    def _stale_state(self, s, age):
        if self.state_mask == 192:
            return RuntimeError(
                f"Stale joint state (seq={s['seq']}, left_fresh={bool(s['fresh_mask'] & 64)}, "
                f"right_fresh={bool(s['fresh_mask'] & 128)}, age={age:.3f}s)"
            )
        return RuntimeError(f"Stale {self.state_name} state")

    def _state(self, *, motion):
        self._check_output()
        s = self.robot.get_state()
        info = self.robot.session_info()
        now = self.clock()
        if s.get("struct_size") == 0 and not s["recv_mono_s"]:
            raise RuntimeError("No state received")
        state_epoch = s["session_epoch"]
        identity = (info["generation"], info["session_epoch"])
        # The transport can be ready before the first 0x33 supplies its epoch.
        if self.state_epoch is None and self.identity == (info["generation"], 0) and state_epoch == identity[1]:
            self.identity = identity
        if identity != self.identity:
            raise RuntimeError("Session generation/epoch mismatch")
        if state_epoch != 0 and state_epoch != info["session_epoch"]:
            raise RuntimeError("Session generation/epoch mismatch")
        if self.state_epoch is None:
            self.state_epoch = state_epoch
        elif state_epoch != self.state_epoch:
            raise RuntimeError("Session generation/epoch mismatch")
        if info["state"] != 2 or info["arm_dof"] != 7 or info["flags"] & 3 != 3:
            raise RuntimeError(
                f"Dual-arm session unavailable (state={info['state']}, dof={info['arm_dof']}, flags={info['flags']:#x})"
            )
        stamp = s["recv_mono_s"]
        if self.sequence is not None:
            seq, original = self.sequence
            if s["seq"] < seq:
                raise RuntimeError("State sequence regression")
            if s["seq"] == seq:
                stamp = original
        self.sequence = s["seq"], stamp
        if stamp <= 0 or not 0 <= now - stamp <= self.config.sensor_timeout:
            raise self._stale_state(s, now - stamp)
        if motion and (s["fault_active"] or s["machine_error_code"] or s["fsm"] not in self.config.allowed_fsm):
            raise RuntimeError(
                f"Unsafe dual-arm state fsm={s['fsm']} fault={s['fault_active']} error={s['machine_error_code']}"
            )
        if (
            self.config.require_authority_flag
            and self.phase in (Phase.HOLDING, Phase.CONTROLLING)
            and s["authority_active"] != 1
        ):
            raise RuntimeError("Lost dual-arm authority")
        if self.state_mask == 192:
            feedback, stamp = fresh_joint_feedback(s, self._last_fresh_joint, stamp, now, self.config.sensor_timeout)
            if feedback is None:
                raise self._stale_state(s, now - stamp)
            s = {**s, "arm": [{**arm, "joint": joint} for arm, joint in zip(s["arm"], feedback, strict=True)]}
            return s, self._wire_state(s, info, motion), stamp
        if s["fresh_mask"] & self.state_mask == self.state_mask:
            wire = self._wire_state(s, info, motion)
            if self.state_mask == 3:
                self._last_fresh_ee = (wire, stamp)
            return s, wire, stamp
        if self.state_mask == 3 and self._last_fresh_ee is not None:
            if motion and any(a["last_reject"] for a in s["arm"]):
                raise RuntimeError("Arm rejected EE command")
            prev_wire, prev_stamp = self._last_fresh_ee
            if 0 <= now - prev_stamp <= self.config.sensor_timeout:
                return s, prev_wire, prev_stamp
        raise self._stale_state(s, now - stamp)

    def _gop_wait_s(self):
        if self.config.strict_video_continuity:
            return 0.0
        if self.phase in (Phase.HOLDING, Phase.CONTROLLING):
            if getattr(self.config, "enable_chassis", False):
                return 0.0
            return min(0.5, self.config.sensor_timeout / 2)
        return self.config.sensor_timeout

    def _sensors(self, *, images=False, motion=True):
        self._check_output()
        views = frame = None
        if not self.state_only:
            # RGB conversion and GOP waits must stay outside the state/supervisor lock.
            if images:
                views, frame = self.video.images(gop_wait_s=self._gop_wait_s())
            else:
                frame = self.video.metadata(gop_wait_s=self._gop_wait_s())
        with self.lock:
            s, state, stamp = self._state(motion=motion)
            if self.state_only:
                if images:
                    raise RuntimeError("Policy observations require composite video")
                source = self._source_stamps(s)
                if self.config.max_source_skew is not None and (
                    min(source) <= 0 or max(source) - min(source) > self.config.max_source_skew * 1e6
                ):
                    raise RuntimeError("Robot source clock skew exceeded")
                return s, state, None, stamp, None
            if frame["session_epoch"] != s["session_epoch"]:
                raise RuntimeError("Video epoch mismatch")
            version = (frame["stream_generation"], frame["decode_generation"])
            if self.phase == Phase.ADMITTING and self.video_generation is None:
                self.video_generation = version
            if self.video_generation is not None and self.video_generation != version:
                if self.config.strict_video_continuity:
                    raise RuntimeError("Video discontinuity during motion")
                self.video_generation = version
            received = frame["recv_mono_s"]
            observed = min(stamp, received)
            now = self.clock()
            skew = abs(stamp - received)
            if (
                not 0 <= now - received <= self.config.sensor_timeout
                or not 0 <= now - observed <= self.config.sensor_timeout
                or (skew > self.config.max_sensor_skew and getattr(self.config, "strict_guards", True))
            ):
                raise RuntimeError("Sensor age or receive skew exceeded")
            if self.config.max_source_skew is not None:
                source = [frame["timestamp_us"], *self._source_stamps(s)]
                if min(source) <= 0 or max(source) - min(source) > self.config.max_source_skew * 1e6:
                    raise RuntimeError("Robot source clock skew exceeded")
            if skew > self.config.max_sensor_skew and now - self._last_skew_warn >= 2.0:
                self._last_skew_warn = now
                LOGGER.warning(
                    "Sensor receive skew %.1f ms exceeds %.1f ms", skew * 1000, self.config.max_sensor_skew * 1000
                )
            return s, state, views, observed, frame

    def wait_for_initial_data(self):
        end = time.monotonic() + self.config.initial_data_timeout
        while True:
            try:
                return self._sensors(motion=False)[0]
            except RuntimeError:
                if self.robot.latched() or self.video.failure or time.monotonic() >= end:
                    raise
                time.sleep(0.02)

    def _observe(self, *, motion):
        t0 = self.clock()
        s, state, images, observed, frame = self._sensors(images=True, motion=motion)
        t1 = self.clock()
        if frame is not None:
            recv_mono = frame.get("recv_mono_s")
            decoded_mono = frame.get("decoded_mono_s")
            video_stats = getattr(self.video, "stats", None)
            self.last_obs_metrics = {
                "obs_total_ms": round((t1 - t0) * 1000.0, 3),
                "rgb_ms": round(float(video_stats.get("last_rgb_ms", 0.0)), 3)
                if isinstance(video_stats, dict)
                else None,
                "state_seq": int(s.get("seq", 0)),
                "frame_seq": int(frame["seq"]) if "seq" in frame else None,
                "state_age_ms": round((t1 - s["recv_mono_s"]) * 1000.0, 3),
                "image_age_ms": round((t1 - recv_mono) * 1000.0, 3) if recv_mono else None,
                "recv_to_decode_ms": (
                    round((decoded_mono - recv_mono) * 1000.0, 3) if decoded_mono and recv_mono else None
                ),
                "decode_age_ms": round((t1 - decoded_mono) * 1000.0, 3) if decoded_mono else None,
                "state_image_skew_ms": round((s["recv_mono_s"] - recv_mono) * 1000.0, 3) if recv_mono else None,
            }
        return s, state, images, observed, frame

    def get_policy_observation(self, prompt):
        _, state, images, observed, _ = self._observe(motion=self.phase != Phase.READ_ONLY)
        return {
            "observation/state": state.astype(np.float32, copy=False),
            "_ee_observed_at": observed,
            "prompt": prompt,
            **{"observation/images/" + camera: img for camera, img in images.items()},
        }

    def enable_output(self):
        if not self.config.publish or self.phase != Phase.READ_ONLY:
            raise RuntimeError("Admission requires publish and READ_ONLY")
        self.phase = Phase.ADMITTING
        try:
            deadline = self.clock() + self.config.initial_action_timeout
            while True:
                s, _, _, observed, _ = self._sensors()
                now = self.clock()
                try:
                    self.generation = self.robot.admit(
                        self.identity[1],
                        s["seq"],
                        self.identity[0],
                        observed + self.config.sensor_timeout - now,
                        self.video_generation or (0, 0),
                        self.state_only,
                        now,
                    )
                    break
                except RuntimeError as error:
                    if str(error) != "Admission snapshot moved" or self.clock() >= deadline:
                        raise
            last = None
            while self.clock() < deadline:
                last = self._refresh_health()
                if last["seq"] > s["seq"] and self.robot.target_reached() and self.robot.confirm_hold(self.generation):
                    self.phase = Phase.HOLDING
                    self.watch = threading.Thread(target=self._supervise, name="horus-sensor-watch", daemon=True)
                    self.watch.start()
                    return
                time.sleep(0.005)
            raise TimeoutError(
                f"Dual-arm hold admission timed out (seq={last['seq'] if last else None}, "
                f"fsm={last['fsm'] if last else None}, authority={last['authority_active'] if last else None}, "
                f"fault={last['fault_active'] if last else None}, reached={self.robot.target_reached()})"
            )
        except BaseException:
            self.disable_output()
            raise

    def _refresh_health(self):
        s, _, _, observed, _ = self._sensors()
        now = self.clock()
        self.robot.refresh_health(observed + self.config.sensor_timeout - now, self.video_generation or (0, 0), now)
        return s

    def _supervise(self):
        # C++ watchdog already supervises 0x33 state natively at 200 Hz;
        # refresh Python video health at a modest cadence to avoid GIL contention.
        interval = min(0.05, self.config.sensor_timeout / 4)
        while not self.shutdown.wait(interval):
            try:
                self._refresh_health()
            except Exception as exc:
                self.failure = str(exc)
                self.phase = Phase.LATCHED_STOP
                self.robot.request_cancel()
                return

    def wait_for_last_target(self, *, deadline=None):
        if self.config.publish:
            while not self.robot.target_reached():
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Final target timeout")
                self._sensors()
                time.sleep(0.002)

    def disable_output(self):
        with self.stop_lock:
            self.phase = Phase.LATCHED_STOP
            self.shutdown.set()
            if self.report is None or not self.report["complete"]:
                self.report = self.robot.safe_stop()
            return self.report

    def close(self, *, transport_drained=True):
        with self.close_lock:
            if self.closed:
                return self.report
            self.disable_output()
            # Wake native readers first. A decoder/supplier still using this session retains it for a retry.
            try:
                self.video.stop()
                if self.watch:
                    self.watch.join(1.0)
                    if self.watch.is_alive():
                        raise TimeoutError("Sensor supervisor still draining")
                if not self.lock.acquire(timeout=1.0):
                    raise TimeoutError("Observation reader still draining")
                self.lock.release()
            except TimeoutError as error:
                self.report = {**self.report, "complete": False, "errors": [*self.report["errors"], str(error)]}
                return self.report
            if not transport_drained:
                self.report = {
                    **self.report,
                    "complete": False,
                    "errors": [*self.report["errors"], "Transport worker still draining"],
                }
                return self.report
            self.report = self.robot.close()
            self.closed = self.report["complete"]
            return self.report

    def wait_for_probe_image(self):
        end = time.monotonic() + self.config.initial_data_timeout
        while not self.video.failure and not self.robot.latched() and time.monotonic() < end:
            try:
                self.video.metadata()
                return
            except Exception:
                if self.video.failure:
                    return
                time.sleep(0.02)

    def probe(self, screenshot_dir=""):
        errors = []

        def read(name, fn):
            try:
                return fn()
            except Exception as exc:  # Independent raw domains remain useful when a decoder or SDK query fails.
                errors.append(f"{name}: {exc}")
                return None

        session = read("session", self.robot.session_info)
        if session and getattr(self.config, "observe_only", False) and not self.config.publish:
            identity = session["generation"], session["session_epoch"]
            with self.lock:
                if self.identity != identity:
                    self.identity, self.state_epoch, self.sequence, self._last_fresh_ee = identity, None, None, None
                    self._last_fresh_joint = [None, None]
        state = read("state", self.robot.raw_state)
        events = self.robot.events()
        validated = read("observation", lambda: self._observe(motion=False))
        observed = None
        if validated is None:
            images, frame = read("video", self.video.images) or (None, None)
        else:
            _, _, images, observed, frame = validated
        if screenshot_dir and images is not None:
            from PIL import Image

            path = Path(screenshot_dir)
            path.mkdir(parents=True, exist_ok=True)
            for camera, img in images.items():
                Image.fromarray(img).save(path / (camera + ".png"))
        return {
            "observed_at": observed,
            "health_errors": errors,
            "session": session,
            "tls": self.config.tls,
            "cert_environment": self.config.cert_environment,
            "tls_role": "server" if self.config.listen_port else "client",
            "listen": bool(self.config.listen_port),
            "events": events,
            "video_drops": self.robot.video_drops(),
            "state": state,
            "frame": frame,
            "state_age_s": self.clock() - state["recv_mono_s"] if state and state["recv_mono_s"] else None,
            "image_age_s": self.clock() - frame["recv_mono_s"] if frame else None,
            "decode_age_s": self.clock() - frame["decoded_mono_s"] if frame else None,
            "video": self.video.diagnostics(),
            "network_video": read("network_video", self.robot.video_stats),
            "link": read("link", self.robot.link_stats),
        }


class TeleavatarV2JointSDKInterface(SDKInterface):
    def __init__(self, config, *, robot=None, video=None, clock=time.monotonic, joint_only=False):
        config.validate()
        self.joint_only = joint_only
        self.capture_submit = False
        self.accepted_submits = 0
        self.last_submit_context = None
        self._last_chassis_warn = -np.inf
        limits = JointLimits.load(config.soft_margin)
        self.guard = JointGuard(
            limits,
            config.max_joint_vel,
            config.max_step_rad,
            config.max_takeoff_dev_rad,
            config.max_tracking_error_rad,
            config.max_command_dev_rad,
            clip_to_limits=config.clip_to_limits,
            hard_limit_tolerance=config.hard_limit_tolerance,
            measured_limit_tolerance=config.measured_limit_tolerance,
            strict_guards=config.strict_guards,
        )
        robot = (
            robot
            if robot is not None
            else load_sdk(strict_manifest=config.strict_manifest).TaliteClient(
                {**config.native_config(limits), "joint_only": joint_only}
            )
        )
        video = (
            video
            if video is not None
            else SDKH265VideoInterface(
                robot,
                video_decoder=config.video_decoder,
                layout_version=config.layout_version,
                sensor_timeout=config.sensor_timeout,
                resize=config.resize_images,
                keyframes_only=config.video_queue == "latest_keyframe",
            )
        )
        super().__init__(config, robot, video, clock, state_only=joint_only)

    state_mask = 192
    state_name = "joint"

    @staticmethod
    def _source_stamps(s):
        return [s["sample_time_us"], *(a["joint"]["sample_time_us"] for a in s["arm"])]

    def _wire_state(self, s, info, motion):
        state = np.zeros(48, dtype=np.float32)
        for side, arm in enumerate(s["arm"]):
            j = arm["joint"]
            if motion and arm["last_reject"]:
                raise RuntimeError(f"Arm {side} reject={arm['last_reject']} seq={arm['last_reject_cmd_seq']}")
            if (
                motion
                and s["fresh_mask"] & (256 << side)
                and not abs(arm["tracking_error"]) <= self.config.max_tracking_error_rad
            ):
                raise RuntimeError("Reported tracking error")
            for group, field in enumerate(("position", "velocity", "effort")):
                v = np.asarray(j[field])
                if v.shape != (7,) or not np.isfinite(v).all():
                    raise RuntimeError("Invalid arm feedback")
                start = 16 * group + 8 * side
                state[start : start + 7] = v
        if len(s["arm"]) != 2 or not np.isfinite(state).all():
            raise RuntimeError("Invalid bimanual wire state")
        if (
            motion
            and self.config.enable_chassis
            and not (info["flags"] & 4 and s["fresh_mask"] & 32 and s["chassis"]["fresh"])
        ):
            raise RuntimeError("Chassis capability or fresh feedback missing")
        return state

    def _measured_joints(self, s, state):
        if self.config.strict_guards:
            return joints(state)
        # Native bounds use the original double-precision feedback. The policy wire state is float32.
        return np.concatenate([arm["joint"]["position"] for arm in s["arm"]])

    def measured(self):
        s, state, _, stamp, _ = self._sensors()
        return self._measured_joints(s, state), s["seq"], stamp

    def previous(self, measured):
        if self.config.publish and self.phase != Phase.READ_ONLY:
            return np.asarray(self.robot.last_command())
        return self.dry_last if self.dry_last is not None else measured

    def preflight(self, actions):
        try:
            return self._preflight(actions)
        except BaseException:
            if self.config.publish:
                self.disable_output()
            raise

    def _preflight(self, actions):
        measured, _, _ = self.measured()
        previous = self.previous(measured)
        if (
            self.config.takeoff_max_vel is not None
            and self.phase != Phase.CONTROLLING
            and self.dry_last is None
            and np.any(
                np.abs(joints(np.asarray(actions)[0]) - measured)
                > self.config.takeoff_max_vel / self.config.control_frequency
            )
        ):
            raise ValueError("Slow takeoff velocity limit")
        arr = self.guard.preflight(
            actions,
            measured=measured,
            previous=previous,
            dt=1 / self.config.control_frequency,
            chassis=self.config.enable_chassis,
            takeoff=self.first_action is None,
        )
        self._limit_chassis(arr)
        return arr

    def _limit_chassis(self, arr):
        if not self.config.enable_chassis:
            return
        velocity = arr[:, 16:]
        limits = np.asarray(self.config.chassis_limits)
        if np.any(np.abs(velocity) > limits):
            if self.config.strict_guards:
                raise ValueError("Chassis velocity limit")
            np.clip(velocity, -limits, limits, out=velocity)
            now = self.clock()
            if now - self._last_chassis_warn >= 2.0:
                self._last_chassis_warn = now
                LOGGER.warning("Chassis velocity clipped to %s", limits)

    def submit(self, action, observed_at, *, not_before=None):
        try:
            row = validate_chunk(np.asarray(action)[None, :], chassis=self.config.enable_chassis)
            s, state, _, health, frame = self._sensors()
            measured = self._measured_joints(s, state)
            row = self.guard.preflight(
                row,
                measured=measured,
                previous=self.previous(measured),
                dt=1 / self.config.control_frequency,
                chassis=self.config.enable_chassis,
                takeoff=self.first_action is None,
            )
            self._limit_chassis(row)
            q = joints(row[0])
            grip = [gripper_effort_to_trigger(row[0, i]) for i in (7, 15)]
            if self.config.publish and self.phase not in (Phase.HOLDING, Phase.CONTROLLING):
                raise RuntimeError("Policy output outside confirmed hold")
            if not_before is not None:
                delay = not_before - self.clock()
                if delay > 0:
                    time.sleep(delay)
            now = self.clock()
            remaining = min(min(observed_at, health) + self.config.sensor_timeout - now, self.config.action_lease)
            if not (now - observed_at >= 0 and remaining > 0):
                raise RuntimeError("Expired policy observation")
            if self.first_action is None:
                self.first_action = {
                    "takeoff_rad": float(np.max(np.abs(q - measured))),
                    "observation_age_s": now - observed_at,
                    "remaining_s": remaining,
                }
            if not self.config.publish:
                self.dry_last = q.copy()
                if self.capture_submit:
                    self.accepted_submits += 1
            else:
                self.robot.submit(
                    self.generation, q, grip, remaining, now, row[0, 16:] if self.config.enable_chassis else None
                )
                if self.capture_submit:
                    self.accepted_submits += 1
                self.phase = Phase.CONTROLLING
            if self.capture_submit:
                self.last_submit_context = {
                    "action": row[0],
                    "grip_trigger": grip,
                    "state": s,
                    "video": frame,
                    "submit_mono_s": now,
                    "obs_mono_s": observed_at,
                }
            return now
        except BaseException:
            self.disable_output()
            raise
