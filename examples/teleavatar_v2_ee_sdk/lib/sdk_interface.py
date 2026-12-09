"""Bimanual Cartesian policy interface to the Horus 2dev client."""

import dataclasses
import threading
import time
from typing import Literal

import numpy as np

from examples.teleavatar_v2_ee.cartesian_safety import CartesianGuard
from examples.teleavatar_v2_ee.cartesian_safety import CartesianLimits
from examples.teleavatar_v2_ee_sdk.lib.sdk_video_interface import SDKH265VideoInterface
from examples.teleavatar_v2_sdk.lib.sdk_interface import Phase
from examples.teleavatar_v2_sdk.lib.sdk_interface import SDKConnectionConfig
from examples.teleavatar_v2_sdk.lib.sdk_interface import SDKInterface
from examples.teleavatar_v2_sdk.lib.sdk_loader import load_sdk

WRITER_TICK = 0.005


@dataclasses.dataclass
class SDKConfig(SDKConnectionConfig):
    log_dir: str = "/tmp/teleavatar-ee"
    ready_timeout: float = 8.0
    allowed_fsm: tuple[int, ...] = (0, 4, 7, 8)
    require_authority_flag: bool = False
    strict_manifest: bool = False
    strict_video_continuity: bool = False
    video_decoder: Literal["hevc", "hevc_cuvid", "auto"] = "auto"
    video_queue: str = "gop_fifo"
    max_frames: int = 16
    max_bytes: int = 16 << 20
    layout_version: int | None = None
    image_size: int = 224
    limits: CartesianLimits = dataclasses.field(default_factory=CartesianLimits)
    control_frequency: float = 45.0
    interpolate: bool = True
    hold_tolerance_distance: float = 0.05
    hold_tolerance_angle: float = 0.25
    takeoff_distance: float = 0.15
    takeoff_angle: float = 1.0
    measured_workspace_tolerance: float = 0.05
    include_gripper_state: bool = False
    sensor_timeout: float = 1.0
    max_sensor_skew: float = 0.2
    max_source_skew: float | None = None
    initial_data_timeout: float = 30.0
    initial_action_timeout: float = 30.0
    action_timeout: float = 5.0
    writer_progress_timeout: float = 0.25
    publish: bool = False

    def validate(self):
        self._validate_session(self.action_timeout)
        if self.image_size < 0:
            raise ValueError("image_size must be nonnegative")
        if not self.limits.trigger_min <= 0.1 <= self.limits.trigger_max:
            raise ValueError("Trigger range must include the neutral hold trigger 0.10")
        if not all(
            0 < v < np.inf
            for v in (
                self.hold_tolerance_distance,
                self.hold_tolerance_angle,
                self.takeoff_distance,
                self.takeoff_angle,
            )
        ):
            raise ValueError("Invalid EE hold or takeoff tolerance")
        if not 0 <= self.measured_workspace_tolerance < np.inf:
            raise ValueError("Invalid EE measured workspace tolerance")
        CartesianGuard(self.limits)

    def native_config(self, *, pose_only=False):
        fields = (
            "workspace_min",
            "workspace_max",
            "right_to_left_pose",
            "min_separation",
            "separation_margin",
            "max_acceleration",
            "max_angular_acceleration",
            "max_step",
            "max_angle_step",
            "max_speed",
            "max_angular_speed",
            "max_tracking_distance",
            "max_tracking_angle",
            "trigger_min",
            "trigger_max",
        )
        return {
            **{"ee_" + key: getattr(self.limits, key) for key in fields},
            "ee_hold_tolerance_distance": self.hold_tolerance_distance,
            "ee_hold_tolerance_angle": self.hold_tolerance_angle,
            "ee_takeoff_distance": self.takeoff_distance,
            "ee_takeoff_angle": self.takeoff_angle,
            "ee_measured_workspace_tolerance": self.measured_workspace_tolerance,
            "ee_only": True,
            "pose": True,
            # Native joint_only is the shared state-only (video bypass) switch.
            "joint_only": pose_only,
            "ee_interpolate": self.interpolate,
            "publish": self.publish,
            "allowed_fsm": self.allowed_fsm,
            "require_authority_flag": self.require_authority_flag,
            "strict_video_continuity": self.strict_video_continuity,
            "video_queue": self.video_queue,
            "max_frames": self.max_frames,
            "max_bytes": self.max_bytes,
            "sensor_timeout": self.sensor_timeout,
            "tick": WRITER_TICK,
            "ramp": 1 / self.control_frequency,
            "lease": self.action_timeout,
            "initial_timeout": self.initial_action_timeout,
            "progress_timeout": self.writer_progress_timeout,
        }


def pose_action(poses, trigger=0.10):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape != (2, 7):
        raise ValueError("Expected two xyz/xyzw poses")
    return np.column_stack((poses, np.broadcast_to(trigger, 2))).ravel()


def feedback_poses(s):
    poses = [np.concatenate((a["ee"]["position"], a["ee"]["orientation"])) for a in s["arm"]]
    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape != (2, 7) or not np.isfinite(poses).all():
        raise RuntimeError("Invalid bimanual EE feedback")
    norms = np.linalg.norm(poses[:, 3:], axis=1)
    if np.any(np.abs(norms - 1) > 1e-2):
        raise RuntimeError("Invalid measured EE quaternion")
    poses[:, 3:] /= norms[:, None]
    return poses


class TeleavatarV2EESDKInterface(SDKInterface):
    state_mask = 3
    state_name = "EE"

    def __init__(self, config, *, robot=None, video=None, clock=time.monotonic, pose_only=False):
        config.validate()
        self.guard = CartesianGuard(config.limits)
        self.guard_lock = threading.RLock()
        self.last_submission = None
        if robot is None:
            robot = load_sdk(strict_manifest=config.strict_manifest).TaliteClient(
                config.native_config(pose_only=pose_only)
            )
        if video is None:
            video = SDKH265VideoInterface(
                robot,
                video_decoder=config.video_decoder,
                layout_version=config.layout_version,
                image_size=config.image_size,
                sensor_timeout=config.sensor_timeout,
                keyframes_only=config.video_queue == "latest_keyframe",
            )
        super().__init__(config, robot, video, clock, state_only=pose_only)

    @staticmethod
    def _source_stamps(s):
        # talite_pose has no per-arm timestamp. Both fresh bits refer to this state frame.
        return [s["sample_time_us"]]

    def _wire_state(self, s, info, motion):
        poses = feedback_poses(s)
        if motion:
            tol = self.config.measured_workspace_tolerance
            if np.any(poses[:, :3] < self.guard.low - tol) or np.any(poses[:, :3] > self.guard.high + tol):
                raise RuntimeError("Measured EE feedback outside workspace")
            if any(a["last_reject"] for a in s["arm"]):
                raise RuntimeError("Arm rejected EE command")
            self.guard._check_clearance(poses[0, :3], poses[0, :3], poses[1, :3], poses[1, :3])  # noqa: SLF001
        state = np.zeros(62, dtype=np.float64)
        if self.config.include_gripper_state:
            for idx, side in ((7, 0), (15, 1)):
                gripper = s["arm"][side].get("gripper") or {}
                if np.isfinite(gripper.get("position", np.nan)):
                    state[idx] = float(gripper["position"])
        state[48:] = poses.ravel()
        return state

    def measured(self, *, require_source_clock=False):
        s, state, _, observed, _ = self._sensors(motion=self.config.publish)
        if require_source_clock and s["sample_time_us"] <= 0:
            raise RuntimeError("Zeroing requires positive sample_time_us")
        return pose_action(state[48:].reshape(2, 7)), s["seq"], observed

    def sensor_errors(self):
        try:
            self._sensors(motion=self.config.publish or self.phase != Phase.READ_ONLY)
        except (RuntimeError, ValueError) as error:
            return [str(error)]
        return []

    def enable_output(self):
        try:
            with self.guard_lock:
                super().enable_output()
                self.guard.previous = pose_action(self.robot.last_pose_command())
        except BaseException:
            self.disable_output()
            raise

    def _check_takeoff(self, measured, target):
        delta = np.linalg.norm(self.guard.displacement(measured, self.guard.pose(target)), axis=-1)
        if np.any(delta > [self.config.takeoff_distance, self.config.takeoff_angle]):
            raise ValueError("Measured EE takeoff step exceeded")

    def preflight(self, actions):
        try:
            with self.guard_lock:
                measured, _, _ = self.measured()
                self.guard.preflight(actions, measured, 1 / self.config.control_frequency)
                if self.first_action is None and len(actions):
                    self._check_takeoff(measured, actions[0])
        except BaseException:
            self.disable_output()
            raise

    def submit(self, action, observed_at):
        """Submit one policy waypoint against its originating observation timestamp."""
        try:
            if not 0 <= self.clock() - observed_at <= self.config.sensor_timeout:
                raise RuntimeError("Expired or future policy observation")
            valid_until = observed_at + self.config.sensor_timeout
        except BaseException:
            self.disable_output()
            raise
        return self.publish_quaternion_action(action, valid_until=valid_until)

    def publish_quaternion_action(self, action, *, valid_until):
        try:
            with self.guard_lock:
                if self.config.publish and self.phase == Phase.LATCHED_STOP:
                    raise RuntimeError(f"EE output latched: {self.failure or self.robot.events()}")
                if self.config.publish and self.phase not in (Phase.HOLDING, Phase.CONTROLLING):
                    raise RuntimeError("EE output requires confirmed hold")
                measured, _, observed = self.measured()
                period = 1 / self.config.control_frequency
                now = self.clock()
                dt = period if self.last_submission is None else min(period, now - self.last_submission)
                if self.first_action is None:
                    self._check_takeoff(measured, action)
                accepted = self.guard.accept(action, measured, dt)
                if self.config.publish:
                    # A ramp can still be in flight when the next policy waypoint arrives.
                    self.guard.tracking(pose_action(self.robot.last_pose_command()), accepted)
                now = self.clock()
                remaining = min(
                    valid_until - now, observed + self.config.sensor_timeout - now, self.config.action_timeout
                )
                if not np.isfinite(valid_until) or remaining <= 0:
                    raise RuntimeError("Expired policy observation")
                if self.config.publish:
                    arms = accepted.reshape(2, 8)
                    self.robot.submit_pose(self.generation, arms[:, :7], arms[:, 7], remaining, now)
                    self.phase = Phase.CONTROLLING
                if self.first_action is None:
                    self.first_action = accepted.copy()
                self.last_submission = now
                return now
        except BaseException:
            self.disable_output()
            raise
