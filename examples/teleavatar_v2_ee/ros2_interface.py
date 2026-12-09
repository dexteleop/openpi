#!/usr/bin/env python3
"""ROS2/RTP interface for bimanual TeleAvatar V2 end-effector control."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import pathlib
import sys
from threading import Event
from threading import Lock
import time

from geometry_msgs.msg import Pose
import numpy as np
from openpi_client.ee_geometry import _matrix_to_quaternion  # noqa: F401
from openpi_client.ee_geometry import _rot6d_to_quaternion  # noqa: F401
from openpi_client.ee_schema import CAMERA_VIEWS as _POLICY_TO_RTP_VIEW
import rclpy
from rclpy.clock import Clock
from rclpy.clock import ClockType
from rclpy.node import Node
from std_msgs.msg import Float32

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.teleavatar_v2_ee.cartesian_safety import CartesianGuard  # noqa: E402
from examples.teleavatar_v2_ee.cartesian_safety import CartesianLimits  # noqa: E402
from examples.teleavatar_v2_ee.policy_video import PolicyVideo  # noqa: E402
from examples.teleavatar_v2_ee.se3_trajectory import SE3Interpolator  # noqa: E402

_EE_STATE_OFFSET = {"left": 48, "right": 55}


def _pose_to_array(pose: Pose) -> np.ndarray:
    return np.array(
        [
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ],
        dtype=np.float32,
    )


class TeleavatarV2EEInterface(Node):
    """Collect bimanual EE observations and publish platform API commands.

    The observation carries the two measured EE poses only; like the
    joint-space client, it leaves the raw gripper entries at 0 (the EE policy
    state has no gripper, and this API reports no gripper position).

    With interpolation enabled, Pose targets are handed to a command-side SE(3)
    interpolator and republished by a timer at ``interp_frequency``. The
    hardware controller remains unchanged.
    """

    def __init__(
        self,
        *,
        rtp_port: int = 8890,
        rtp_payload: int = 96,
        rtp_decoder: str = "nvh265dec max-display-delay=0",
        sensor_timeout: float = 1.0,
        max_sensor_skew: float = 0.2,
        action_timeout: float = 1.0,
        limits: CartesianLimits | None = None,
        control_frequency: float = 45.0,
        interp_frequency: float = 200.0,
        interpolate: bool = True,
        interpolate_gripper: bool = True,
        camera_views: dict[str, str] | None = None,
        node_name: str = "teleavatar_v2_ee_openpi_interface",
    ) -> None:
        super().__init__(node_name)
        if not all(
            np.isfinite(v) and v > 0
            for v in (action_timeout, max_sensor_skew, sensor_timeout, control_frequency, interp_frequency)
        ):
            raise ValueError("Rates and watchdog timeouts must be positive and finite")
        self._limits = CartesianLimits() if limits is None else limits
        self._targets = self._sent = None
        self._target_at = self._sent_at = None
        self._action_timeout = action_timeout
        self._fault = None
        self._valid_until = None
        self._target_sent = Event()
        self.max_sensor_skew = max_sensor_skew
        self.sensor_timeout = float(sensor_timeout)
        self._camera_views = dict(_POLICY_TO_RTP_VIEW if camera_views is None else camera_views)
        self._lock = Lock()
        self._latest_poses: dict[str, Pose] = {}
        self._pose_timestamps: dict[str, float] = {}
        self._cmd_lock = Lock()
        self._publish_lock = Lock()
        self._output_enabled = False
        self._disable_pending = False
        self._interpolate = bool(interpolate)
        self._ctrl_period = 1.0 / float(control_frequency)
        self._interp_period = 1.0 / float(interp_frequency)
        self._trajectory = SE3Interpolator(duration=self._ctrl_period, interpolate_gripper=interpolate_gripper)
        self._last_cmd_action: np.ndarray | None = None
        self._have_target = False
        self._target_generation = 0
        self._enable_counter = 0

        # RTP reception/decoding and 224x224 model-input preparation run in a
        # spawned process, so ROS callbacks and inference cannot starve udpsrc.
        self._video = PolicyVideo(
            port=rtp_port,
            payload=rtp_payload,
            decoder=rtp_decoder,
            views=tuple(self._camera_views.values()),
        )
        try:
            self._video.start()

            self._pose_topics = {arm: f"/{arm}_arm/current_ee_pose" for arm in ("left", "right")}
            self._pose_publishers = {
                arm: self.create_publisher(Pose, f"/api/{arm}_arm/target_pose", 10) for arm in ("left", "right")
            }
            self._gripper_publishers = {
                arm: self.create_publisher(Float32, f"/api/{arm}_gripper/cmd", 10) for arm in ("left", "right")
            }
            self._enable_publisher = self.create_publisher(Float32, "/api/fsm/enable", 10)
            for arm in ("left", "right"):
                self.create_subscription(
                    Pose,
                    self._pose_topics[arm],
                    self._pose_callback(arm),
                    1,
                )
            self._interp_timer = self.create_timer(
                self._interp_period, self._interp_publish, clock=Clock(clock_type=ClockType.STEADY_TIME)
            )

            self.get_logger().info(
                f"Bimanual EE interface ready: poses={list(self._pose_topics.values())}, RTP=udp/{rtp_port}"
            )
            if self._interpolate:
                self.get_logger().info(
                    f"Pose interpolation ON: {control_frequency:.1f} Hz targets -> {interp_frequency:.1f} Hz publish "
                    f"(lerp/slerp over one {self._ctrl_period * 1000.0:.1f} ms control period, "
                    f"FSM heartbeat about {interp_frequency / 4.0:.1f} Hz)."
                )
            else:
                self.get_logger().info(
                    f"Pose interpolation OFF: publishing targets directly at about {control_frequency:.1f} Hz "
                    "(FSM heartbeat every 4 commands)"
                )
        except BaseException:
            self._video.stop()
            super().destroy_node()
            raise

    def _pose_callback(self, arm: str) -> Callable[[Pose], None]:
        # rclpy distinguishes a one-message callback from (message, MessageInfo).
        def callback(message: Pose) -> None:
            self._on_pose(message, arm)

        return callback

    def _on_pose(self, message: Pose, arm: str) -> None:
        pose = _pose_to_array(message)
        quaternion_norm = float(np.linalg.norm(pose[3:7]))
        if not np.all(np.isfinite(pose)) or not np.isfinite(quaternion_norm) or quaternion_norm < 1e-6:
            with self._lock:
                self._pose_timestamps.pop(arm, None)
            message = f"Rejected invalid {arm} current end-effector pose"
            with self._cmd_lock:
                active = self._have_target
            if active:
                self._trip(ValueError(message))
            else:
                self.get_logger().error(message, throttle_duration_sec=1.0)
            return
        with self._lock:
            self._latest_poses[arm] = message
            self._pose_timestamps[arm] = time.monotonic()

    def sensor_errors(self) -> list[str]:
        """Return missing/stale input descriptions without copying video frames."""
        now = time.monotonic()
        errors = [self._fault] if self._fault else []
        if self._video.stream_ended():
            errors.append("RTP pipeline stopped")

        timestamps = self._video.get_image_timestamps()
        for view in self._camera_views.values():
            timestamp = timestamps.get(view)
            if timestamp is None:
                errors.append(f"video:{view} missing")
            elif not np.isfinite(timestamp) or now - timestamp > self.sensor_timeout:
                errors.append(f"video:{view} stale ({now - timestamp:.2f}s)")

        with self._lock:
            pose_timestamps = dict(self._pose_timestamps)
        for arm, topic in self._pose_topics.items():
            pose_timestamp = pose_timestamps.get(arm)
            if pose_timestamp is None:
                errors.append(f"pose:{topic} missing")
            elif not np.isfinite(pose_timestamp) or now - pose_timestamp > self.sensor_timeout:
                errors.append(f"pose:{topic} stale ({now - pose_timestamp:.2f}s)")
        return errors

    def wait_for_initial_data(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        next_log = 0.0
        while time.monotonic() < deadline:
            errors = self.sensor_errors()
            if not errors:
                self.get_logger().info("RTP views and current end-effector pose received")
                return True
            if time.monotonic() >= next_log:
                self.get_logger().info("Waiting for inputs: " + "; ".join(errors))
                next_log = time.monotonic() + 2.0
            time.sleep(0.05)
        self.get_logger().error("Timed out waiting for inputs: " + "; ".join(self.sensor_errors()))
        return False

    def get_policy_observation(self, prompt: str) -> dict:
        errors = self.sensor_errors()
        if errors:
            raise RuntimeError("Observation unavailable: " + "; ".join(errors))

        images, timestamps = self._video.get_latest_images_with_timestamps()
        with self._lock:
            poses = dict(self._latest_poses)
            stamps = [
                *(self._pose_timestamps[arm] for arm in self._pose_topics),
                *(timestamps[view] for view in self._camera_views.values()),
            ]
        observed_at = min(stamps)
        if not np.isfinite(stamps).all() or max(stamps) - observed_at > self.max_sensor_skew:
            raise RuntimeError("Copied EE observation timestamps exceed allowed skew")
        if not 0 <= time.monotonic() - observed_at <= self.sensor_timeout:
            raise RuntimeError("Copied EE observation is stale")

        # Raw converter-compatible prefix: positions/velocities/efforts (48)
        # followed by left/right EE pose7. The EE transform reads only the two
        # poses; all other fields, including the grippers (7/15), stay 0.
        state = np.zeros(62, dtype=np.float32)
        for arm in ("left", "right"):
            state[_EE_STATE_OFFSET[arm] : _EE_STATE_OFFSET[arm] + 7] = _pose_to_array(poses[arm])

        return {
            "_ee_observed_at": observed_at,
            "observation/state": state,
            **{f"observation/images/{name}": images[view] for name, view in self._camera_views.items()},
            "prompt": prompt,
        }

    def _check_live(self, now: float) -> None:
        if self._fault:
            raise RuntimeError(self._fault)
        if self._valid_until is not None and now >= self._valid_until:
            raise RuntimeError("Target observation expired")
        if self._target_at is not None and now - self._target_at > self._action_timeout:
            raise RuntimeError("Policy target lease expired")
        if errors := self.sensor_errors():
            raise RuntimeError("; ".join(errors))

    def _measured(self, target: np.ndarray) -> np.ndarray:
        measured = self._current_quaternion_action(target)
        if measured is None:
            raise RuntimeError("Missing measured EE poses")
        return measured

    def preflight(self, actions: Sequence[np.ndarray] | np.ndarray) -> None:
        try:
            with self._cmd_lock:
                now = time.monotonic()
                self._check_live(now)
                if self._targets is None:
                    self._targets = CartesianGuard(self._limits)
                    self._sent = CartesianGuard(self._limits)
                targets = copy.copy(self._targets)
            targets.preflight(actions, self._measured(actions[0]), self._ctrl_period)
        except BaseException as error:
            self._trip(error)
            raise

    def publish_quaternion_action(self, action: np.ndarray, *, valid_until: float | None = None) -> None:
        try:
            if self._targets is None:
                self.preflight([action])
            with self._cmd_lock:
                now = time.monotonic()
                self._check_live(now)
                measured = self._measured(action)
                dt = self._ctrl_period if self._target_at is None else now - self._target_at
                dt = max(dt, self._ctrl_period) if self._interpolate else min(dt, self._ctrl_period)
                if valid_until is not None and not now < valid_until < float("inf"):
                    raise RuntimeError("Target observation expired before submission")
                self._valid_until = valid_until
                target = self._targets.accept(action, measured, dt)
                self._align_target_quaternions(target)
                if self._interpolate:
                    if not self._trajectory.initialized:
                        self._trajectory.reset(measured, now=now)
                        self._sent_at = now
                    self._trajectory.set_target(target, now=now)
                self._target_sent.clear()
                self._have_target = True
                self._target_at = now
                self._target_generation += 1
                generation = self._target_generation
            if not self._interpolate:
                self._publish_command(target, generation, at_target=True)
        except BaseException as error:
            self._trip(error)
            raise

    def _current_quaternion_action(self, target: np.ndarray) -> np.ndarray | None:
        """Return the current measured Poses with the target's gripper triggers.

        The API reports no gripper position, so the interpolation start does not
        guess one: the grippers go straight to the first commanded triggers.
        """
        with self._lock:
            if any(arm not in self._latest_poses for arm in ("left", "right")):
                return None
            poses = {arm: _pose_to_array(self._latest_poses[arm]) for arm in ("left", "right")}

        action = np.array(target, dtype=np.float64, copy=True)
        for arm, start in (("left", 0), ("right", 8)):
            action[start : start + 7] = poses[arm]
            quaternion = action[start + 3 : start + 7]
            action[start + 3 : start + 7] = quaternion / np.linalg.norm(quaternion)
        return action

    def _align_target_quaternions(self, target: np.ndarray) -> None:
        """Choose quaternion signs continuously relative to the last command."""
        if self._last_cmd_action is None:
            return
        for start in (3, 11):
            if float(np.dot(self._last_cmd_action[start : start + 4], target[start : start + 4])) < 0.0:
                target[start : start + 4] *= -1.0

    def _interp_publish(self) -> None:
        with self._cmd_lock:
            retry_disable = self._disable_pending
        if retry_disable:
            self.disable_output()
            return
        try:
            with self._cmd_lock:
                if not self._have_target:
                    return
                now = time.monotonic()
                self._check_live(now)
                if not self._interpolate:
                    return
                generation = self._target_generation
            self._publish_command(None, generation, at_target=False)
        except Exception as error:
            self._trip(error)

    def _publish_command(self, command: np.ndarray | None, generation: int, *, at_target: bool) -> None:
        """Publish one command unless it was superseded or output was disabled."""
        with self._publish_lock:
            with self._cmd_lock:
                if not self._have_target or generation != self._target_generation:
                    return
                now = time.monotonic()
                self._check_live(now)
                if command is None:
                    command = self._trajectory.sample(now)
                    at_target = self._trajectory.at_target
                period = self._interp_period if self._interpolate else self._ctrl_period
                dt = period if self._sent_at is None else max(now - self._sent_at, 0.5 * period)
                self._sent.accept(command, self._measured(command), dt)
                self._sent_at = now
                first_command = not self._output_enabled
                self._output_enabled = True
                if first_command:
                    self._enable_counter = 0
                else:
                    self._enable_counter += 1
                publish_enable = first_command or self._enable_counter == 4
                if publish_enable:
                    self._enable_counter = 0

            if publish_enable:
                # Match teleavatar_v2: heartbeat every four command frames,
                # with an immediate enable before the first target.
                self._enable_publisher.publish(Float32(data=1.0))
            for arm, start in (("left", 0), ("right", 8)):
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = map(float, command[start : start + 3])
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(
                    float, command[start + 3 : start + 7]
                )
                self._pose_publishers[arm].publish(pose)
                self._gripper_publishers[arm].publish(Float32(data=float(command[start + 7])))

            with self._cmd_lock:
                self._last_cmd_action = command.copy()
                if at_target and generation == self._target_generation:
                    self._target_sent.set()

    def wait_for_last_target(self) -> None:
        if not self._target_sent.wait(self._action_timeout) or self._fault:
            raise RuntimeError(self._fault or "Timed out waiting for final ROS target")

    def _trip(self, error: BaseException) -> None:
        with self._cmd_lock:
            if not self._fault:
                self._disable_pending = True
            self._fault = str(error) or type(error).__name__
        self.disable_output()
        self.get_logger().error(self._fault)

    def disable_output(self) -> None:
        published_disable = False
        with self._publish_lock:
            with self._cmd_lock:
                self._disable_pending |= self._have_target or self._output_enabled
                self._have_target = False
                self._target_generation += 1
                self._fault = self._fault or "ROS output disabled"
                self._target_sent.set()
                self._output_enabled = False
                self._enable_counter = 0
                self._trajectory.reset()
                self._last_cmd_action = None
            if self._disable_pending and rclpy.ok():
                try:
                    self._enable_publisher.publish(Float32(data=0.0))
                except Exception as error:
                    self.get_logger().error(f"Failed to publish /api/fsm/enable=0, retry pending: {error}")
                    return
                with self._cmd_lock:
                    self._disable_pending = False
                published_disable = True
        if published_disable:
            self.get_logger().warning("Published /api/fsm/enable=0; robot output disabled")

    def shutdown_output(self) -> None:
        deadline = time.monotonic() + self._action_timeout
        while True:
            self.disable_output()
            with self._cmd_lock:
                if not self._disable_pending:
                    return
            if not rclpy.ok() or time.monotonic() >= deadline:
                raise RuntimeError("ROS shutdown could not publish /api/fsm/enable=0")
            time.sleep(self._interp_period)

    def destroy_node(self) -> bool:
        self._video.stop()
        return super().destroy_node()
