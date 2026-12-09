#!/usr/bin/env python3
"""Move both TeleAvatar TCPs to the dataset zero poses using checked ROS commands."""

from __future__ import annotations

import dataclasses
import functools
import pathlib
import sys
import time

from geometry_msgs.msg import Pose
import numpy as np
from openpi_client.ee_geometry import _normalize_quaternion
from openpi_client.ee_geometry import rotation_delta
import rclpy
from rclpy.clock import Clock
from rclpy.clock import ClockType
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float32
import tyro

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from examples.teleavatar_v2_ee.cartesian_safety import CartesianGuard
from examples.teleavatar_v2_ee.cartesian_safety import CartesianLimits
from examples.teleavatar_v2_ee.ros2_interface import _pose_to_array
from examples.teleavatar_v2_ee.shutdown import handle_sigterm
from examples.teleavatar_v2_ee.zero_trajectory import PERIOD
from examples.teleavatar_v2_ee.zero_trajectory import ZERO_POSES
from examples.teleavatar_v2_ee.zero_trajectory import _default_zero_limits
from examples.teleavatar_v2_ee.zero_trajectory import plan


@dataclasses.dataclass
class Args:
    limits: CartesianLimits = dataclasses.field(default_factory=_default_zero_limits)
    startup_timeout: float = 10.0
    sensor_timeout: float = 0.25
    motion_timeout: float = 30.0
    hold_time: float = 1.0
    position_tolerance: float = 0.005
    angle_tolerance: float = 0.035
    gripper_trigger: float | None = 0.0
    """Normalized gripper force trigger sent during zeroing (0.0 opens fully; pass None to leave untouched)."""


class DualArmZeroNode(Node):
    def __init__(self, args: Args):
        super().__init__("dual_arm_zero_node")
        self.args = args
        self.guard = CartesianGuard(args.limits)
        if not all(
            np.isfinite(x) and x > 0
            for x in (
                args.startup_timeout,
                args.sensor_timeout,
                args.motion_timeout,
                args.hold_time,
                args.position_tolerance,
                args.angle_tolerance,
            )
        ):
            raise ValueError("Zeroing timeouts and tolerances must be positive and finite")
        trigger = args.limits.trigger_min if args.gripper_trigger is None else args.gripper_trigger
        self.target = self.guard.pose(np.column_stack([ZERO_POSES, [trigger, trigger]]).ravel())
        self.feedback = {}
        self.stamps = {}
        self.samples = [0, 0]
        self.phase = "waiting"
        self.error = None
        self.deadline = time.monotonic() + args.startup_timeout
        self.hold_since = self.last_send = None
        self.index = 0
        self.pose_pubs, self.gripper_pubs = [], []
        self.enable_pub = self.create_publisher(Float32, "/api/fsm/enable", 10)
        for i, arm in enumerate(("left", "right")):
            self.pose_pubs.append(self.create_publisher(Pose, f"/api/{arm}_arm/target_pose", 10))
            self.gripper_pubs.append(self.create_publisher(Float32, f"/api/{arm}_gripper/cmd", 10))
            self.create_subscription(Pose, f"/{arm}_arm/current_ee_pose", functools.partial(self.on_pose, i), 1)
        self.timer = self.create_timer(PERIOD, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_pose(self, i: int, msg: Pose) -> None:
        if self.phase in ("stopping", "stopped"):
            return
        try:
            value = _pose_to_array(msg)
            if not np.isfinite(value).all():
                raise ValueError("Non-finite zeroing feedback")
            value[3:] = _normalize_quaternion(value[3:])
            now = time.monotonic()
            if self.phase in ("moving", "holding") and now - self.stamps[i] > self.args.sensor_timeout:
                raise RuntimeError("Zeroing feedback interrupted")
            self.samples[i] += 1
            self.feedback[i], self.stamps[i] = value, now
            if not self._arrived(i):
                self.hold_since = None
        except Exception as error:
            self.stop(str(error))

    def _arrived(self, i: int) -> bool:
        target = self.target.reshape(2, 8)[i]
        pose = self.feedback[i]
        return bool(
            np.linalg.norm(pose[:3] - target[:3]) <= self.args.position_tolerance
            and np.linalg.norm(rotation_delta(pose[3:], target[3:7])) <= self.args.angle_tolerance
        )

    def tick(self) -> None:
        if self.phase == "stopping":
            self.stop()
            return
        if self.phase == "stopped":
            return
        try:
            self._advance()
        except Exception as error:
            self.stop(str(error))

    def _advance(self) -> None:
        now = time.monotonic()
        if now >= self.deadline:
            raise TimeoutError(f"Zeroing {self.phase} timeout")
        fresh = len(self.stamps) == 2 and now - min(self.stamps.values()) <= self.args.sensor_timeout
        if not fresh:
            if self.phase in ("waiting", "armed"):
                return
            raise RuntimeError("Stale zeroing feedback")
        measured = self.target.copy().reshape(2, 8)
        measured[:, :7] = [self.feedback[0], self.feedback[1]]
        measured = measured.ravel()
        if self.phase == "waiting":
            self.path = plan(measured, self.target, self.guard, self.args.motion_timeout, self.args.hold_time)
            # KEEP_LAST(1) can retain one sample per arm during this single-threaded callback.
            self.admit_samples = [count + 2 for count in self.samples]
            self.phase = "armed"
            return
        if self.phase == "armed":
            # Spin may have been occupied by preflight. Require new feedback from each side.
            if any(n < required for n, required in zip(self.samples, self.admit_samples, strict=True)):
                return
            self.phase = "moving"
            self.deadline = now + self.args.motion_timeout
        action = self.guard.accept(
            self.path[self.index], measured, PERIOD if self.last_send is None else now - self.last_send
        )
        self.last_send = now
        self.enable_pub.publish(Float32(data=1.0))
        for i, arm in enumerate(action.reshape(2, 8)):
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, arm[:3])
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, arm[3:7])
            self.pose_pubs[i].publish(pose)
            if self.args.gripper_trigger is not None:
                self.gripper_pubs[i].publish(Float32(data=float(arm[7])))
        if self.index < len(self.path) - 1:
            self.index += 1
        elif all(self._arrived(i) for i in (0, 1)):
            self.phase = "holding"
            if self.hold_since is None:
                self.hold_since = now
            # Require evidence from both feedback streams spanning the hold interval.
            if min(self.stamps.values()) - self.hold_since >= self.args.hold_time:
                self.stop()
        else:
            self.phase = "moving"
            self.hold_since = None

    def stop(self, error: str | None = None) -> None:
        if self.phase == "stopped":
            return
        self.phase = "stopping"
        if error:
            self.error = error
            self.get_logger().error(error)
        try:
            self.enable_pub.publish(Float32(data=0.0))
        except Exception as exc:
            self.get_logger().error(f"Zeroing disable publication failed, retry pending: {exc}")
            return
        self.phase = "stopped"
        self.timer.cancel()


@handle_sigterm()
def main(args: Args) -> int:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = DualArmZeroNode(args)
        while node.phase != "stopped":
            rclpy.spin_once(node, timeout_sec=PERIOD)
        return int(node.error is not None)
    except KeyboardInterrupt:
        return 130
    finally:
        if node is not None:
            try:
                deadline = time.monotonic() + args.sensor_timeout
                node.stop()
                while node.phase == "stopping":
                    if not rclpy.ok() or time.monotonic() >= deadline:
                        raise RuntimeError("Zeroing shutdown could not publish /api/fsm/enable=0")
                    time.sleep(PERIOD)
                    node.stop()
            finally:
                node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main(tyro.cli(Args)))
