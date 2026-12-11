"""Plan or execute a bimanual return to the dataset zero poses using Horus EE feedback."""

import dataclasses
from pathlib import Path
import sys
import time

import numpy as np
import tyro

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.teleavatar_v2_ee.cartesian_safety import CartesianLimits
from examples.teleavatar_v2_ee.shutdown import handle_sigterm
from examples.teleavatar_v2_ee.zero_trajectory import ZERO_POSES
from examples.teleavatar_v2_ee.zero_trajectory import _default_zero_limits
from examples.teleavatar_v2_ee.zero_trajectory import plan
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import WRITER_TICK
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import SDKConfig
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import TeleavatarV2EESDKInterface
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import feedback_poses
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import pose_action
from examples.teleavatar_v2_sdk.lib.session import DeploymentSession


@dataclasses.dataclass
class Args(SDKConfig):
    limits: CartesianLimits = dataclasses.field(default_factory=_default_zero_limits)
    takeoff_distance: float = 0.05
    takeoff_angle: float = 0.25
    motion_timeout: float = 30.0
    hold_time: float = 1.0
    position_tolerance: float = 0.015
    angle_tolerance: float = 0.05
    gripper_trigger: float = 0.10

    def validate(self):
        super().validate()
        if not all(
            0 < v < np.inf
            for v in (
                self.motion_timeout,
                self.hold_time,
                self.position_tolerance,
                self.angle_tolerance,
            )
        ):
            raise ValueError("Zeroing timeouts and tolerances must be positive and finite")
        if self.motion_timeout <= self.hold_time:
            raise ValueError("motion_timeout must exceed hold_time")
        if not self.limits.trigger_min <= self.gripper_trigger <= self.limits.trigger_max:
            raise ValueError("Zeroing trigger outside configured range")


def _settle(args, interface, target, deadline, period):
    interface.robot.start_feedback()
    stable_since = previous = None
    while time.monotonic() < deadline:
        _, _, observed = interface.measured()
        gap, samples = interface.robot.drain_feedback()
        if gap:
            stable_since = previous = None
        for s in samples:
            stamp = s["recv_mono_s"]
            source = s["sample_time_us"]
            if previous is not None:
                seq, recv, sample_time = previous
                if (
                    s["seq"] <= seq
                    or not 0 < stamp - recv <= args.sensor_timeout
                    or (sample_time > 0 and source < sample_time)
                ):
                    stable_since = None
            previous = s["seq"], stamp, source
            valid = (
                s["session_epoch"] == interface.state_epoch
                and s["fresh_mask"] & 3 == 3
                and 0 <= time.monotonic() - stamp <= args.sensor_timeout
                and not (s["fault_active"] or s["machine_error_code"] or any(a["last_reject"] for a in s["arm"]))
                and s["fsm"] in args.allowed_fsm
                and (not args.require_authority_flag or s["authority_active"] == 1)
            )
            if valid:
                delta = interface.guard.displacement(pose_action(feedback_poses(s)), target)
                valid = np.all(np.linalg.norm(delta, axis=-1) <= [args.position_tolerance, args.angle_tolerance])
            if not valid:
                stable_since = None
            elif stable_since is None:
                stable_since = (stamp, source)
        if (
            stable_since is not None
            and previous[1] - stable_since[0] >= args.hold_time
            and (stable_since[1] == 0 or previous[2] - stable_since[1] >= args.hold_time * 1e6)
            and time.monotonic() - previous[1] <= args.sensor_timeout
            and time.monotonic() < deadline
            and not interface.robot.latched()
        ):
            return
        try:
            interface.publish_quaternion_action(target, valid_until=min(deadline, observed + args.sensor_timeout))
        except RuntimeError as error:
            if time.monotonic() >= deadline:
                raise TimeoutError("Bimanual EE feedback did not settle before the motion timeout") from error
            raise
        time.sleep(period)
    raise TimeoutError("Bimanual EE feedback did not settle before the motion timeout")


def run(args, interface):
    period = 1 / args.control_frequency
    target = interface.guard.pose(pose_action(ZERO_POSES, args.gripper_trigger))
    start, _, _ = interface.measured()

    def plan_return(start):
        return plan(
            start,
            target,
            interface.guard,
            args.motion_timeout,
            args.hold_time,
            period=period,
            writer_tick=WRITER_TICK,
            interpolate=args.interpolate,
        )

    path = plan_return(start)
    if args.publish:
        interface.enable_output()
        start = pose_action(interface.robot.last_pose_command())
        deadline = time.monotonic() + args.motion_timeout
        path = plan_return(start)
    travel = np.linalg.norm(interface.guard.displacement(start, target), axis=-1).max(axis=0)
    print("start_poses", start.reshape(2, 8)[:, :7], "target_poses", ZERO_POSES)
    print(
        "max linear travel (m)",
        travel[0],
        "max angular travel (rad)",
        travel[1],
        "planned steps",
        len(path) - 1,
        "duration (s)",
        (len(path) - 1) * period,
    )
    if args.publish:
        for waypoint in path[1:]:
            next_tick = time.monotonic() + period
            _, _, observed = interface.measured()
            interface.publish_quaternion_action(waypoint, valid_until=min(deadline, observed + args.sensor_timeout))
            time.sleep(max(0.0, next_tick - time.monotonic()))
        interface.wait_for_last_target(deadline=deadline)
        _settle(args, interface, target, deadline, period)


@handle_sigterm()
def main(args):
    args.validate()
    interface = TeleavatarV2EESDKInterface(args, pose_only=True)
    with DeploymentSession(interface):
        try:
            interface.connect()
            interface.wait_for_initial_data()
            run(args, interface)
        except KeyboardInterrupt:
            interface.robot.request_cancel()
            return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main(tyro.cli(Args)))
