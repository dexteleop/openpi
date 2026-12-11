"""Return both arms to the versioned TeleAvatar home posture."""

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.teleavatar_v2_ee.shutdown import handle_sigterm
from examples.teleavatar_v2_sdk.lib.sdk_interface import JointSDKConfig
from examples.teleavatar_v2_sdk.lib.sdk_interface import TeleavatarV2JointSDKInterface
from examples.teleavatar_v2_sdk.lib.sdk_interface import fresh_joint_feedback

HOME_VERSION = "teleavatar-v2-ros-home-v1"
LEFT = (0.41, 1.16, -0.47, 0.90, 0.23, -0.15, 0.60)
RIGHT = (-0.50, -0.92, 0.52, -1.28, 0.32, 0.55, -0.52)


@dataclass
class AdvancedArgs:
    control_frequency: float = JointSDKConfig.control_frequency
    sensor_timeout: float = JointSDKConfig.sensor_timeout
    log_dir: str = JointSDKConfig.log_dir
    ready_timeout: float = JointSDKConfig.ready_timeout
    initial_data_timeout: float = JointSDKConfig.initial_data_timeout
    allowed_fsm: tuple[int, ...] = JointSDKConfig.allowed_fsm
    require_authority_flag: bool = JointSDKConfig.require_authority_flag
    strict_guards: bool = JointSDKConfig.strict_guards


@dataclass
class Args:
    """Return both arms to the home posture. Add --publish to execute the move."""

    address: str = JointSDKConfig.address
    pki_dir: str = JointSDKConfig.pki_dir
    cert_path: str = JointSDKConfig.cert_path
    key_path: str = JointSDKConfig.key_path
    tls: str = JointSDKConfig.tls
    cert_environment: str = JointSDKConfig.cert_environment
    publish: bool = JointSDKConfig.publish
    max_joint_vel: float = 0.4
    #: Minimum travel time in seconds.
    duration: float = 3.0
    total_timeout: float = 25.0
    left_home: tuple[float, ...] = LEFT
    right_home: tuple[float, ...] = RIGHT
    measured_limit_tolerance: float = 0.2
    advanced: AdvancedArgs = field(default_factory=AdvancedArgs)

    def to_sdk_config(self) -> JointSDKConfig:
        return JointSDKConfig(
            address=self.address, pki_dir=self.pki_dir, cert_path=self.cert_path, key_path=self.key_path,
            tls=self.tls, cert_environment=self.cert_environment, publish=self.publish,
            max_joint_vel=self.max_joint_vel, measured_limit_tolerance=self.measured_limit_tolerance,
            enable_chassis=False, joint_only=True, **vars(self.advanced),
        )

    def validate(self):
        if len(self.left_home) != 7 or len(self.right_home) != 7:
            raise ValueError("Home requires two seven-axis arms")
        if not 0 < self.total_timeout < np.inf or not 0 <= self.duration < np.inf:
            raise ValueError("Invalid home timeout or duration")


def home_path(q_start, target, args, guard):
    guard.limits.check(q_start, tolerance=args.measured_limit_tolerance, check_soft=False)
    guard.limits.check(target)
    start_safe = guard.limits.clip(q_start)
    travel = float(np.max(np.abs(target - start_safe)))
    speed = np.minimum(guard.limits.velocity, args.max_joint_vel)
    duration = max(
        args.duration,
        np.max(np.abs(target - start_safe) / speed),
        travel / (guard.max_step_rad * args.advanced.control_frequency),
    )
    n = max(1, math.ceil(duration * args.advanced.control_frequency))
    if n / args.advanced.control_frequency + 0.5 > args.total_timeout:
        raise ValueError("Home trajectory exceeds total timeout")
    q = np.linspace(start_safe, target, n + 1)[1:]
    actions = np.zeros((n, 16))
    actions[:, :7], actions[:, 8:15] = q[:, :7], q[:, 7:]
    guard.preflight(actions, measured=q_start, previous=start_safe, dt=1 / args.advanced.control_frequency)
    return actions, travel, n / args.advanced.control_frequency


def run(args, interface):
    target = np.array((*args.left_home, *args.right_home))
    interface.guard.limits.check(target)
    deadline = time.monotonic() + args.total_timeout
    if args.publish:
        interface.enable_output()
        start = np.asarray(interface.robot.last_command())  # Exact frozen admission snapshot.
    else:
        start, _, _ = interface.measured()
    actions, travel, duration = home_path(start, target, args, interface.guard)
    print(HOME_VERSION, "q_start", start, "target", target, "max travel (rad)", travel, "safe duration (s)", duration)
    if not args.publish:
        return
    period = 1.0 / args.advanced.control_frequency
    next_tick = time.monotonic()
    for i in range(len(actions)):
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("Home traversal timeout")
        if i > 0 and next_tick > now:
            time.sleep(min(next_tick - now, max(0.0, deadline - now)))
        _, _, observed = interface.measured()
        interface.submit(actions[i], observed)
        next_tick = max(time.monotonic(), next_tick) + period
    interface.wait_for_last_target(deadline=deadline)
    interface.robot.start_feedback()
    stable = None
    stable_sources = None
    source_advanced = [False, False]
    last_stamp = None
    joint_cache = [None, None]
    while time.monotonic() < deadline:
        _, _, observed = interface.measured()
        gap, samples = interface.robot.drain_feedback()
        if gap:
            stable = stable_sources = None
            source_advanced = [False, False]
            joint_cache = [None, None]
        for state in samples:
            stamp = state["recv_mono_s"]
            now = time.monotonic()
            arms = None
            if (
                (state["session_epoch"] == 0 or state["session_epoch"] == interface.identity[1])
                and (interface.state_epoch is None or state["session_epoch"] == interface.state_epoch)
                and len(state["arm"]) == 2
                and 0 <= now - stamp <= args.advanced.sensor_timeout
            ):
                arms, last_stamp = fresh_joint_feedback(state, joint_cache, stamp, now, args.advanced.sensor_timeout)
            else:
                joint_cache = [None, None]
            if arms is None or not (
                all(a["sample_time_us"] > 0 for a in arms)
                and np.all(np.abs(np.concatenate([a["position"] for a in arms]) - target) <= 0.05)
            ):
                stable = stable_sources = None
                source_advanced = [False, False]
                continue
            source = tuple(a["sample_time_us"] for a in arms)
            if stable is None:
                stable = stamp
                stable_sources = source
                source_advanced = [False, False]
            else:
                for side in (0, 1):
                    if source[side] > stable_sources[side]:
                        source_advanced[side] = True
        if (
            stable is not None
            and last_stamp is not None
            and last_stamp - stable >= 0.5
            and all(source_advanced)
            and time.monotonic() - last_stamp <= args.advanced.sensor_timeout
            and time.monotonic() < deadline
            and not interface.robot.latched()
        ):
            return
        interface.submit(actions[-1], observed)
        time.sleep(period)
    raise TimeoutError("Both arms failed to converge in time")


def main(args):
    args.validate()
    interface = TeleavatarV2JointSDKInterface(args.to_sdk_config())
    try:
        interface.guard.limits.check(np.array((*args.left_home, *args.right_home)))
        interface.connect()
        interface.wait_for_initial_data()
        run(args, interface)
    finally:
        report = interface.close()
        print("StopReport", report)
        if not report["complete"] or report["errors"]:
            raise RuntimeError(f"Home stop: {report}")


if __name__ == "__main__":
    import tyro

    with handle_sigterm():
        main(tyro.cli(Args))
