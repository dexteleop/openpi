"""Command-path tests. All clocks, ROS publishers and native hardware are local test doubles."""

# Drive the ROS callbacks and inspect their command buffers directly in these offline tests.
# ruff: noqa: SLF001

import dataclasses
import importlib
import inspect
import itertools
import logging
import signal
import sys
import threading
import time
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from openpi_client import ee_geometry as geom
from openpi_client import rtc
import pytest

from examples.teleavatar_v2_ee import cartesian_safety as safety
from examples.teleavatar_v2_ee import se3_trajectory
from examples.teleavatar_v2_ee_sdk import main as sdk_main
from examples.teleavatar_v2_ee_sdk.lib import sdk_interface as sdk

LIMITS = safety.CartesianLimits(right_to_left_pose=(0, -0.4, 0, 0, 0, 0, 1))
HOLD = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1] * 2)
WIRE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.1] * 2)


class Clock:
    def __init__(self):
        self.now = 10.0

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class Pose:
    def __init__(self, values=HOLD[:7]):
        self.position = SimpleNamespace(**dict(zip("xyz", values[:3], strict=True)))
        self.orientation = SimpleNamespace(**dict(zip("xyzw", values[3:7], strict=True)))


class Node:
    def __init__(self, name):
        self.published = []
        self.subscriptions = {}

    def create_publisher(self, msg_type, topic, depth):
        return SimpleNamespace(publish=lambda msg: self.published.append((topic, msg)))

    def create_subscription(self, msg_type, topic, callback, depth):
        self.subscriptions[topic] = callback, depth

    def create_timer(self, *args, **kwargs):
        return MagicMock()

    def get_logger(self):
        return MagicMock()

    def destroy_node(self):
        return True


@pytest.fixture
def ros(monkeypatch):
    def module(name, **attrs):
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    module("geometry_msgs", msg=module("geometry_msgs.msg", Pose=Pose))
    module("std_msgs", msg=module("std_msgs.msg", Float32=SimpleNamespace))
    module("rclpy", ok=lambda: True)
    module("rclpy.node", Node=Node)
    module("rclpy.clock", Clock=MagicMock(), ClockType=SimpleNamespace(STEADY_TIME=1))
    module("rclpy.signals", SignalHandlerOptions=SimpleNamespace(NO=0))
    interface, zero, main = [
        importlib.import_module("examples.teleavatar_v2_ee." + name)
        for name in ("ros2_interface", "robot_zero_ee", "main")
    ]
    clock = Clock()
    fake_video = MagicMock()
    fake_video.stream_ended.return_value = False
    views = tuple(interface._POLICY_TO_RTP_VIEW.values())
    fake_video.get_image_timestamps.side_effect = lambda: dict.fromkeys(views, clock.now)
    fake_video.get_latest_images_with_timestamps.side_effect = lambda: (
        dict.fromkeys(views, np.zeros(1)),
        dict.fromkeys(views, clock.now),
    )
    monkeypatch.setattr(interface, "PolicyVideo", lambda **kw: fake_video)
    for m in (interface, zero, main):
        monkeypatch.setattr(m, "time", clock)
    yield SimpleNamespace(interface=interface, zero=zero, main=main, clock=clock, video=fake_video, views=views)
    for m in (interface, zero, main):
        sys.modules.pop(m.__name__, None)


def ros_node(ros, **kwargs):
    node = ros.interface.TeleavatarV2EEInterface(limits=LIMITS, **kwargs)
    for side in ("left", "right"):
        node._on_pose(Pose(), side)
    return node


def enables(node):
    return [msg.data for topic, msg in node.published if topic == "/api/fsm/enable"]


@pytest.mark.parametrize("interpolate", [True, False])
@pytest.mark.parametrize("fault", ["lease", "feedback", "video"])
def test_ros_watchdog_stops_and_latches(ros, interpolate, fault):
    node = ros_node(ros, interpolate=interpolate, action_timeout=0.2 if fault == "lease" else 2, sensor_timeout=0.5)
    node.publish_quaternion_action(HOLD)
    ros.clock.sleep(0.03)
    node._interp_publish()
    assert enables(node) == [1.0]
    if fault == "feedback":
        ros.clock.sleep(0.55)
        node._on_pose(Pose(), "right")
    elif fault == "video":
        ros.video.stream_ended.return_value = True
    else:
        ros.clock.sleep(0.21)
    node._interp_publish()
    assert enables(node) == [1.0, 0.0]
    sent = len(node.published)
    node._interp_publish()
    with pytest.raises(RuntimeError):
        node.publish_quaternion_action(HOLD)
    node.disable_output()
    assert len(node.published) == sent


def test_ros_rolls_back_child_and_checks_copied_images(ros, monkeypatch):
    node = ros_node(ros)
    ros.video.get_latest_images_with_timestamps.side_effect = lambda: ({}, dict.fromkeys(ros.views, 2.0))
    with pytest.raises(RuntimeError, match="skew|stale"):
        node.get_policy_observation("test")
    monkeypatch.setattr(Node, "create_subscription", MagicMock(side_effect=ValueError("ROS subscription")))
    with pytest.raises(ValueError, match="ROS subscription"):
        ros_node(ros)
    ros.video.stop.assert_called_once()


def test_ros_final_target_ack_and_whole_chunk_preflight(ros):
    node = ros_node(ros)
    goal = HOLD.copy()
    goal[0] += 0.0001
    node.publish_quaternion_action(goal)
    ros.clock.sleep(0.005)
    node._interp_publish()
    assert not node._target_sent.is_set()
    for _ in range(14):
        ros.clock.sleep(0.005)
        node._interp_publish()
    node.wait_for_last_target()
    assert node._last_cmd_action[0] == pytest.approx(goal[0])
    invalid = goal.copy()
    invalid[8] = 2
    with pytest.raises(ValueError, match="workspace"):
        node.preflight([goal, invalid])
    assert enables(node)[-1] == 0


@pytest.mark.parametrize(
    ("index", "value", "dt", "error"),
    [
        (0, np.nan, 1.0, "finite"),
        (7, 1.1, 1.0, "trigger"),
        (6, 0.0, 1.0, "[Qq]uaternion"),
        (0, 1.0, 1.0, "workspace"),
        (0, 0.3, 1.0, "tracking"),
        (0, 0.2, 1.0, "step"),
        (0, 0.06, 0.01, "velocity"),
    ],
)
def test_cartesian_guard_rejects_invalid_commands(index, value, dt, error):
    guard = safety.CartesianGuard(LIMITS)
    bad = HOLD.copy()
    bad[index] = value
    with pytest.raises(ValueError, match=error):
        guard.accept(bad, HOLD, dt)
    assert guard.previous is None


def test_cartesian_guard_optional_acceleration_limit():
    limits = dataclasses.replace(LIMITS, max_acceleration=8.0, max_angular_acceleration=40.0)
    guard = safety.CartesianGuard(limits)
    bad = HOLD.copy()
    bad[0] = 0.001
    with pytest.raises(ValueError, match="acceleration"):
        guard.accept(bad, HOLD, 0.01)


@pytest.mark.parametrize(
    ("angle", "dt", "error"),
    [(1.3, 1.0, "tracking"), (1.1, 1.0, "step"), (0.2, 0.01, "velocity")],
)
def test_angular_limits(angle, dt, error):
    target = HOLD.copy()
    target[3:7] = geom._rotvec_to_quaternion(np.array([angle, 0, 0]))
    with pytest.raises(ValueError, match=error):
        safety.CartesianGuard(LIMITS).accept(target, HOLD, dt)


def test_clearance_uses_extrinsic_and_is_optional():
    limits = dataclasses.replace(
        LIMITS, right_to_left_pose=(0, 0, 0, 0, 0, 0, 1), max_tracking_distance=1.0, max_step=1.0
    )
    guard = safety.CartesianGuard(limits)
    start, end = HOLD.copy(), HOLD.copy()
    start[[0, 8]], end[[0, 8]] = [0.2, -0.2], [-0.2, 0.2]
    with pytest.raises(ValueError, match="separation"):
        guard.accept(end, start, 1.0)
    # Without right_to_left_pose, guard initializes cleanly and skips separation checking.
    no_sep = safety.CartesianGuard(safety.CartesianLimits())
    assert no_sep.right_to_left is None
    no_sep.accept(HOLD, HOLD, 1 / 45)


def test_blend_endpoints_and_no_input_aliases():
    target = HOLD.copy()
    target[[0, 8]] = 0.2
    target[3:7] = [0, 0, 1, 0]
    chunk = np.tile(target, (3, 1))
    short = se3_trajectory.blend_chunk_start(HOLD, chunk, 20)
    np.testing.assert_allclose(short[0], HOLD)
    np.testing.assert_allclose(short[-1], target, atol=1e-7)
    np.testing.assert_allclose(se3_trajectory.blend_chunk_start(HOLD, chunk, 1)[0], HOLD)
    np.testing.assert_allclose(se3_trajectory.blend_chunk_start(HOLD, chunk[:1], 20)[0], target)
    traj = se3_trajectory.SE3Interpolator(duration=1)
    target[6] = 2.0
    before = target.copy()
    traj.reset(target)
    traj.set_target(target)
    np.testing.assert_array_equal(target, before)
    target[0] = 10
    assert traj.step(1)[0] == 0.2


def test_zero_waits_for_both_preflights_before_enable_and_holds(ros):
    node = ros.zero.DualArmZeroNode(ros.zero.Args(limits=LIMITS, hold_time=0.1, sensor_timeout=0.2))
    zero = ros.zero.ZERO_POSES
    node.on_pose(0, Pose(zero[0]))
    node.tick()
    assert not node.published
    node.on_pose(1, Pose(zero[1]))
    node.tick()
    assert node.phase == "armed"
    assert not node.published
    for _i in range(4):
        ros.clock.sleep(0.02)
        for side in (0, 1):
            node.on_pose(side, Pose(zero[side]))
        node.tick()
    assert node.phase == "holding"
    # A brief miss resets the joint hold even if it occurs between timer callbacks.
    off = zero[0].copy()
    off[0] += 0.01
    node.on_pose(0, Pose(off))
    node.on_pose(0, Pose(zero[0]))
    for _ in range(7):
        ros.clock.sleep(0.02)
        for side in (0, 1):
            node.on_pose(side, Pose(zero[side]))
        node.tick()
    assert node.phase == "stopped"
    assert not node.error
    assert enables(node)[-1] == 0
    assert any("gripper" in topic for topic, _ in node.published)
    # Passing gripper_trigger=None leaves grippers untouched.
    no_grip = ros.zero.DualArmZeroNode(
        ros.zero.Args(limits=LIMITS, hold_time=0.04, sensor_timeout=0.2, gripper_trigger=None)
    )
    for _ in range(6):
        ros.clock.sleep(0.02)
        for side in (0, 1):
            no_grip.on_pose(side, Pose(zero[side]))
        no_grip.tick()
    assert not any("gripper" in topic for topic, _ in no_grip.published)
    node.stop()
    assert enables(node).count(0) == 1


@pytest.mark.parametrize("fault", ["startup", "invalid", "preflight", "stale", "timeout", "interrupt"])
def test_zero_faults_disable(ros, fault):
    limits = dataclasses.replace(LIMITS, min_separation=2) if fault == "preflight" else LIMITS
    node = ros.zero.DualArmZeroNode(
        ros.zero.Args(limits=limits, sensor_timeout=0.1, motion_timeout=0.15, hold_time=0.08, gripper_trigger=0.1)
    )
    poses = [Pose(p) for p in ros.zero.ZERO_POSES]
    if fault == "startup":
        ros.clock.sleep(11)
    elif fault == "invalid":
        poses[1].orientation.x = poses[1].orientation.w = 0.0
    if fault != "startup":
        for side in (0, 1):
            node.on_pose(side, poses[side])
    node.tick()
    if fault in ("stale", "timeout", "interrupt"):
        ros.clock.sleep(0.02)
        for side in (0, 1):
            node.on_pose(side, poses[side])
        node.tick()
        assert not enables(node)  # First callbacks can have been queued during preflight.
        for side in (0, 1):
            node.on_pose(side, poses[side])
        node.tick()
        assert enables(node) == [1.0]
        if fault == "interrupt":
            node.stop()
        else:
            ros.clock.sleep(0.11 if fault == "stale" else 0.16)
            node.tick()
    else:
        assert 1 not in enables(node)
    assert node.phase == "stopped"
    assert enables(node)[-1] == 0.0
    node.tick()
    node.stop()
    assert enables(node).count(0) == 1


def test_zero_half_turn_duration_obeys_angular_rates(ros):
    target = HOLD.copy()
    target[3:7] = [0, 0, 1, 0]
    guard = safety.CartesianGuard(LIMITS)
    path = ros.zero.plan(HOLD, target, guard, 30.0)
    assert (len(path) - 1) * ros.zero.PERIOD >= 1.5 * np.pi / LIMITS.max_angular_speed
    for previous, current in itertools.pairwise(path):
        assert (
            np.linalg.norm(geom.rotation_delta(previous[3:7], current[3:7]))
            <= LIMITS.max_angular_speed * ros.zero.PERIOD
        )


@pytest.mark.parametrize("backend", ["ros", "sdk"])
@pytest.mark.parametrize("exit_mode", ["limit", "interrupt", "exception"])
def test_rtc_exit_order_and_final_send(ros, monkeypatch, backend, exit_mode):
    main = ros.main if backend == "ros" else sdk_main
    args = main.Args(publish=True, max_steps=1)
    events = []
    interface = MagicMock()
    interface.sensor_errors.return_value = []
    submit = interface.submit if backend == "sdk" else interface.publish_quaternion_action
    submit.side_effect = lambda *a, **kw: events.append("target")
    interface.disable_output.side_effect = lambda: events.append("disable")
    interface.wait_for_last_target.side_effect = lambda: events.append("sent")
    broker = MagicMock()
    broker.close.side_effect = lambda: events.append("broker close")

    def make_broker(*, chunk_validator, **_):
        def infer(_observation):
            chunk_validator(WIRE[None])
            return {"actions": WIRE, "rtc/observed_at": main.time.monotonic()}

        broker.infer.side_effect = {"limit": infer, "interrupt": KeyboardInterrupt, "exception": RuntimeError}[
            exit_mode
        ]
        return broker

    monkeypatch.setattr(rtc, "RTCActionBroker", make_broker)
    if exit_mode == "limit":
        main._run_rtc(args, interface, MagicMock())
        assert events == ["target", "sent", "disable", "broker close"]
    else:
        with pytest.raises((RuntimeError, KeyboardInterrupt)):
            main._run_rtc(args, interface, MagicMock())
        assert events == ["disable", "broker close"]


@pytest.mark.parametrize("backend", ["ros", "sdk"])
def test_single_waypoint_chunks_advance_on_each_transmission(ros, monkeypatch, backend):
    from openpi_client import ee_schema

    clock = Clock()
    main = ros.main if backend == "ros" else sdk_main
    monkeypatch.setattr(main, "time", clock)
    args = main.Args(publish=True, max_steps=3, open_loop_horizon=1, control_frequency=45)
    client, interface = MagicMock(), MagicMock()
    client.get_server_metadata.return_value = {
        **ee_schema.EE_FIELDS,
        "model_type": "pi0",
        "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m",
        "prompt_from_task": True,
        "model_action_dim": 32,
        "quantile_norm": False,
        "discrete_state_input": False,
        "action_horizon": 1,
        "backend": "jax",
        "stats_sha256": "a" * 64,
        "rtc_training_max_delay": 0,
        "rotate_head_camera": False,
        "control_frequency": 45.0,
    }
    chunks = np.tile(WIRE, (3, 1))
    chunks[:, [0, 10]] = np.array([0.001, 0.002, 0.003])[:, None]
    client.infer.side_effect = [{"actions": chunk[None]} for chunk in chunks]
    ticks = []
    submit = interface.submit if backend == "sdk" else interface.publish_quaternion_action
    submit.side_effect = lambda *a, **kw: ticks.append(clock.now)
    interface.get_policy_observation.side_effect = lambda _: {"_ee_observed_at": clock.now}
    interface.sensor_errors.return_value = []
    main._play(args, interface, client)
    sent = [call.args[0][[0, 8]] for call in submit.call_args_list]
    np.testing.assert_allclose(sent, chunks[:, [0, 10]])
    np.testing.assert_allclose(np.diff(ticks), 1 / 45)
    interface.wait_for_last_target.assert_called_once()


def test_rtp_callback_mode_and_libgcc_warning(monkeypatch, caplog):
    gi = ModuleType("gi")
    gi.require_version = lambda *args: None
    gi.repository = ModuleType("gi.repository")
    gst = gi.repository.Gst = MagicMock()
    gi.repository.GLib = MagicMock()
    monkeypatch.setitem(sys.modules, "gi", gi)
    monkeypatch.setitem(sys.modules, "gi.repository", gi.repository)
    import ctypes

    monkeypatch.setattr(ctypes, "CDLL", MagicMock(side_effect=OSError("test unwinder")))
    name = "examples.teleavatar_v2.rtp_video_interface"
    try:
        module = importlib.import_module(name)
        assert "Could not preload libgcc_s" in caplog.text
        callback = MagicMock()
        camera = module.RTPH265VideoInterface(frame_callback=callback, packet_stats=False)
        monkeypatch.setattr(module, "_sample_to_rgb", lambda _: np.zeros((4, 4, 3)))
        sink = MagicMock()
        buffer = sink.emit.return_value.get_buffer.return_value
        buffer.pts = gst.CLOCK_TIME_NONE
        camera._first_encoded_at = 11.0
        with caplog.at_level(logging.INFO):
            camera.log_interval_s = 0.0
            assert camera._image_callback(sink) == gst.FlowReturn.OK
            assert callback.call_args.args[1] == 11.0
            assert camera.has_initial_frame()
            # A delayed output with an unmatched PTS must never refresh the observation.
            buffer.pts = 101
            camera._image_callback(sink)
            assert callback.call_count == camera.pts_misses == 1
            buffer.pts = gst.CLOCK_TIME_NONE
            camera._image_callback(sink)
            assert callback.call_count == 1
            assert camera.pts_misses == 2
            buffer.pts = 102
            camera._decode_start_times[102] = 12.0
            camera._image_callback(sink)
        assert "probe disabled" in caplog.text
        assert callback.call_count == 2
        assert callback.call_args.args[1] == 12.0
        with pytest.raises(RuntimeError, match="callback mode"):
            camera.get_latest_images()
        camera._decode_start_times[102] = 14.0
        callback.side_effect = RuntimeError("decoder consumer failed")
        assert camera._image_callback(sink) == gst.FlowReturn.ERROR
        assert camera.stream_ended()

        cache = module.RTPH265VideoInterface()
        monkeypatch.setattr(module, "_sample_to_rgb", lambda _: np.full((8, 8, 3), buffer.pts, dtype=np.uint8))
        cache._decode_start_times[102] = time.monotonic() - 2.0
        cache._image_callback(sink)
        first_stamp = cache.get_image_timestamps()[cache.camera_name]
        buffer.pts = 103  # Decoder rewrote the PTS: refresh all the legacy caches at decode time.
        cache._image_callback(sink)
        images, timestamps = cache.get_latest_images_with_timestamps()
        assert images
        assert all(np.all(frame == 103) for frame in images.values())
        assert all(stamp > first_stamp for stamp in timestamps.values())
    finally:
        sys.modules.pop(name, None)


def test_target_observation_can_expire_while_all_sensors_stay_fresh(ros):
    node = ros_node(ros)
    node.publish_quaternion_action(HOLD, valid_until=ros.clock.now + 0.02)
    ros.clock.sleep(0.01)
    node._interp_publish()
    ros.clock.sleep(0.02)
    node._interp_publish()
    assert enables(node) == [1.0, 0.0]
    assert "observation expired" in node._fault


def test_ros_bad_feedback_immediately_revokes(ros):
    node = ros_node(ros, interpolate=False)
    node.publish_quaternion_action(HOLD)
    invalid = Pose()
    invalid.orientation.w = np.nan
    node._on_pose(invalid, "left")
    assert enables(node) == [1.0, 0.0]
    node._on_pose(Pose(), "left")
    with pytest.raises(RuntimeError, match="invalid left"):
        node.publish_quaternion_action(HOLD)


def test_timer_retries_failed_ros_disable_without_main_thread(ros):
    node = ros_node(ros, interpolate=False, action_timeout=0.03)
    node.publish_quaternion_action(HOLD)
    send = node._enable_publisher.publish
    attempted = []

    def flaky(message):
        attempted.append(message.data)
        if len(attempted) == 1:
            raise OSError("publisher unavailable")
        send(message)

    node._enable_publisher.publish = flaky

    def executor():
        ros.clock.sleep(0.04)
        node._interp_publish()
        pending.append(node._disable_pending and not node._have_target)
        for _ in range(3):
            ros.clock.sleep(0.005)
            node._interp_publish()

    pending = []
    worker = threading.Thread(target=executor)
    worker.start()
    worker.join(timeout=1)
    assert pending == [True]
    assert attempted == [0.0, 0.0]
    assert enables(node) == [1, 0]
    assert not node._disable_pending


@pytest.mark.parametrize("dx", [0.003, -0.003])
def test_independent_arm_phases_violate_clearance(dx):
    limits = dataclasses.replace(LIMITS, right_to_left_pose=(0.081, 0, 0, 0, 0, 0, 1))
    target = HOLD.copy()
    target[[0, 8]] += dx
    with pytest.raises(ValueError, match="separation"):
        safety.CartesianGuard(limits).accept(target, HOLD, 1 / 45)


def test_skew_segments_closest_points_are_both_interior():
    limits = dataclasses.replace(LIMITS, right_to_left_pose=(0, 0, 0.081, 0, 0, 0, 1), separation_margin=0.002)
    a, b = HOLD.copy(), HOLD.copy()
    a[[0, 9]], b[[0, 9]] = [-0.03, -0.01], [0.01, 0.03]
    with pytest.raises(ValueError, match="separation"):
        safety.CartesianGuard(limits)._check_clearance(a[:3], b[:3], a[8:11], b[8:11])


@pytest.mark.parametrize("rate", [200, 500])
@pytest.mark.parametrize("step", [0.001, 0.005])
def test_one_period_interpolator_start_replan_and_hold(ros, rate, step):
    node = ros_node(ros, interp_frequency=rate)
    goals = np.tile(HOLD, (4, 1))
    goals[:, [0, 8]] = np.arange(1, 5)[:, None] * step
    node.preflight(goals)
    start = ros.clock.now
    next_goal = 0
    positions = []
    for tick in range(1, int(0.15 * rate)):
        if next_goal < len(goals) and ros.clock.now - start >= next_goal / 45:
            node.publish_quaternion_action(goals[next_goal])
            next_goal += 1
        ros.clock.now = start + tick / rate
        node._interp_publish()
        assert node._fault is None
        positions.append(node._last_cmd_action[0])
    assert 0 < positions[0] <= step
    np.testing.assert_allclose(positions[-4:], 4 * step)
    assert node._target_sent.is_set()
    bad = goals[-1].copy()
    bad[0] += 0.20
    with pytest.raises(ValueError, match="step|velocity|tracking"):
        node.preflight([bad])
    assert enables(node)[-1] == 0


def test_zero_rejects_plan_including_hold_before_enable(ros):
    node = ros.zero.DualArmZeroNode(ros.zero.Args(limits=LIMITS, hold_time=0.14, motion_timeout=0.15))
    for side, pose in enumerate(ros.zero.ZERO_POSES):
        node.on_pose(side, Pose(pose))
    node.tick()
    assert "plus hold" in node.error
    assert enables(node) == [0]


@pytest.mark.parametrize("backend", ["sdk", "ros", "zero"])
def test_sigterm_runs_real_revoke_and_restores_handler(ros, monkeypatch, backend):
    previous = signal.getsignal(signal.SIGTERM)

    def terminate(*args, **kwargs):
        signal.raise_signal(signal.SIGTERM)

    if backend == "sdk":
        interface = MagicMock()
        interface.close.return_value = {"complete": True, "errors": []}
        monkeypatch.setattr(sdk_main, "TeleavatarV2EESDKInterface", lambda args: interface)
        monkeypatch.setattr(interface, "connect", lambda: None)
        monkeypatch.setattr(sdk_main, "_run", terminate)
        sdk_main.main(sdk_main.Args())
        interface.robot.request_cancel.assert_called_once()
        interface.disable_output.assert_called_once()
        interface.close.assert_called_once()
    else:
        main = ros.zero if backend == "zero" else ros.main
        monkeypatch.setattr(main.rclpy, "init", MagicMock(), raising=False)
        monkeypatch.setattr(main.rclpy, "shutdown", MagicMock(), raising=False)
        if backend == "zero":
            args = main.Args(limits=LIMITS)
            node = main.DualArmZeroNode(args)
            for _ in range(3):
                for side, pose in enumerate(main.ZERO_POSES):
                    node.on_pose(side, Pose(pose))
                node.tick()
                ros.clock.sleep(main.PERIOD)
            assert enables(node) == [1]
            monkeypatch.setattr(main, "DualArmZeroNode", lambda args: node)
            monkeypatch.setattr(main.rclpy, "spin_once", terminate, raising=False)
        else:
            args = main.Args()
            node = ros_node(ros, interpolate=False)
            node.publish_quaternion_action(HOLD)
            monkeypatch.setattr(main, "TeleavatarV2EEInterface", lambda **kw: node)
            monkeypatch.setattr(main.rclpy, "executors", MagicMock(), raising=False)
            monkeypatch.setattr(main, "_run", terminate)
        main.main(args)
        assert enables(node)[-1] == 0.0
    assert signal.getsignal(signal.SIGTERM) == previous


@pytest.mark.parametrize("backend", ["sdk", "ros"])
def test_ee_client_explicitly_bounds_websocket_timeouts(ros, monkeypatch, backend):
    from openpi_client import websocket_client_policy

    main = ros.main if backend == "ros" else sdk_main
    connect = MagicMock()
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", connect)
    monkeypatch.setattr(main, "_play", MagicMock())
    args = main.Args()
    main._run(args, MagicMock())
    connect.assert_called_once_with(
        host=args.remote_host, port=args.remote_port, connect_timeout=30, request_timeout=60
    )


@pytest.mark.parametrize("rate", [200, 500])
def test_chunk_replan_after_interpolator_has_settled(ros, rate):
    clock = ros.clock
    interface = ros_node(ros, interp_frequency=rate)

    def send():
        interface._interp_publish()
        assert interface._fault is None

    def transmit(goals, duration, submit, tick):
        start = clock.now
        i = 0
        for n in range(1, round(duration * rate) + 1):
            while i < len(goals) and i / 45 <= n / rate:
                clock.now = start + i / 45
                submit(goals[i])
                i += 1
            clock.now = start + n / rate
            tick()

    first = np.tile(HOLD, (2, 1))
    first[:, 0] = [0.006, 0.012]
    interface.preflight(first)
    transmit(first, 0.120, interface.publish_quaternion_action, send)
    interface.wait_for_last_target()
    assert interface._trajectory.at_target
    # Both forward and reverse chunks work smoothly at 200/500 Hz without false acceleration aborts.
    second = np.tile(HOLD, (4, 1))
    second[:, 0] = [0.012, 0.022, 0.028, 0.034]
    interface.preflight(second)
    transmit(second, 0.16, interface.publish_quaternion_action, send)
    interface.wait_for_last_target()
    assert interface._sent.previous[0] == pytest.approx(0.034)


def test_sdk_config_allows_optional_layout_and_validates_image_size():
    config = sdk.SDKConfig(address="local", publish=True, limits=LIMITS)
    config.validate()  # layout_version is optional.
    config.image_size = -1
    with pytest.raises(ValueError, match="image_size"):
        config.validate()
    config.image_size = 224
    config.validate()


def test_policy_video_does_not_return_a_timed_out_requests_frame():
    from examples.teleavatar_v2_ee import policy_video

    camera = policy_video.PolicyVideo(port=1, payload=96, decoder="test", views=("head_left_eye",))
    camera._timestamp.value = 3.0
    # A slow first preparation misses its caller's deadline. Its late completion
    # must not satisfy the second request or permanently terminate the stream.
    with pytest.raises(RuntimeError, match="preprocessing timed out"):
        camera.get_latest_images_with_timestamps()
    assert not camera.stream_ended()
    camera._request.clear()

    def prepare():
        assert camera._request.wait(1)
        for seq in (1, 2):
            with camera._lock:
                camera._prepared_at.value = 10 + seq
                camera._prepared_id.value = seq
                camera._images.fill(seq)
            camera._ready.set()
            if seq == 1:
                time.sleep(0.03)

    thread = threading.Thread(target=prepare)
    thread.start()
    try:
        images, stamps = camera.get_latest_images_with_timestamps()
        assert stamps == {"head_left_eye": 12}
        assert np.all(images["head_left_eye"] == 2)
    finally:
        thread.join(1)
        camera.stop()


def test_zero_disable_failure_retries_without_new_motion(ros):
    node = ros.zero.DualArmZeroNode(ros.zero.Args(limits=LIMITS))
    send = node.enable_pub.publish
    node.enable_pub.publish = MagicMock(side_effect=OSError("temporary ROS error"))
    node.stop()
    assert node.phase == "stopping"
    node.timer.cancel.assert_not_called()
    node.enable_pub.publish = send
    node.tick()
    assert node.phase == "stopped"
    assert enables(node) == [0.0]


def test_ros_feedback_subscriptions_only_take_latest_pose(ros):
    policy = ros.interface.TeleavatarV2EEInterface(limits=LIMITS)
    zero = ros.zero.DualArmZeroNode(ros.zero.Args(limits=LIMITS))
    for node in (policy, zero):
        for i, arm in enumerate(("left", "right")):
            callback, depth = node.subscriptions[f"/{arm}_arm/current_ee_pose"]
            assert depth == 1
            assert len(inspect.signature(callback).parameters) == 1
            callback(Pose(ros.zero.ZERO_POSES[i]))
    assert set(policy._latest_poses) == {"left", "right"}
    assert zero.samples == [1, 1]


def test_zero_uses_conservative_default_limits(ros):
    limits = ros.zero.Args().limits
    assert limits.max_speed == 0.15
    assert limits.max_angular_speed == 0.4
    assert limits.max_step == 0.01
    assert limits.max_angle_step == 0.03
    # Policy deployment limits must remain separate from zeroing defaults.
    policy_limits = ros.main.Args().limits
    assert policy_limits.max_speed == 4.5
    assert policy_limits.max_angular_speed == 12.0


def test_zero_plan_survives_timer_jitter(ros):
    target = HOLD.copy()
    target[3:7] = [0, 0, 1, 0]
    limits = ros.zero.Args().limits
    guard = safety.CartesianGuard(limits)
    path = ros.zero.plan(HOLD, target, guard, 30.0)
    # Simulate a 10% early ROS2 timer callback on every step.
    for prev, cur in itertools.pairwise(path):
        guard.accept(cur, prev, ros.zero.PERIOD * 0.9)


def test_next_target_at_rebases_after_slow_work(ros, monkeypatch):
    period = 1.0 / 45.0
    monkeypatch.setattr(ros.main.time, "monotonic", lambda: 100.0 + 0.001)
    assert ros.main._next_target_at(100.0, period) == pytest.approx(100.0 + period)
    monkeypatch.setattr(ros.main.time, "monotonic", lambda: 100.0 + 0.012)
    assert ros.main._next_target_at(100.0, period) == pytest.approx(100.0 + 0.012 + period)


def test_vectorized_preflight_matches_sequential_accept():
    rng = np.random.default_rng(7)
    base = np.concatenate([HOLD[:3], geom._rotvec_to_quaternion(np.array([0.2, -0.1, 0.3])), [0.1]] * 2)
    chunk = []
    cur = base.copy()
    for _ in range(12):
        cur = cur.copy()
        cur[[0, 8]] += rng.uniform(-0.005, 0.005, size=2)
        for off in (3, 11):
            cur[off : off + 4] = geom._quaternion_multiply(
                geom._rotvec_to_quaternion(rng.uniform(-0.02, 0.02, size=3)), cur[off : off + 4]
            )
        chunk.append(cur)
    chunk_arr = np.stack(chunk)
    limits = dataclasses.replace(LIMITS, max_acceleration=30.0, max_angular_acceleration=150.0)
    guard = safety.CartesianGuard(limits)
    guard.preflight(chunk_arr, base, 1.0 / 45.0)
    # Verify exact parity with sequential accept().
    seq = safety.CartesianGuard(limits)
    measured = base.copy()
    for action in chunk_arr:
        measured = seq.accept(action, measured, 1.0 / 45.0)
    # Degenerate / fast spike at index 5 must still raise velocity limit exceeded.
    bad = chunk_arr.copy()
    bad[5, 0] += 0.12
    with pytest.raises(ValueError, match="velocity|step"):
        guard.preflight(bad, base, 1.0 / 45.0)


def test_batched_blend_ee_actions_matches_scalar():
    rng = np.random.default_rng(11)
    prev = np.tile(WIRE, (5, 1)).astype(np.float32)
    cur = np.tile(WIRE, (5, 1)).astype(np.float32)
    for i in range(5):
        cur[i, :3] += rng.uniform(-0.05, 0.05, size=3)
        cur[i, 10:13] += rng.uniform(-0.05, 0.05, size=3)
        for off in (3, 13):
            q = geom._rotvec_to_quaternion(rng.uniform(-0.4, 0.4, size=3))
            cur[i, off : off + 6] = geom._quaternion_to_rot6d(q)
    weights = np.linspace(0.1, 0.9, 5)
    batched = geom.blend_ee_actions(prev, cur, weights)
    scalar = np.stack([geom.blend_ee_actions(prev[i], cur[i], float(weights[i])) for i in range(5)])
    np.testing.assert_allclose(batched, scalar, atol=1e-5)


def test_smooth_ee_action_damps_pose_spikes_and_keeps_triggers():
    prev = HOLD.copy()
    target = HOLD.copy()
    target[0] = 0.1
    target[3:7] = geom._rotvec_to_quaternion(np.array([0.4, 0.0, 0.0]))
    target[7] = 0.9
    smoothed = se3_trajectory.smooth_ee_action(prev, target, 0.5)
    assert smoothed[0] == pytest.approx(0.05)
    assert np.linalg.norm(geom.rotation_delta(prev[3:7], smoothed[3:7])) == pytest.approx(0.2, abs=1e-6)
    assert smoothed[7] == pytest.approx(0.9)
    chunk = np.stack([target, prev, target])
    chunk_smoothed = se3_trajectory.smooth_ee_chunk(prev, chunk, 0.35)
    expected = []
    cur = prev
    for item in chunk:
        cur = se3_trajectory.smooth_ee_action(cur, item, 0.35)
        expected.append(cur)
    np.testing.assert_allclose(chunk_smoothed, np.stack(expected), atol=1e-12)
    with pytest.raises(ValueError, match="smoothing"):
        se3_trajectory.smooth_ee_action(prev, target, 1.0)
