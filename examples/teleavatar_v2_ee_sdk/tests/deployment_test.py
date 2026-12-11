"""Offline Horus EE integration tests. Native writer/revoke races use Fake TaliteOps in C++."""

import dataclasses
import signal
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import av
import numpy as np
from openpi_client.ee_geometry import _quaternion_to_rot6d
from openpi_client.ee_schema import CAMERA_VIEWS
from openpi_client.ee_schema import EE_FIELDS
import pytest

from examples.teleavatar_v2_ee.cartesian_safety import CartesianLimits
from examples.teleavatar_v2_ee.zero_trajectory import _default_zero_limits
from examples.teleavatar_v2_ee_sdk import main
from examples.teleavatar_v2_ee_sdk import zero_ee_sdk as zero
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import Phase
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import SDKConfig
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import TeleavatarV2EESDKInterface
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import pose_action
from examples.teleavatar_v2_ee_sdk.lib.sdk_video_interface import SDKH265VideoInterface
from examples.teleavatar_v2_ee_sdk.zero_ee_sdk import _settle
from examples.teleavatar_v2_sdk.lib.sdk_loader import load_sdk
from examples.teleavatar_v2_sdk.tests.deployment_test import HERE as JOINT_SDK
from examples.teleavatar_v2_sdk.tests.deployment_test import FakeRobot
from examples.teleavatar_v2_sdk.tests.deployment_test import FakeVideo
from examples.teleavatar_v2_sdk.tests.deployment_test import process_native

INITIAL = np.array([[0.2, -0.12, -0.20, 0.0, 0.0, 0.0, 1.0], [0.24, 0.18, -0.32, 0.6, 0.0, 0.0, 0.8]])
LIMITS = CartesianLimits(right_to_left_pose=(0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 1.0))


class Robot(FakeRobot):
    def __init__(self, clock=time.monotonic):
        super().__init__(clock)
        self.measured_poses = INITIAL.copy()
        self.commanded = None
        self.stage_at = 0.0
        self.last = None

    def get_state(self):
        self.seq += 1
        poses = self.measured_poses
        s = {
            "arm": [{"ee": {"position": p[:3].copy(), "orientation": p[3:].copy()}, "last_reject": 0} for p in poses],
            "session_epoch": 0,
            "seq": self.seq,
            "sample_time_us": round(time.monotonic() * 1e6),
            "recv_mono_s": self.clock() - self.age,
            "fresh_mask": 3,
            "fault_active": 0,
            "machine_error_code": 0,
            "fsm": 0,
            "authority_active": 0,
        }
        self.state_edit(s)
        if self.batch is not None:
            self.batch.append(s)
        return s

    def link_stats(self):
        return {}

    def video_stats(self):
        return {}

    def admit(self, *args):
        gen = super().admit(*args)
        self.last = self.measured_poses.copy()
        self.commanded = self.last.copy()
        return gen

    def target_reached(self):
        if self.clock() < self.stage_at:
            return False
        self.last = self.commanded.copy()
        return True

    def last_pose_command(self):
        self.target_reached()
        return self.last.copy()

    def submit_pose(self, gen, poses, grip, remaining, issued):
        assert not self.halted
        assert gen == 6
        assert 0 < remaining <= 2
        self.target_reached()
        self.commanded = np.array(poses)
        self.stage_at = issued + 0.005
        self.writes.append((self.commanded.copy(), np.array(grip), remaining, issued))
        self.log.append("write")


class Video(FakeVideo):
    def __init__(self):
        super().__init__(time.monotonic)
        self.epoch = 0
        self.started = False

    def start(self):
        self.started = True

    def metadata(self):
        return {**super().metadata(), "seq": 9, "decoded_mono_s": self.clock()}

    def diagnostics(self):
        return {"decoder": "hevc"}


def config(kind=SDKConfig, **kwargs):
    return kind(
        **{"publish": True, "allowed_fsm": (0, 4, 7, 8), "require_authority_flag": False, "limits": LIMITS, **kwargs}
    )


def rig(args=None, *, pose_only=False, connect=True):
    robot, video = Robot(), Video()
    interface = TeleavatarV2EESDKInterface(args or config(), robot=robot, video=video, pose_only=pose_only)
    if connect:
        interface.connect()
    return interface, robot, video


def test_native_options():
    args = config(
        action_timeout=0.3,
        interpolate=False,
        limits=dataclasses.replace(
            LIMITS, min_separation=0.09, separation_margin=0.003, max_acceleration=1.2, max_angular_acceleration=2.4
        ),
    )
    native_config = args.native_config(pose_only=True)
    try:
        sdk = load_sdk()
    except ImportError as error:
        if "Build the native module" in str(error):
            pytest.skip(str(error))
        raise
    c = sdk.TaliteClient(native_config)
    assert c.close()["complete"]
    assert native_config["ee_only"]
    assert native_config["joint_only"]
    assert not native_config["ee_interpolate"]
    for option in (
        "right_to_left_pose",
        "min_separation",
        "separation_margin",
        "max_acceleration",
        "max_angular_acceleration",
        "max_tracking_angle",
    ):
        assert native_config["ee_" + option] == getattr(args.limits, option)
    assert native_config["ramp"] == 1 / 45
    assert native_config["lease"] == 0.3


def test_frozen_hold():
    interface, robot, video = rig(config(), pose_only=True)
    robot.confirm_hold = (
        lambda _: setattr(robot, "measured_poses", INITIAL + np.array([0.001, 0, 0, 0, 0, 0, 0])) or True
    )
    try:
        interface.enable_output()
        assert interface.phase == Phase.HOLDING
        assert not video.started
        np.testing.assert_array_equal(interface.guard.previous, pose_action(INITIAL))
        action = pose_action(INITIAL, (0.3, 0.7))
        action[3:7] *= -1
        interface.preflight([action])
        interface.publish_quaternion_action(action, valid_until=time.monotonic() + 0.2)
        poses, grip, remaining, _ = robot.writes[0]
        np.testing.assert_allclose(poses, action.reshape(2, 8)[:, :7])
        np.testing.assert_allclose(grip, [0.3, 0.7])
        assert interface.phase == Phase.CONTROLLING
        assert remaining <= 0.2
    finally:
        assert interface.close()["complete"]


@pytest.mark.parametrize("method", ["preflight", "publish"])
@pytest.mark.parametrize("angular", [False, True])
def test_first_takeoff_from_drifted_hold(method, angular):
    limits = dataclasses.replace(LIMITS, max_angle_step=0.25)
    i, robot, _ = rig(config(limits=limits, takeoff_angle=0.25), pose_only=True)
    try:
        i.enable_output()
        target = pose_action(INITIAL)
        if angular:
            robot.measured_poses[0, 3:] = (0, 0, np.sin(-0.1), np.cos(-0.1))
            target[3:7] = (0, 0, np.sin(0.05), np.cos(0.05))
        else:
            robot.measured_poses[0, 0] -= 0.14
            target[0] += 0.08
        np.testing.assert_allclose(robot.last_pose_command(), INITIAL)
        if method == "preflight":
            with pytest.raises(ValueError, match="Measured EE takeoff"):
                i.preflight([target])
        else:
            with pytest.raises(ValueError, match="Measured EE takeoff"):
                i.publish_quaternion_action(target, valid_until=time.monotonic() + 0.5)
        assert robot.halted
        assert not robot.writes
    finally:
        i.close()


def test_fake_writer_and_feedback_advance_independently():
    now = 10.0
    robot = Robot(lambda: now)
    pose_only = True
    robot.admit(3, robot.seq, 2, 1, (0, 0), pose_only, now)
    goal = INITIAL.copy()
    goal[0, 0] += 0.01
    robot.submit_pose(6, goal, [0.1, 0.1], 0.2, now)
    assert not robot.target_reached()
    np.testing.assert_array_equal(robot.last_pose_command(), INITIAL)
    now += 0.006
    assert robot.target_reached()
    np.testing.assert_array_equal(robot.last_pose_command(), goal)
    np.testing.assert_array_equal(robot.get_state()["arm"][0]["ee"]["position"], INITIAL[0, :3])


def test_observation_with_ee_only_firmware_and_video_metrics():
    interface, robot, video = rig()
    robot.measured_poses[0, -1] += 0.00001
    try:
        obs = interface.get_policy_observation("pick")
        state = obs["observation/state"]
        assert state.shape == (62,)
        assert state.dtype == np.float32
        np.testing.assert_array_equal(state[:48], 0)
        np.testing.assert_allclose(state[48:], INITIAL.ravel())
        assert obs["prompt"] == "pick"
        assert obs["_ee_observed_at"] <= time.monotonic()
        assert set(obs) == {
            "_ee_observed_at",
            "prompt",
            "observation/state",
            *("observation/images/" + k for k in CAMERA_VIEWS),
        }
        assert interface.last_obs_metrics.keys() == {
            "obs_total_ms",
            "rgb_ms",
            "state_seq",
            "frame_seq",
            "state_age_ms",
            "image_age_ms",
            "recv_to_decode_ms",
            "decode_age_ms",
            "state_image_skew_ms",
        }
        assert interface.last_obs_metrics["frame_seq"] == 9
        video.age = 0.4
        with pytest.raises(RuntimeError, match="skew"):
            interface.get_policy_observation("pick")
        video.age = 0
        robot.state_edit = lambda s: s.update(fresh_mask=192)
        # Single transient FK fresh_mask blip is tolerated while cached EE poses stay fresh.
        assert interface.sensor_errors() == []
        interface._last_fresh_ee = None  # noqa: SLF001
        assert interface.sensor_errors() == ["Stale EE state"]
    finally:
        interface.close()


@pytest.mark.parametrize("fault", ["clearance", "acceleration", "expired", "setter", "confirm", "authority", "epoch"])
def test_step_and_chunk_fail_closed(fault):
    limits = dataclasses.replace(LIMITS, right_to_left_pose=(0, 0, 0, 0, 0, 0, 1), max_acceleration=1.0)
    interface, robot, _ = rig(config(limits=limits, require_authority_flag=fault == "authority"))
    try:
        if fault == "confirm":
            robot.confirm_hold = MagicMock(side_effect=RuntimeError("confirmation failed"))
            with pytest.raises(RuntimeError, match="confirmation"):
                interface.enable_output()
        else:
            interface.enable_output()
            target = pose_action(INITIAL)
            deadline = time.monotonic() + 0.2
            if fault == "clearance":
                target[8:11] = target[:3]
            if fault == "acceleration":
                target[0] += 0.004
            if fault == "epoch":
                robot.info["session_epoch"] += 1
            if fault == "setter":
                robot.submit_pose = MagicMock(side_effect=RuntimeError("Rejected native target"))
            if fault == "expired":
                deadline -= 1
            if fault in ("clearance", "acceleration"):
                with pytest.raises(ValueError, match="separation|acceleration"):
                    interface.preflight([pose_action(INITIAL), target])
            else:
                with pytest.raises(RuntimeError):
                    interface.publish_quaternion_action(target, valid_until=deadline)
        assert robot.halted
        assert not robot.writes
        assert interface.phase == Phase.LATCHED_STOP
    finally:
        assert interface.close()["complete"]


def test_supervisor_cancels_on_video_loss_and_close_retains_blocked_reader():
    i, r, v = rig()
    i.enable_output()
    v.age = 2.5
    i.watch.join(timeout=1.0)
    assert r.halted
    assert i.phase == Phase.LATCHED_STOP
    v.stop = MagicMock(side_effect=[TimeoutError("decoder draining"), None])
    assert not i.close()["complete"]
    assert "close" not in r.log
    assert i.close()["complete"]
    assert r.log[-1] == "close"


def test_blocked_state_reader_prevents_disconnect():
    i, r, _ = rig()
    entered, release = threading.Event(), threading.Event()
    original = r.get_state

    def blocked():
        entered.set()
        release.wait(3)
        return original()

    r.get_state = blocked
    reader = threading.Thread(target=i.sensor_errors)
    reader.start()
    try:
        assert entered.wait(1)
        assert not i.close()["complete"]
        assert "close" not in r.log
    finally:
        release.set()
        reader.join(1)
        assert i.close()["complete"]


@pytest.mark.parametrize("image_size", [0, 128, 224])
@pytest.mark.parametrize("fmt", ["nv12", "yuv420p"])
def test_pyav_crops_and_padding(image_size, fmt):
    _, robot, _ = rig(connect=False)
    video = SDKH265VideoInterface(robot, image_size=image_size)
    rgb = np.empty((2720, 1280, 3), np.uint8)
    rgb[:1920], rgb[1920:2320], rgb[2320:] = (200, 0, 0), (0, 200, 0), (0, 0, 200)
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format=fmt)
    video.latest = frame, {"recv_mono_s": time.monotonic(), "stream_generation": 0}, 0
    images, _ = video.images()
    assert set(images) == set(CAMERA_VIEWS)
    for key, channel in (("head_camera", 0), ("left_color", 2), ("right_color", 1)):
        img = images[key]
        h, w = img.shape[:2]
        assert (h, w) == (
            (image_size, image_size) if image_size else ((960, 960) if key == "head_camera" else (400, 640))
        )
        assert np.argmax(img[h // 2, w // 2]) == channel
        assert not img.flags.writeable


def policy_chunk(x_offsets):
    row = []
    for pose in INITIAL:
        row.extend([*pose[:3], *_quaternion_to_rot6d(pose[3:]), 0.3])
    chunk = np.tile(row, (len(x_offsets), 1))
    chunk[:, 0] += x_offsets
    return chunk


@pytest.mark.parametrize("rtc_enabled", [False, True])
@pytest.mark.parametrize("publish", [False, True])
def test_policy_end_to_end(monkeypatch, tmp_path, rtc_enabled, publish):
    from openpi_client import websocket_client_policy

    args = config(
        main.Args,
        rtc=rtc_enabled,
        publish=publish,
        rtc_inference_delay=0,
        rtc_execution_horizon=2,
        rtc_calibration_steps=2,
        open_loop_horizon=2,
        max_steps=6,
        target_smoothing=0.2,
        perf_trace=str(tmp_path / "perf.jsonl"),
    )
    if publish and rtc_enabled:
        args.perf_plot = str(tmp_path / "trace.png")
    i, r, _ = rig(args, connect=False)
    policy = MagicMock()
    policy.get_server_metadata.return_value = {
        **EE_FIELDS,
        "backend": "jax",
        "rtc_enabled": True,
        "rtc_mode": "GUIDED",
        "action_horizon": 8,
        "rtc_training_max_delay": 0,
    }
    chunk = policy_chunk(np.arange(8) * 0.0001)

    observations = []
    get_observation = i.get_policy_observation

    def observe(prompt):
        observations.append("admit" in r.log)
        return get_observation(prompt)

    i.get_policy_observation = observe

    def infer(obs):
        assert "_ee_observed_at" not in obs
        assert obs["observation/state"].shape == (62,)
        return {"actions": chunk, "rtc/chunk_id": policy.infer.call_count, "rtc/action_horizon": len(chunk)}

    policy.infer.side_effect = infer
    monkeypatch.setattr(main, "TeleavatarV2EESDKInterface", lambda _: i)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **_: policy)
    assert main.main(args) == 0
    assert i.closed
    assert len(r.writes) == (args.max_steps if publish else 0)
    assert ("admit" in r.log) == publish
    policy.close.assert_called_once()
    if rtc_enabled:
        policy.reset.assert_called_once()
        pre_live = args.rtc_warmup_steps + args.rtc_calibration_steps + 1
        assert observations[:pre_live] == [False] * pre_live
        assert observations[pre_live:] == [publish] * (len(observations) - pre_live)
    if args.perf_plot:
        assert (tmp_path / "trace.png").read_bytes().startswith(b"\x89PNG")
    events = main.load_trace(args.perf_trace)
    assert len(events["steps"]) == args.max_steps
    if rtc_enabled:
        for name in ("infer", "obs"):
            live = [row["live"] for row in events[name]]
            assert live[:pre_live] == [False] * pre_live
            assert live[pre_live:]
            assert all(live[pre_live:])
        assert events["steps"][0]["preflight_ms"] > 0
        assert any(step["preflight_ms"] == 0 for step in events["steps"])
    assert all(events[name] for name in ("meta", "obs", "infer", "summary"))


@pytest.mark.parametrize("use_rtc", [False, True])
@pytest.mark.parametrize("stale_last", [False, True])
def test_smoothing_preserves_oldest_observation_until_reanchored(monkeypatch, use_rtc, stale_last):
    from openpi_client import rtc

    now = 100.0
    times = 100.0 + np.arange(8) / 45
    stamps = iter(times)
    raw_x = iter(0.01 * np.arange(len(times)))
    interface, policy = MagicMock(), MagicMock()
    args = config(
        main.Args,
        publish=False,
        rtc=use_rtc,
        sensor_timeout=0.1,
        target_smoothing=0.5,
        rtc_inference_delay=0,
        open_loop_horizon=1,
        max_steps=len(times),
    )
    policy.get_server_metadata.return_value = {
        **EE_FIELDS,
        "backend": "jax",
        "rtc_enabled": True,
        "rtc_mode": "GUIDED",
        "action_horizon": 8,
        "rtc_training_max_delay": 0,
    }
    calls = []

    def observation(_):
        nonlocal now
        now = next(stamps)
        return {"_ee_observed_at": now - 1 if stale_last and now == times[-1] else now}

    def row():
        arm = [next(raw_x), 0, 0, 1, 0, 0, 0, 1, 0, 0.1]
        return np.array([arm + arm])

    interface.get_policy_observation.side_effect = observation
    interface.clock.side_effect = lambda: now
    interface.config = args
    recorder = MagicMock()

    def preflight(_):
        nonlocal now
        now += 0.001

    interface.preflight.side_effect = preflight

    def submit(action, stamp):
        if calls:
            assert now < calls[-1][1] + args.sensor_timeout, "Native lease already expired before renewal"
        TeleavatarV2EESDKInterface.submit(interface, action, stamp)
        calls.append((action[0], stamp))

    interface.submit.side_effect = submit
    policy.infer.side_effect = lambda obs: {"actions": row()}

    class Broker:
        def __init__(self, *, chunk_validator, **kwargs):
            self.validate = chunk_validator
            self.live = False

        def infer(self, supplier):
            if not self.live:
                return {}
            stamp = supplier()["_ee_observed_at"]
            chunk = row()
            self.validate(chunk)
            return {"actions": chunk[0], "rtc/observed_at": stamp}

        def reset(self):
            self.live = True

    monkeypatch.setattr(rtc, "RTCActionBroker", Broker)
    monkeypatch.setattr(main, "time", SimpleNamespace(monotonic=lambda: now, sleep=lambda _: None))
    if stale_last:
        with pytest.raises(RuntimeError, match="Expired or future policy observation"):
            main._play(args, interface, policy, recorder=recorder, session=SimpleNamespace())  # noqa: SLF001
        interface.disable_output.assert_called_once()
    else:
        main._play(args, interface, policy, recorder=recorder, session=SimpleNamespace())  # noqa: SLF001
    if use_rtc:
        first = recorder.record_step.call_args_list[0].kwargs
        assert first["preflight_ms"] == pytest.approx(1)
        assert first["broker_ms"] == pytest.approx(0)
    expected = [0, 0.005, 0.02, 0.025, 0.04, 0.045, 0.06, 0.065]
    n = len(times) - int(stale_last)
    np.testing.assert_allclose(calls, list(zip(expected[:n], times[2 * (np.arange(n) // 2)], strict=True)))
    np.testing.assert_allclose([call.args[0][0, 0] for call in interface.preflight.call_args_list], expected)


def test_open_loop_smoothing_anchor_expires_during_chunk(monkeypatch):
    interface, policy = MagicMock(), MagicMock()
    args = config(
        main.Args,
        publish=False,
        sensor_timeout=0.14,
        target_smoothing=0.5,
        chunk_blend_steps=0,
        open_loop_horizon=2,
        max_steps=4,
    )
    policy.get_server_metadata.return_value = EE_FIELDS
    arm = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0.1]
    chunk = np.tile(arm * 2, (2, 1))
    moved = chunk.copy()
    moved[:, 0] = [0.04, 0.08]
    policy.infer.side_effect = [{"actions": chunk}, {"actions": moved}]
    stamps = iter([100.0, 100.035])
    now = 100.0

    def observe(_):
        nonlocal now
        now = next(stamps)
        return {"_ee_observed_at": now}

    def wait(playback):
        nonlocal now
        if playback.steps == 3:
            now = 100.075
        return now

    interface.get_policy_observation.side_effect = observe
    monkeypatch.setattr(main.Playback, "wait", wait)
    monkeypatch.setattr(main, "time", SimpleNamespace(monotonic=lambda: now, sleep=lambda _: None))
    main._play(args, interface, policy)  # noqa: SLF001
    sent = [(call.args[0][0], call.args[1]) for call in interface.submit.call_args_list]
    np.testing.assert_allclose(sent, [(0, 100), (0, 100), (0.02, 100), (0.08, 100.035)])
    np.testing.assert_allclose(interface.preflight.call_args.args[0][:, 0], [0.08])


@pytest.fixture
def lease_rig(monkeypatch, request):
    from openpi_client import rtc

    from examples.teleavatar_v2_sdk.lib import sdk_interface

    def create(args):
        interface, robot, video = rig(args)
        request.addfinalizer(interface.close)
        now = 1.0

        def advance(seconds):
            nonlocal now
            now += seconds
            if robot.writes:
                _, _, remaining, issued = robot.writes[-1]
                assert now < issued + remaining, "Native observation lease expired before renewal"

        clock = SimpleNamespace(monotonic=lambda: now, sleep=advance)
        interface.clock = robot.clock = video.clock = clock.monotonic
        for module in (main, rtc, sdk_interface):
            monkeypatch.setattr(module, "time", clock)
        return interface, robot, video, clock

    return create


def test_open_loop_smoothing_reserves_next_blocking_inference(lease_rig):
    args = config(main.Args, sensor_timeout=0.3, open_loop_horizon=1, target_smoothing=0.5, max_steps=8)
    interface, robot, _, clock = lease_rig(args)
    policy = MagicMock()
    policy.get_server_metadata.return_value = EE_FIELDS
    chunk = policy_chunk([0.0])

    def infer(_):
        clock.sleep(0.080)
        return {"actions": chunk}

    policy.infer.side_effect = infer
    start = clock.monotonic()
    main._play(args, interface, policy)  # noqa: SLF001
    np.testing.assert_allclose([issued - start for _, _, _, issued in robot.writes], 0.080 * np.arange(1, 9))


def test_rtc_smoothing_plays_preflighted_chunk_through_anchor_expiry(lease_rig):
    args = config(
        main.Args,
        limits=dataclasses.replace(LIMITS, max_step=0.05),
        rtc=True,
        control_frequency=50,
        sensor_timeout=0.3,
        target_smoothing=0.5,
        rtc_inference_delay=0,
        rtc_execution_horizon=4,
        rtc_calibration_steps=0,
        rtc_blend_steps=0,
        max_steps=36,
    )
    interface, robot, video, _ = lease_rig(args)
    video.age = 0.040
    interface.preflight = MagicMock(wraps=interface.preflight)
    interface.submit = MagicMock(wraps=interface.submit)
    policy = MagicMock()
    policy.get_server_metadata.return_value = {**EE_FIELDS, "rtc_enabled": True, "rtc_mode": "GUIDED"}
    stationary = policy_chunk([0.0] * 4)
    step = policy_chunk([0.0, 0.0, 0.0, 0.070])

    def infer(_):
        # One pre-admission chunk and two live stationary chunks precede the 70 mm target.
        chunk_id = policy.infer.call_count
        return {"actions": stationary if chunk_id <= 3 else step, "rtc/chunk_id": chunk_id}

    policy.infer.side_effect = infer
    main._play(args, interface, policy)  # noqa: SLF001
    plans = [call.args[0] for call in interface.preflight.call_args_list[1:]]
    actions, stamps = zip(*(call.args for call in interface.submit.call_args_list), strict=True)
    np.testing.assert_array_equal(actions, np.concatenate(plans))
    # At row four of the third chunk the original anchor is 260 ms old.
    np.testing.assert_allclose(np.diff(plans[2][:, 0]), [0, 0, 0.035], atol=1e-8)
    np.testing.assert_allclose(stamps[:8], stamps[0])
    np.testing.assert_allclose(stamps[8:12], stamps[0] + 0.16)
    assert len(robot.writes) == args.max_steps


@pytest.mark.parametrize("observe", [True, False])
def test_diagnostics_without_policy(monkeypatch, observe, capsys):
    args = config(main.Args, observe_only=observe, hold_only=not observe, publish=not observe, max_steps=2)
    i, robot, _ = rig(args, connect=False)
    monkeypatch.setattr(main, "TeleavatarV2EESDKInterface", lambda _: i)
    monkeypatch.setattr(main, "_run", lambda *a: pytest.fail("Policy opened in diagnostics mode"))
    assert main.main(args) == 0
    assert i.closed
    assert ("confirm" in robot.log) != observe
    assert not robot.writes
    if observe:
        output = capsys.readouterr().out
        assert "orientation" in output
        assert "decoder" in output


@pytest.mark.parametrize("invalid", ["timeout", "path", "acceleration", "nan tolerance", "zero tolerance"])
def test_zero_infeasible_before_admission(monkeypatch, invalid):
    args = config(
        zero.Args, limits=_default_zero_limits(), motion_timeout=1.0, hold_time=1.1 if invalid == "timeout" else 0.5
    )
    if invalid == "nan tolerance":
        args.position_tolerance = np.nan
    if invalid == "zero tolerance":
        args.angle_tolerance = 0
    if invalid == "acceleration":
        args.limits = dataclasses.replace(args.limits, max_acceleration=1.0)
        args.interpolate = False
    i, robot, _ = rig(config(limits=args.limits), pose_only=True, connect=False)
    if invalid == "acceleration":
        robot.measured_poses = zero.ZERO_POSES.copy()
        robot.measured_poses[0, 0] += 0.020
        args.motion_timeout = 2.0  # Feasible for a cubic at 45 Hz, infeasible for direct writer ticks.
    i.enable_output = MagicMock(side_effect=AssertionError("engaged before preflight"))
    monkeypatch.setattr(zero, "TeleavatarV2EESDKInterface", lambda *_, **__: i)
    with pytest.raises(ValueError, match="hold_time|motion timeout|positive and finite"):
        zero.main(args)
    i.enable_output.assert_not_called()
    assert "admit" not in robot.log
    assert not robot.writes


@pytest.mark.parametrize("publish", [False, True])
def test_zero_frozen_start_and_settle(monkeypatch, publish, capsys):
    args = config(zero.Args, publish=publish, limits=_default_zero_limits(), hold_time=0.065, gripper_trigger=0.25)
    i, robot, video = rig(args, pose_only=True, connect=False)
    robot.measured_poses = zero.ZERO_POSES.copy()
    robot.measured_poses[0, 0] += 0.003
    before_hold = robot.measured_poses.copy()
    plan = MagicMock(wraps=zero.plan)
    monkeypatch.setattr(zero, "plan", plan)
    enable = i.enable_output

    def enable_after_drift():
        robot.measured_poses[0, 0] -= 0.001
        enable()

    i.enable_output = enable_after_drift
    monkeypatch.setattr(
        zero,
        "TeleavatarV2EESDKInterface",
        lambda _, *, pose_only: i if pose_only else pytest.fail("Expected pose-only zeroing"),
    )
    assert zero.main(args) == 0
    np.testing.assert_allclose(plan.call_args_list[0].args[0], pose_action(before_hold))
    assert plan.call_count == (2 if publish else 1)
    assert i.closed
    assert not video.started
    output = capsys.readouterr().out
    assert all(
        label in output
        for label in ("start_poses", "target_poses", "max linear", "max angular", "planned steps", "duration")
    )
    if publish:
        np.testing.assert_allclose(plan.call_args_list[1].args[0], pose_action(robot.measured_poses))
        np.testing.assert_allclose(robot.writes[-1][0], zero.ZERO_POSES)
        np.testing.assert_allclose(robot.writes[-1][1], 0.25)
        assert robot.batch is not None
    else:
        assert not robot.writes
        assert "admit" not in robot.log


def test_zero_allows_zero_source_clock():
    args = config(zero.Args, motion_timeout=2.0, hold_time=0.05)
    i, robot, _ = rig(args, pose_only=True)
    robot.measured_poses = zero.ZERO_POSES.copy()
    robot.measured_poses[0, 0] += 0.005
    robot.state_edit = lambda s: s.update(sample_time_us=0)
    try:
        zero.run(args, i)
        assert "admit" in robot.log
        assert robot.writes
    finally:
        i.close()


@pytest.mark.parametrize("interpolate", [False, True])
def test_zero_acceleration_plan_with_native_writer(tmp_path, monkeypatch, interpolate):
    limits = dataclasses.replace(_default_zero_limits(), max_acceleration=1.0, max_angular_acceleration=1.0)
    args = config(zero.Args, publish=False, limits=limits, interpolate=interpolate)
    i, robot, _ = rig(args, pose_only=True)
    robot.measured_poses = zero.ZERO_POSES.copy()
    robot.measured_poses[0, 0] += 0.020
    robot.measured_poses[1, 3:] = [np.sin(np.pi / 4 + 0.010), 0, 0, np.cos(np.pi / 4 + 0.010)]
    filename = tmp_path / "path.txt"
    plan = zero.plan

    def record_path(*a, **kw):
        path = plan(*a, **kw)
        assert (len(path) - 1) / args.control_frequency + args.hold_time < args.motion_timeout
        np.testing.assert_allclose(path[-1], pose_action(zero.ZERO_POSES))
        np.savetxt(filename, path)
        return path

    monkeypatch.setattr(zero, "plan", record_path)
    try:
        zero.run(args, i)
        process_native(
            JOINT_SDK / "native/build/talite_client_test",
            tmp_path,
            "--zero-path",
            filename,
            "interpolate" if interpolate else "direct",
        )
    finally:
        i.close()


@pytest.mark.parametrize("error", ["stalled source", "slow source", "orientation", "position", "regressed source"])
def test_zero_requires_continuously_settled_feedback(error):
    args = config(zero.Args, motion_timeout=0.25, hold_time=0.08)
    i, r, _ = rig(args, pose_only=True)
    r.measured_poses = zero.ZERO_POSES.copy()
    i.enable_output()
    try:
        if error == "position":
            r.measured_poses[0, 0] += 0.02
        if error == "orientation":
            r.measured_poses[1, 3:] = (np.sin(np.pi / 4 + 0.06), 0, 0, np.cos(np.pi / 4 + 0.06))
        if error == "stalled source":
            r.state_edit = lambda s: s.update(sample_time_us=1)
        if error == "slow source":
            r.state_edit = lambda s: s.update(sample_time_us=s["seq"])
        if error == "regressed source":
            r.state_edit = lambda s: s.update(sample_time_us=max(1, 1000 - s["seq"]))
        with pytest.raises(TimeoutError, match="settle"):
            _settle(args, i, pose_action(zero.ZERO_POSES), time.monotonic() + 0.2, 0.01)
    finally:
        i.close()


def test_zero_sigterm(monkeypatch):
    args = config(zero.Args)
    i, r, _ = rig(args, pose_only=True, connect=False)
    monkeypatch.setattr(zero, "TeleavatarV2EESDKInterface", lambda *a, **kw: i)
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(*_):
        i.enable_output()
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(zero, "run", interrupt)
    assert zero.main(args) == 130
    assert i.closed
    assert r.halted
    assert r.log[-2:] == ["stop", "close"]
    assert signal.getsignal(signal.SIGTERM) == previous


def test_hevc_packet_to_policy_observation():
    from fractions import Fraction

    from examples.teleavatar_v2_sdk.tests.deployment_test import packet

    rgb = np.zeros((2720, 1280, 3), np.uint8)
    rgb[960:1920, 160:1120] = (200, 0, 0)
    rgb[1920:2320, :640] = (0, 200, 0)
    rgb[2320:, 640:] = (0, 0, 200)
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
    encoder = av.CodecContext.create("libx265", "w")
    encoder.width, encoder.height, encoder.pix_fmt = frame.width, frame.height, "yuv420p"
    encoder.time_base = Fraction(1, 45)
    encoder.options = {"preset": "ultrafast", "x265-params": "pools=none:frame-threads=1:log-level=error:keyint=1"}
    packets = [*encoder.encode(frame), *encoder.encode(None)]
    assert len(packets) == 1
    unit = {**packet(), "session_epoch": 0, "data": bytes(packets[0])}
    robot = Robot()
    units = [unit]

    def take_video_frame(ms):
        if units:
            return units.pop()
        time.sleep(ms / 1000)
        return None

    robot.take_video_frame = take_video_frame
    interface = TeleavatarV2EESDKInterface(config(publish=False, video_decoder="hevc", image_size=128), robot=robot)
    try:
        interface.connect()
        interface.wait_for_initial_data()
        obs = interface.get_policy_observation("inspect")
        for camera, channel in (("head_camera", 0), ("left_color", 2), ("right_color", 1)):
            img = obs["observation/images/" + camera]
            assert img.shape == (128, 128, 3)
            assert np.argmax(img[64, 64]) == channel
        assert interface.last_obs_metrics["frame_seq"] == unit["seq"]
        assert interface.last_obs_metrics["recv_to_decode_ms"] >= 0
    finally:
        assert interface.close()["complete"]


def test_source_skew_and_strict_generation_fail_closed():
    i, r, v = rig(config(max_source_skew=0.01, strict_video_continuity=True))
    r.state_edit = lambda s: s.update(sample_time_us=1000)
    try:
        v.source += 50_000
        assert i.sensor_errors() == ["Robot source clock skew exceeded"]
        v.source = 1000
        i.enable_output()
        v.generation += 1
        with pytest.raises(RuntimeError, match="discontinuity"):
            i.preflight([pose_action(INITIAL)])
        assert r.halted
        assert not r.writes
    finally:
        i.close()


def test_real_s100_defaults_and_readonly_pose_only(monkeypatch, capsys):
    from examples.teleavatar_v2_sdk.lib.sdk_interface import JointSDKConfig

    assert SDKConfig().allowed_fsm == (0, 4, 7, 8)
    assert SDKConfig().require_authority_flag is False
    assert JointSDKConfig().allowed_fsm == (0, 4, 7, 8)
    assert JointSDKConfig().require_authority_flag is False

    args = main.Args(observe_only=True, pose_only=True, max_steps=1)
    i, r, _ = rig(args, pose_only=True, connect=False)
    # Resting arm slightly outside workspace should still be inspectable in read-only mode.
    r.measured_poses[0, 2] = -0.95
    monkeypatch.setattr(main, "TeleavatarV2EESDKInterface", lambda _a, *, pose_only=False: i)
    assert main.main(args) == 0
    out = capsys.readouterr().out
    assert "'sample_time_us'" in out
    assert "'session_epoch'" in out


def test_zero_settle_tolerates_equal_adjacent_source_and_udp_gap():
    args = config(zero.Args, motion_timeout=0.5, hold_time=0.05)
    i, r, _ = rig(args, pose_only=True)
    r.measured_poses = zero.ZERO_POSES.copy()
    i.enable_output()
    step = [0]

    def edit(s):
        step[0] += 1
        # Simulate 50 Hz broadcast vs 45 Hz FK (repeated timestamp) + occasional UDP seq gap.
        s["seq"] = s["seq"] * 2
        s["sample_time_us"] = 1_000_000 + (step[0] // 2) * 22_000

    r.state_edit = edit
    try:
        _settle(args, i, pose_action(zero.ZERO_POSES), time.monotonic() + 0.4, 0.005)
    finally:
        i.close()


def test_legacy_20d_gripper_state_and_transient_fresh_mask_blip():
    from openpi_client import ee_schema

    now = [100.0]
    robot = Robot(lambda: now[0])
    video = Video()
    video.clock = lambda: now[0]
    robot.state_edit = lambda s: (
        s["arm"][0].__setitem__("gripper", {"fresh": 0, "position": 1.05}),
        s["arm"][1].__setitem__("gripper", {"fresh": 0, "position": 0.25}),
    )
    i = TeleavatarV2EESDKInterface(
        config(publish=False, include_gripper_state=True, sensor_timeout=0.5),
        robot=robot,
        video=video,
        clock=lambda: now[0],
    )
    i.connect()
    try:
        obs = i.get_policy_observation("Place the medal in the box and close the lid.")
        assert obs["observation/state"][7] == pytest.approx(1.05)
        assert obs["observation/state"][15] == pytest.approx(0.25)

        # Single transient FK fresh_mask blip should reuse cached EE poses within sensor_timeout.
        robot.state_edit = lambda s: s.update(fresh_mask=1)
        now[0] += 0.05
        assert i.sensor_errors() == []

        # Persistent fresh_mask loss past sensor_timeout must still fail closed.
        now[0] += 0.6
        assert i.sensor_errors() == ["Stale EE state"]

        # Verify legacy 20D server metadata validation contract.
        legacy_meta = {
            **ee_schema.EE_FIELDS,
            "state_dim": 20,
            "state_representation": "bimanual_absolute_xyz_rot6d_rows_trigger",
            "discrete_state_input": True,
            "control_frequency": 45.0,
            "rotate_head_camera": False,
            "legacy_checkpoint": True,
            "backend": "jax",
            "rtc_enabled": True,
            "rtc_mode": "GUIDED",
        }
        ee_schema.validate_metadata(legacy_meta, publish=True, rtc=True, allow_legacy_20d_state=True)
        with pytest.raises(ValueError, match="state_dim"):
            ee_schema.validate_metadata(legacy_meta, publish=True, rtc=True, allow_legacy_20d_state=False)
    finally:
        i.close()
