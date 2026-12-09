"""M1-M4 offline deployment tests. Neither a robot nor a policy server is required."""

from copy import deepcopy
from fractions import Fraction
import itertools
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import av
import numpy as np
import pytest

if __package__ and __package__.startswith("teleavatar_v2_sdk"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


from examples.teleavatar_v2_sdk import main
from examples.teleavatar_v2_sdk import zero_sdk
from examples.teleavatar_v2_sdk.lib import contract
from examples.teleavatar_v2_sdk.lib import sdk_loader
from examples.teleavatar_v2_sdk.lib.gripper import gripper_effort_to_trigger
from examples.teleavatar_v2_sdk.lib.gripper import gripper_trigger_to_effort
from examples.teleavatar_v2_sdk.lib.joint_safety import JointGuard
from examples.teleavatar_v2_sdk.lib.joint_safety import JointLimits
from examples.teleavatar_v2_sdk.lib.joint_safety import joints
from examples.teleavatar_v2_sdk.lib.sdk_interface import Phase
from examples.teleavatar_v2_sdk.lib.sdk_interface import TeleavatarV2JointSDKInterface
from examples.teleavatar_v2_sdk.lib.sdk_video_interface import EYES
from examples.teleavatar_v2_sdk.lib.sdk_video_interface import VIEWS
from examples.teleavatar_v2_sdk.lib.sdk_video_interface import SDKH265VideoInterface
from examples.teleavatar_v2_sdk.lib.sdk_video_interface import create_decoder
from examples.teleavatar_v2_sdk.lib.sdk_video_interface import crop_eyes

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
BASE = np.array((*zero_sdk.LEFT, *zero_sdk.RIGHT))
ACTION = np.r_[BASE[:7], 0.0, BASE[7:], 0.0]
def _test_interpreters():
    raw = os.environ.get("OPENPI_SDK_TEST_PYTHONS", "")
    paths = [Path(p) for p in raw.split(os.pathsep) if p] or [Path(sys.executable)]
    return tuple(dict.fromkeys(paths))


ENVS = _test_interpreters()


def process(python, args, *, cwd=None, timeout=45):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (REPO / "packages/openpi-client/src", REPO))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [str(python), *map(str, args)], cwd=cwd, env=env, timeout=timeout, capture_output=True, text=True, check=True
    )


@pytest.mark.parametrize("python", ENVS, ids=lambda p: p.parent.parent.name)
def test_clean_process_and_entry_points(python, tmp_path):
    code = """
import av,ssl,inspect,sys
from pathlib import Path
from openpi_client import rtc
from examples.teleavatar_v2_sdk.lib import sdk_loader
report=sdk_loader.offline_self_check()
import _talite_sdk
assert len(report['offline_contracts'])==9 and report['quic_abi']==4
assert Path(rtc.__file__).resolve()==Path(sys.argv[1])
assert 'chunk_validator' in inspect.signature(rtc.RTCActionBroker).parameters
assert 'rclpy' not in sys.modules and 'gi' not in sys.modules
r=_talite_sdk.TaliteClient().close()
assert r['complete'] and not r['commands_attempted']
"""
    process(python, ["-c", code, REPO / "packages/openpi-client/src/openpi_client/rtc.py"], cwd=tmp_path)
    for script in ("main.py", "zero_sdk.py"):
        out = process(python, [HERE / script, "--help"], cwd=tmp_path)
        assert "--no-publish" in out.stdout


def test_native_fakeops_and_vendor_contracts(tmp_path):
    result = process_native(HERE / "native/build/talite_client_test", tmp_path)
    assert "PASS native Joint SDK tests" in result
    demo = REPO / "third_party/horus_sdk_demo/build/dev_client_demo"
    if demo.exists():
        assert "self-test" in process_native(demo, tmp_path, "--self-test")
    assert len(sdk_loader.offline_self_check()["offline_contracts"]) == 9


def process_native(binary, cwd, *args):
    return subprocess.run([binary, *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=60).stdout


def test_real_readonly_and_pki_failure(tmp_path):
    sdk = sdk_loader.load_sdk()
    with pytest.raises(RuntimeError, match="Cannot read"):
        sdk.inspect_certificates({"pki_dir": str(tmp_path)})
    with pytest.raises(ValueError, match="Unknown option"):
        sdk.ensure_certificates({"timeot": 1})
    c = sdk.TaliteClient()
    with pytest.raises(RuntimeError, match="Cannot read"):
        c.connect({"address": "offline", "log_dir": str(tmp_path)}, {"pki_dir": str(tmp_path)})
    assert not c.close()["commands_attempted"]
    assert not hasattr(c, "set_arm_target")
    with pytest.raises(RuntimeError, match="Unsafe FSM"):
        sdk.TaliteClient({"allowed_fsm": [5]})


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_interrupts_native_wait(sig, tmp_path):
    code = """
import os,signal,sys,threading,time
from examples.teleavatar_v2_sdk.lib.sdk_loader import load_sdk
from examples.teleavatar_v2_ee.shutdown import handle_sigterm
c=load_sdk().TaliteClient()
with handle_sigterm():
    timer=threading.Timer(.12,lambda:os.kill(os.getpid(),int(sys.argv[1])))
    timer.start()
    begin=time.monotonic()
    try: c.take_video_frame(10000)
    except KeyboardInterrupt: pass
    else: raise AssertionError("signal missed")
    finally: assert c.close()['complete']
    assert time.monotonic()-begin<1.
"""
    process(sys.executable, ["-c", code, int(sig)], cwd=tmp_path)


@pytest.mark.parametrize(("nm", "trigger"), [(2.0, 0.0), (0.0, 0.1), (-1.6, 1.0), (100.0, 0.0), (-100.0, 1.0)])
def test_gripper(nm, trigger):
    assert gripper_effort_to_trigger(nm) == pytest.approx(trigger)
    assert gripper_trigger_to_effort(trigger) == pytest.approx(np.clip(nm, -1.6, 2.0))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_gripper(bad):
    for f in (gripper_effort_to_trigger, gripper_trigger_to_effort):
        with pytest.raises(ValueError, match="Nonfinite"):
            f(bad)


def metadata(args, n=12):
    return {
        "action_space": "joint",
        "action_dim": 19 if args.enable_chassis else 16,
        "joint_units": "rad",
        "joint_mode": "absolute",
        "gripper_units": "Nm",
        "arm_order": ["left", "right"],
        "cameras": list(contract.CAMERAS),
        "chassis_axes": ["right_m_s", "forward_m_s", "ccw_rad_s"] if args.enable_chassis else [],
        "control_frequency": args.control_frequency,
        "action_horizon": n,
        "rtc_enabled": True,
        "rtc_mode": "GUIDED",
        "backend": "jax",
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("action_space", "ee"),
        ("action_dim", 20),
        ("joint_mode", "delta"),
        ("gripper_units", "trigger"),
        ("arm_order", ["right", "left"]),
        ("rtc_enabled", False),
        ("action_horizon", 0),
        ("rtc_mode", "TRAINED"),
    ],
)
def test_model_contract(key, value):
    m = metadata(main.Args())
    m[key] = value
    with pytest.raises(ValueError, match="contract|RTC|action_horizon"):
        contract.validate_metadata(m, publish=True, rtc=True, control_frequency=45)


def test_contract_unknown_dry_run_and_chassis():
    # Legacy serve_policy.py emits {} for Joint checkpoints; default mode warns and relies on per-chunk checks.
    contract.validate_metadata({}, publish=False, rtc=False, control_frequency=45)
    contract.validate_metadata({}, publish=True, rtc=False, control_frequency=45)
    with pytest.raises(ValueError, match="Missing"):
        contract.validate_metadata({}, publish=True, rtc=False, control_frequency=45, strict=True)
    for x in (np.zeros((1, 19)), np.zeros((1, 20)), ACTION, np.empty((0, 16)), np.full((2, 16), np.nan)):
        with pytest.raises(ValueError, match="Expected|Nonfinite"):
            contract.validate_chunk(x)
    assert contract.validate_chunk(np.zeros((1, 19)), chassis=True).shape == (1, 19)
    with pytest.raises(ValueError, match="horizon"):
        contract.validate_chunk(ACTION[None], horizon=2)


@pytest.mark.parametrize(
    ("axis", "delta", "msg"),
    [
        (0, 2.0, "Hard"),
        (7, -1.295, "Soft"),
        (0, 0.2, "Takeoff"),
        (3, 0.06, "step"),
        (1, 0.046, "velocity"),
        (0, np.nan, "Nonfinite"),
    ],
)
def test_guard(axis, delta, msg):
    guard = JointGuard(
        JointLimits.load(margin=0.01),
        max_joint_vel_rad_s=2.0,
        max_step_rad=0.05,
        max_takeoff_dev_rad=0.15,
        max_tracking_error_rad=0.2,
        max_command_dev_rad=0.15,
        clip_to_limits=False,
    )
    command = ACTION.copy()
    command[axis if axis < 7 else axis + 1] += delta
    with pytest.raises(ValueError, match=msg):
        guard.preflight(command[None], measured=BASE, previous=BASE, dt=1 / 45)


def test_guard_clips_mild_boundary_overshoot_and_rejects_runaway():
    limits = JointLimits.load(margin=0.0)
    guard = JointGuard(limits)
    near_edge = BASE.copy()
    near_edge[0] = limits.upper[0] - 0.01
    mild = ACTION.copy()
    mild[0] = limits.upper[0] + 0.02
    sanitized = guard.preflight(mild[None], measured=near_edge, previous=near_edge, dt=1 / 45)
    assert sanitized[0, 0] == pytest.approx(limits.upper[0])
    wild = ACTION.copy()
    wild[0] = limits.upper[0] + 0.08
    with pytest.raises(ValueError, match="Hard"):
        guard.preflight(wild[None], measured=near_edge, previous=near_edge, dt=1 / 45)


class FakeRobot:
    def __init__(self, clock):
        self.clock = clock
        self.seq = 1
        self.advance = True
        self.batch = None
        self.last = BASE.copy()
        self.writes = []
        self.log = []
        self.halted = False
        self.resets = 0
        self.state_edit = lambda _s: None
        self.info = {"generation": 2, "session_epoch": 3, "flags": 7, "state": 2, "arm_dof": 7}
        self.age = 0.0
        self.follow = True

    def connect(self, *_):
        self.log.append("connect")

    def wait_ready(self, _):
        return True

    def session_info(self):
        return self.info.copy()

    def get_state(self):
        self.seq += int(self.advance)
        arms = []
        for side in (0, 1):
            pos = self.last[side * 7 : side * 7 + 7] if self.follow else BASE[side * 7 : side * 7 + 7]
            joint = {
                "position": pos.copy(),
                "velocity": np.full(7, 2.0 + side),
                "effort": np.full(7, 4.0 + side),
                "dof": 7,
                "fresh": True,
                "sample_time_us": 1000 + self.seq,
            }
            arms.append({"joint": joint, "last_reject": 0, "last_reject_cmd_seq": 8, "tracking_error": 0.0})
        state = {
            "arm": arms,
            "session_epoch": 3,
            "fsm": 4,
            "authority_active": 1,
            "fault_active": 0,
            "machine_error_code": 0,
            "fresh_mask": 1023,
            "seq": self.seq,
            "recv_mono_s": self.clock() - self.age,
            "sample_time_us": 1000,
            "chassis": {"fresh": 1},
        }
        self.state_edit(state)
        if self.batch is not None:
            self.batch.append(state)
        return state

    def raw_state(self):
        return self.get_state()

    def start_feedback(self):
        self.batch = []

    def drain_feedback(self):
        batch, self.batch = self.batch, []
        return False, batch

    def video_drops(self):
        return []

    def decoder_reset(self, _gen):
        pass

    def refresh_health(self, remaining, _video, sampled_at):
        assert remaining > 0
        assert sampled_at <= self.clock()

    def queue_stats(self):
        return {"resets": self.resets}

    def latched(self):
        return self.halted

    def events(self):
        return []

    def admit(self, epoch, seq, generation, remaining, video, _joint_only, sampled_at):
        assert generation == self.info["generation"]
        assert remaining > 0
        assert sampled_at <= self.clock()
        assert video == (0, 0)
        assert epoch == self.info["session_epoch"]
        assert seq == self.seq
        self.log.append("admit")
        return 6

    def confirm_hold(self, g):
        assert g == 6
        self.log.append("confirm")
        return True

    def target_reached(self):
        return True

    def last_command(self):
        return self.last.copy()

    def submit(self, g, q, grip, remaining, issued, chassis):
        assert not self.halted
        assert g == 6
        assert remaining > 0
        assert issued <= self.clock()
        self.last = np.array(q)
        self.writes.append((self.last.copy(), grip, issued + remaining, chassis))
        self.log.append("write")

    def request_cancel(self):
        self.halted = True

    def safe_stop(self):
        self.log.append("stop")
        self.halted = True
        return {
            "complete": True,
            "local_latched": True,
            "commands_attempted": "admit" in self.log,
            "robot_confirmed": None,
            "cmd_frames_delta": 0,
            "errors": [],
        }

    def close(self):
        self.log.append("close")
        return {"complete": True, "errors": [], "commands_attempted": "admit" in self.log}


class FakeVideo:
    failure = None

    def __init__(self, clock):
        self.clock = clock
        self.age = 0.0
        self.epoch = 3
        self.source = 1000
        self.generation = 0

    def start(self):
        pass

    def stop(self):
        pass

    def metadata(self):
        return {
            "stream_generation": self.generation,
            "decode_generation": self.generation,
            "session_epoch": self.epoch,
            "recv_mono_s": self.clock() - self.age,
            "timestamp_us": self.source,
        }

    def images(self):
        return dict.fromkeys(contract.CAMERAS, np.zeros((2, 3, 3), np.uint8)), self.metadata()


def rig(args=None, clock=time.monotonic, *, joint_only=False):
    r, v = FakeRobot(clock), FakeVideo(clock)
    interface = TeleavatarV2JointSDKInterface(args or main.Args(), robot=r, video=v, clock=clock, joint_only=joint_only)
    interface.connect()
    return interface, r, v


def test_wire_observation_repeat_sequence_and_expiry():
    t = [100.0]
    i, r, v = rig(clock=lambda: t[0])
    r.advance = False
    v.age = 0.09
    obs = i.get_policy_observation("pick")
    assert obs["_ee_observed_at"] == pytest.approx(t[0] - 0.09)
    state = obs["observation/state"]
    assert state.dtype == np.float32
    assert state.shape == (48,)
    np.testing.assert_array_equal(state[7::8], np.zeros(6))
    np.testing.assert_allclose(joints(state), BASE)
    np.testing.assert_array_equal(state[16:23], 2.0)
    np.testing.assert_array_equal(state[40:47], 5.0)
    assert set(obs) == {
        "prompt",
        "observation/state",
        "_ee_observed_at",
        *("observation/images/" + x for x in contract.CAMERAS),
    }
    v.age = 0.0
    t[0] += 1.1
    with pytest.raises(RuntimeError, match="Stale joint state"):
        i.get_policy_observation("")
    assert not i.close()["commands_attempted"]


@pytest.mark.parametrize(
    ("failure", "msg"),
    [
        ("video_stale", "age"),
        ("state_stale", "Stale"),
        ("skew", "skew"),
        ("source", "clock"),
        ("video_epoch", "epoch"),
        ("epoch", "epoch"),
        ("generation", "generation"),
        ("flags", "session"),
        ("session_dof", "session"),
        ("fsm", "dual-arm"),
        ("reject", "reject="),
        ("tracking", "tracking"),
        ("nan", "feedback"),
        ("dof", "DOF"),
        ("fresh", "freshness"),
        ("mask", "Stale"),
        ("fault", "dual-arm"),
        ("machine", "dual-arm"),
    ],
)
def test_faults_before_admission(failure, msg):
    cfg = main.Args(publish=True, max_source_skew=0.01)
    i, r, v = rig(cfg)
    if failure == "video_stale":
        v.age = 2.0
    if failure == "state_stale":
        r.age = 2.0
    if failure == "skew":
        v.age = 0.3
    if failure == "source":
        v.source = 20000
    if failure == "video_epoch":
        v.epoch = 1
    if failure == "generation":
        r.info["generation"] = 9
    if failure == "flags":
        r.info["flags"] = 1
    if failure == "session_dof":
        r.info["arm_dof"] = 6

    def edit(s):
        if failure == "epoch":
            s["session_epoch"] += 1
        if failure == "fsm":
            s["fsm"] = 5
        if failure == "reject":
            s["arm"][1]["last_reject"] = 11
        if failure == "tracking":
            s["arm"][0]["tracking_error"] = np.inf
        if failure == "nan":
            s["arm"][0]["joint"]["effort"][1] = np.nan
        if failure == "dof":
            s["arm"][1]["joint"]["dof"] = 6
        if failure == "fresh":
            s["arm"][1]["joint"]["fresh"] = False
        if failure == "mask":
            s["fresh_mask"] ^= 128
        if failure == "fault":
            s["fault_active"] = 1
        if failure == "machine":
            s["machine_error_code"] = 5

    r.state_edit = edit
    with pytest.raises(RuntimeError, match=msg):
        i.enable_output()
    assert i.phase == Phase.LATCHED_STOP
    assert "admit" not in r.log
    i.close()


def test_hold_supervision_after_camera_loss():
    i, r, v = rig(main.Args(publish=True))
    i.enable_output()
    assert i.phase == Phase.HOLDING
    v.age = 2.0
    end = time.monotonic() + 0.5
    while not r.halted and time.monotonic() < end:
        time.sleep(0.005)
    assert r.halted
    with pytest.raises(RuntimeError, match="latched"):
        i.submit(ACTION, time.monotonic())
    assert not r.writes
    i.close()


class Policy:
    def __init__(self, args, interface, r):
        self.args = args
        self.interface = interface
        self.robot = r
        self.queries = []
        self.mutate = lambda _chunk: None
        self.extra = {}
        self.delay = 0.0

    def get_server_metadata(self):
        return metadata(self.args)

    def infer(self, obs):
        assert "_ee_observed_at" not in obs
        self.queries.append((threading.current_thread().name, dict(obs)))
        if self.delay:
            time.sleep(self.delay)
        actions = np.tile(ACTION, (12, 1))
        actions[:, 0] += 0.001 * min(len(self.queries), 8)
        actions[:, 7], actions[:, 15] = 2.0, -1.6
        self.mutate(actions)
        return {"actions": actions, "rtc/chunk_id": len(self.queries), "rtc/action_horizon": 12, **self.extra}

    def reset(self):
        self.robot.log.append("reset")

    def close(self):
        self.robot.log.append("policy.close")


@pytest.mark.parametrize("rtc", [False, True])
@pytest.mark.parametrize("publish", [False, True])
def test_playback_end_to_end(*, rtc, publish):
    args = main.Args(
        publish=publish,
        rtc=rtc,
        max_steps=9,
        rtc_execution_horizon=3,
        rtc_inference_delay=1,
        rtc_warmup_steps=1,
        rtc_calibration_steps=1,
        open_loop_horizon=3,
    )
    i, r, _ = rig(args)
    p = Policy(args, i, r)
    preflights = []
    original = i.preflight

    def validate(chunk):
        preflights.append(chunk.copy())
        original(chunk)

    i.preflight = validate
    main.run_policy(args, i, p)
    i.close()
    assert len(r.writes) == (9 if publish else 0)
    assert r.log.index("stop") < r.log.index("policy.close") < r.log.index("close")
    assert len(preflights) >= 2
    if rtc:
        assert any("rtc-infer" in thread for thread, _ in p.queries)
        assert len(p.queries) >= 4
        assert p.queries[0][1]["rtc/prev_chunk_id"] == 0
        assert p.queries[2][1]["rtc/prev_chunk_id"] == 0
    else:
        assert len(preflights[0]) == 12
        assert preflights[1][0, 0] == pytest.approx(preflights[0][2, 0])
    if publish:
        assert r.writes[0][1] == pytest.approx([0.0, 1.0])
    else:
        assert "admit" not in r.log


@pytest.mark.parametrize("fault", ["tail", "prefix", "stale", "trained_delay", "dimension", "authority", "chassis"])
def test_playback_fault_cleanup(fault):
    args = main.Args(
        publish=True,
        max_steps=1,
        rtc=fault in ("prefix", "trained_delay"),
        rtc_inference_delay=1,
        rtc_calibration_steps=0,
        require_authority_flag=fault == "authority",
        sensor_timeout=0.05 if fault == "stale" else 1.0,
    )
    i, r, _ = rig(args)
    p = Policy(args, i, r)
    if fault == "tail":
        p.mutate = lambda a: a.__setitem__((-1, 0), 4)
    if fault == "prefix":
        p.extra = {"rtc/prefix_shortfall": 1}
    if fault == "stale":
        p.delay = 0.08
    if fault == "trained_delay":
        p.get_server_metadata = lambda: {**metadata(args), "rtc_mode": "TRAINED", "rtc_training_max_delay": 1}
        p.delay = 0.08
    if fault in ("dimension", "chassis"):
        p.infer = lambda _obs: {"actions": np.zeros((12, 20 if fault == "dimension" else 19))}
    if fault == "authority":
        p.mutate = lambda _a: setattr(r, "state_edit", lambda s: s.update(authority_active=0))
    with pytest.raises((RuntimeError, ValueError), match="limit|shortfall|Expired|delay|Expected|authority|latched"):
        main.run_policy(args, i, p)
    i.close()
    assert not r.writes
    assert r.log.index("stop") < r.log.index("policy.close")


def test_zero_dry_run_and_safe_duration():
    args = zero_sdk.Args(duration=0, max_joint_vel=0.1)
    i, r, _ = rig(args)
    start = BASE.copy()
    start[0] += 0.3
    r.last = start
    path, travel, duration = zero_sdk.home_path(start, BASE, args, i.guard)
    np.testing.assert_allclose(joints(path[-1]), BASE)
    assert duration >= travel / 0.1 - 1e-10
    np.testing.assert_allclose(np.diff(joints(path), axis=0)[:, 0], -0.3 / len(path))
    zero_sdk.run(args, i)
    assert "admit" not in r.log
    i.close()


def test_zero_converges_simultaneously_or_times_out():
    for follows in (True, False):
        args = zero_sdk.Args(
            duration=0.1, publish=True, total_timeout=1.0, right_home=tuple(BASE[7:] + 0.06), max_joint_vel=1.0
        )
        i, r, _ = rig(args, joint_only=True)
        r.follow = follows
        begin = time.monotonic()
        if follows:
            zero_sdk.run(args, i)
            assert time.monotonic() - begin >= 0.5
        else:
            with pytest.raises(TimeoutError, match="converge"):
                zero_sdk.run(args, i)
        i.close()
        assert r.log[-2:] == ["stop", "close"]


def marked_canvas():
    y, x = np.ogrid[:2720, :1280]
    rgb = np.empty((2720, 1280, 3), dtype=np.uint8)
    rgb[:, :, 0] = (x // 11 + y // 23) % 255
    rgb[:, :, 1] = y % 251
    rgb[:, :, 2] = x % 253
    return rgb


def test_six_eye_coordinates_and_letterbox():
    from openpi_client import image_tools

    rgb = marked_canvas()
    eyes = crop_eyes(rgb)
    boxes = (
        (160, 0, 1120, 960),
        (160, 960, 1120, 1920),
        (0, 1920, 640, 2320),
        (640, 1920, 1280, 2320),
        (0, 2320, 640, 2720),
        (640, 2320, 1280, 2720),
    )
    for key, (x, y, x2, y2) in zip(EYES, boxes, strict=True):
        np.testing.assert_array_equal(eyes[key], rgb[y:y2, x:x2])
    assert VIEWS == {
        "head_camera": "head_left_eye",
        "left_color": "left_wrist_right_eye",
        "right_color": "right_wrist_left_eye",
    }
    v = SDKH265VideoInterface(FakeRobot(time.monotonic), resize=True)

    class Frame:
        def to_ndarray(self, format):
            assert format == "rgb24"
            return rgb

    v.latest = (Frame(), {"recv_mono_s": time.monotonic(), "stream_generation": 0}, 0)
    images, _ = v.images()
    assert images is v.images()[0]
    for k, eye in VIEWS.items():
        np.testing.assert_array_equal(images[k], image_tools.resize_with_pad(eyes[eye], 224, 224))
        assert not images[k].flags.writeable


@pytest.fixture(scope="module", params=[0, 2], ids=["all-I", "P-B"])
def bitstream(request):
    bframes = request.param
    encoder = av.CodecContext.create("libx265", "w")
    encoder.width, encoder.height, encoder.pix_fmt = 1280, 2720, "yuv420p"
    encoder.time_base = Fraction(1, 45)
    encoder.framerate = Fraction(45)
    keyint = 6 if bframes else 1
    encoder.options = {
        "preset": "ultrafast",
        "x265-params": f"pools=none:frame-threads=1:log-level=error:repeat-headers=1:"
        f"bframes={bframes}:b-adapt=0:keyint={keyint}:min-keyint={keyint}:scenecut=0:open-gop=0:lossless=1",
    }
    encoder.open()
    packets = []
    for j in range(18 if bframes else 20):
        f = av.VideoFrame(1280, 2720, "yuv420p")
        for plane, value in zip(f.planes, (35 + j * 6, 128, 128), strict=True):
            plane.update(bytes([value]) * plane.buffer_size)
        f.pts = j
        packets.extend(encoder.encode(f))
    packets.extend(encoder.encode(None))
    units = [
        {
            "data": bytes(p),
            "width": 1280,
            "height": 2720,
            "source": 2,
            "key_frame": p.is_keyframe,
            "seq": i,
            "session_epoch": 3,
            "stream_generation": 0,
            "layout_version": 1,
            "timestamp_us": 10000 + round(p.pts * 1_000_000 / 45),
            "recv_time_us": 0,
        }
        for i, p in enumerate(packets)
    ]
    assert all(u["key_frame"] for u in units) if not bframes else any(p.dts != p.pts for p in packets)
    return bframes, units


@pytest.fixture(scope="module", params=["hevc", "hevc_cuvid"])
def backend(request):
    name = request.param
    if name == "hevc_cuvid" and not Path("/dev/nvidia0").exists():
        try:
            create_decoder(name)
        except (ValueError, av.FFmpegError, OSError) as exc:
            pytest.skip(f"CUVID hardware unavailable: {exc}")
    return name


def test_forced_cuvid_open_or_explicit_failure(bitstream):
    _, units = bitstream
    video = SDKH265VideoInterface(FakeRobot(time.monotonic), video_decoder="hevc_cuvid")
    try:
        for unit in units:
            video.feed(dict(unit, recv_mono_s=time.monotonic()))
    except (ValueError, av.FFmpegError, OSError):
        assert not Path("/dev/nvidia0").exists()
        assert video.latest is None
    else:
        assert video.metadata()
        assert video.opened_backend == "hevc_cuvid"
    assert video.name == "hevc_cuvid"
    assert not video.stats["hardware_fallbacks"]


def test_pyav_real_pts_matching_and_recovery(bitstream, backend):
    bframes, units = bitstream
    seen = []
    keys = {}
    picture_types = set()

    class VerifiedDecoder(SDKH265VideoInterface):
        def _decoded(self, frame):
            super()._decoded(frame)
            meta = self.metadata()
            # Luma embeds the encoder's display index; input sequence is decode order.
            assert memoryview(frame.planes[0])[0] == 35 + round((meta["timestamp_us"] - 10000) * 45 / 1_000_000) * 6
            assert meta["recv_mono_s"] == keys[meta["seq"]]
            seen.append(meta["seq"])
            picture_types.add(int(frame.pict_type))

    v = VerifiedDecoder(FakeRobot(time.monotonic), sensor_timeout=2.0, video_decoder=backend)
    for unit in units:
        at = keys[unit["seq"]] = time.monotonic()
        v.feed(dict(unit, recv_mono_s=at))
    # Some access units produce multiple frames; an offline EOS also emits the delayed tail.
    for picture in v.codec.decode(None):
        v._decoded(picture)  # noqa: SLF001
    assert sorted(seen) == list(range(len(units)))
    assert v.opened_backend == backend
    if backend == "hevc":
        assert picture_types == ({1, 2, 3} if bframes else {1})
    display = [units[i]["timestamp_us"] for i in seen]
    assert display == sorted(display)
    if bframes:
        assert any(a > b for a, b in itertools.pairwise(seen))
    else:
        assert all(u["key_frame"] for u in units)
    images, meta = v.images()
    assert images["left_color"].shape == (400, 640, 3)
    assert meta == v.images()[1]
    assert v.stats["rgb_conversions"] == 1
    print("HEVC end-to-end", bframes, v.diagnostics())
    # New epoch with a P access unit must invalidate the previous RGB cache.
    tail = dict(units[-1], recv_mono_s=time.monotonic(), seq=1000, key_frame=False, session_epoch=4)
    v.feed(tail)
    with pytest.raises(RuntimeError, match="No decoded"):
        v.images()
    for i, unit in enumerate(units):
        at = keys[1001 + i] = time.monotonic()
        v.feed(dict(unit, seq=1001 + i, recv_mono_s=at, session_epoch=4))
    assert v.metadata()["session_epoch"] == 4


@pytest.mark.parametrize(
    "breakage", ["gap", "regression", "overflow", "epoch", "size", "source", "headers", "corrupt", "age"]
)
def test_decoder_break_invalidates_cached_views(breakage):
    r = FakeRobot(time.monotonic)
    v = SDKH265VideoInterface(r, decoder_factory=lambda _name: ImmediateCodec())
    p = packet()
    v.feed(p)
    assert v.metadata()["seq"] == 8
    f = dict(p, seq=9, timestamp_us=2, key_frame=False)
    if breakage == "gap":
        f["seq"] = 55
    if breakage == "regression":
        f["seq"] = 7
    if breakage == "overflow":
        r.resets = 1
        with pytest.raises(RuntimeError, match="GOP"):
            v.metadata()
        f["stream_generation"] = 1
    if breakage == "epoch":
        f["session_epoch"] = 7
    if breakage == "size":
        f["height"] = 500
    if breakage == "source":
        f["source"] = 1
    if breakage == "headers":
        f.update(seq=80, key_frame=True, data=b"bad")
    if breakage == "corrupt":
        v.codec = ImmediateCodec(corrupt=True)
    if breakage == "age":
        f["recv_mono_s"] -= 100.0
    v.feed(f)
    with pytest.raises(RuntimeError, match="No decoded"):
        v.metadata()
    v.feed(dict(p, seq=f["seq"] + 1, stream_generation=r.resets))
    assert v.metadata()["seq"] == f["seq"] + 1


@pytest.mark.parametrize("locked", [None, 1])
def test_locked_layout_mismatch_survives_next_keyframe(locked):
    v = SDKH265VideoInterface(
        FakeRobot(time.monotonic), decoder_factory=lambda _: ImmediateCodec(), layout_version=locked
    )
    p = packet()
    v.feed(p)
    assert v.metadata()["seq"] == 8
    v.feed(dict(p, seq=9, timestamp_us=2, layout_version=999))
    for seq in (10, 11):
        for read in (v.metadata, v.images):
            with pytest.raises(ValueError, match="Locked layout_version mismatch: expected 1, got 999"):
                read()
        assert v.stats["decoded"] == 1
        v.feed(dict(p, seq=seq, timestamp_us=seq))


def packet():
    data = b"".join(b"\x00\x00\x01" + bytes([kind << 1, 1, 3]) for kind in (32, 33, 34, 19))
    return {
        "seq": 8,
        "width": 1280,
        "height": 2720,
        "key_frame": True,
        "session_epoch": 3,
        "source": 2,
        "layout_version": 1,
        "stream_generation": 0,
        "recv_mono_s": time.monotonic(),
        "timestamp_us": 1,
        "data": data,
    }


class ImmediateCodec:
    def __init__(self, *, corrupt=False):
        self.corrupt = corrupt

    def decode(self, packet):
        class Frame:
            width = 1280
            height = 2720
            is_corrupt = self.corrupt
            pts = packet.pts
            opaque = packet.opaque

        return [Frame()]


@pytest.mark.parametrize("at", ["create", "open", "first", "runtime"])
def test_decoder_falls_back_for_lifetime(at):
    class Hardware:
        count = 0

        def decode(self, pkt):
            self.count += 1
            if self.count == (2 if at == "runtime" else 1):
                raise OSError("device unavailable")
            return ImmediateCodec().decode(pkt)

    def factory(name):
        if name == "hevc_cuvid":
            if at in {"create", "open"}:
                raise OSError(at)
            return Hardware()
        assert name == "hevc"
        return ImmediateCodec()

    v = SDKH265VideoInterface(FakeRobot(time.monotonic), video_decoder="auto", decoder_factory=factory)
    p = packet()
    v.feed(p)
    if at == "runtime":
        assert v.metadata()["seq"] == 8
        v.feed(dict(p, seq=9, key_frame=False))
    if at in ("first", "runtime"):
        with pytest.raises(RuntimeError, match="No decoded"):
            v.metadata()
        v.feed(dict(p, seq=v.last_packet["seq"] + 1, key_frame=False))
        with pytest.raises(RuntimeError, match="No decoded"):
            v.metadata()
    v.feed(dict(p, seq=20))
    assert v.name == "hevc"
    assert v.metadata()["seq"] == 20


def test_pts_bound_unmatched_and_delayed_expiry():
    class Delay:
        def decode(self, _):
            return []

    t = [time.monotonic()]
    v = SDKH265VideoInterface(
        FakeRobot(time.monotonic), sensor_timeout=0.5, decoder_factory=lambda _n: Delay(), clock=lambda: t[0]
    )
    p = packet()
    t[0] = p["recv_mono_s"]
    for i in range(66):
        v.feed(dict(p, seq=i, timestamp_us=i + 1, key_frame=i == 0))
        assert len(v.pending) <= 64
    assert v.stats["pts_overflow"] == 1
    v.feed(dict(p, seq=66))

    class Frame:
        pts = -1

    v._decoded(Frame())  # noqa: SLF001
    v.feed(dict(p, seq=67))
    Frame.pts = p["timestamp_us"]
    Frame.opaque = (v.generation, 67, Frame.pts)
    t[0] += 1.0
    v._decoded(Frame())  # noqa: SLF001
    assert v.stats["unmatched_pts"] == v.stats["expired_output"] == 1


def test_decoder_stop_timeout_retain_native_reader():
    entered = threading.Event()
    release = threading.Event()
    r = FakeRobot(time.monotonic)

    def blocked(_):
        entered.set()
        release.wait(2.0)

    r.take_video_frame = blocked
    v = SDKH265VideoInterface(r)
    v.start()
    assert entered.wait(1.0)
    try:
        with pytest.raises(TimeoutError, match="draining"):
            v.stop(0.01)
    finally:
        release.set()
        v.stop()


def test_repository_rtc_transport_fault_matrix(tmp_path):
    # Includes blocked WS send/receive, bootstrap cancellation, expired pop/install, tail blend and prefix shortfall.
    process(
        sys.executable,
        ["-m", "pytest", "-q", REPO / "packages/openpi-client/src/openpi_client/rtc_test.py", "-p", "no:cacheprovider"],
        cwd=tmp_path,
    )


def test_chassis_capability_limits_and_submission():
    args = main.Args(publish=True, enable_chassis=True)
    i, r, _ = rig(args)
    i.enable_output()
    action = np.r_[ACTION, 0.01, -0.02, 0.03]
    i.preflight(action[None, :])
    i.submit(action, time.monotonic())
    np.testing.assert_allclose(r.writes[-1][3], action[16:])
    action[-1] = 1.0
    with pytest.raises(ValueError, match="Chassis velocity"):
        i.submit(action, time.monotonic())
    i.close()


def test_recovered_gop_invalidates_pending_policy_chunk():
    # Strict mode immediately aborts on any video discontinuity.
    i, r, v = rig(main.Args(publish=True, strict_video_continuity=True))
    i.enable_output()
    stamp = i.get_policy_observation("")["_ee_observed_at"]
    v.generation += 1
    with pytest.raises(RuntimeError, match="discontinuity|latched"):
        i.submit(ACTION, stamp)
    assert not r.writes
    i.close()
    # Default practical mode allows transient single-frame video recovery within sensor_timeout.
    i2, r2, v2 = rig(main.Args(publish=True, strict_video_continuity=False))
    i2.enable_output()
    stamp2 = i2.get_policy_observation("")["_ee_observed_at"]
    v2.generation += 1
    i2.submit(ACTION, stamp2)
    assert len(r2.writes) == 1
    i2.close()


def test_optional_slow_takeoff():
    i, _, _ = rig(main.Args(publish=True, takeoff_max_vel=0.1))
    i.enable_output()
    action = ACTION.copy()
    action[0] += 0.01
    try:
        with pytest.raises(ValueError, match="takeoff velocity"):
            i.preflight(action[None])
    finally:
        i.close()


def test_checkpoint_transforms_use_exact_wire_layout(tmp_path):
    code = """
import sys,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from openpi.policies import teleavatar_v2_policy as policy
from openpi.models.model import ModelType
assert Path(policy.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
from examples.teleavatar_v2_sdk.tests.deployment_test import rig
from examples.teleavatar_v2_sdk.lib.sdk_loader import load_sdk
interface,robot,_=rig()
robot.get_state=load_sdk()._offline_snapshot
obs=interface.get_policy_observation("test")
state=obs["observation/state"]
assert state.shape==(48,)
raw=np.zeros((4,76),np.float32)
raw[:,:7]=state[:7]+.01
raw[:,8:15]=state[8:15]-.02
raw[:,39]=1.5
raw[:,47]=-1.2
raw[:,73:76]=[.01,.02,-.03]
imgs={'observation/images/'+k:np.zeros((10,12,3),np.uint8) for k in ('head_camera','left_color','right_color')}
for chassis,delta in ((False,False),(True,True)):
    opts=dict(include_chassis_actions=chassis,use_delta_joint_actions=delta)
    encoded=policy.TeleavatarInputs(model_type=ModelType.PI05,**opts)({'observation/state':state,**imgs,'action':raw,'prompt':'test'})
    result=policy.TeleavatarOutputs(**opts)(encoded)['actions']
    expected=np.column_stack((raw[:,:7],raw[:,39],raw[:,8:15],raw[:,47]))
    if chassis:expected=np.column_stack((expected,raw[:,73:76]))
    np.testing.assert_allclose(result,expected,atol=1e-6)
    if not chassis:
        interface.preflight(result)
        interface.submit(result[0],obs["_ee_observed_at"])
        np.testing.assert_allclose(interface.dry_last,np.r_[expected[0,:7],expected[0,8:15]],atol=1e-6)
interface.close()
"""
    process(sys.executable, ["-c", code, REPO / "src"], cwd=tmp_path)


def test_observe_only_screenshots_without_policy(tmp_path, monkeypatch):
    args = main.Args(observe_only=True, screenshot_dir=str(tmp_path))
    interface, robot, video = rig(args)
    robot.video_stats = robot.link_stats = video.diagnostics = dict
    read = video.metadata
    video.metadata = lambda: {**read(), "decoded_mono_s": time.monotonic()}
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: interface)
    monkeypatch.setattr(main, "run_policy", lambda *_: pytest.fail("observe-only called policy"))
    main.main(args)
    assert {p.stem for p in tmp_path.glob("*.png")} == set(contract.CAMERAS)
    assert "admit" not in robot.log
    assert "write" not in robot.log


def test_close_retries_after_decoder_timeout():
    i, r, v = rig()

    def stalled():
        raise TimeoutError("decoder draining")

    v.stop = stalled
    assert not i.close()["complete"]
    assert r.halted
    assert "close" not in r.log
    v.stop = lambda: None
    assert i.close()["complete"]
    assert i.close()["complete"]
    assert r.log.count("close") == 1


def test_home_requires_only_dual_arm_feedback():
    args = zero_sdk.Args()
    i, r, v = rig(args, joint_only=True)
    v.metadata = lambda: pytest.fail("Home requested a camera")
    i.wait_for_initial_data()
    zero_sdk.run(args, i)
    assert not r.writes
    assert i.close()["complete"]


def test_lossy_composite_eye_markers(backend):
    rgb = np.zeros((2720, 1280, 3), dtype=np.uint8)
    colors = np.array(
        [[160, 60, 40], [30, 170, 60], [60, 90, 200], [200, 160, 40], [160, 40, 180], [40, 175, 180]], np.uint8
    )
    for color, (x, y, x2, y2) in zip(colors, EYES.values(), strict=True):
        rgb[y:y2, x:x2] = color
        rgb[y + 24 : y + 64, x + 16 : x + 60] = [240, 240, 240]
    codec = av.CodecContext.create("libx265", "w")
    codec.width, codec.height, codec.pix_fmt = 1280, 2720, "yuv420p"
    codec.time_base = Fraction(1, 45)
    codec.options = {"preset": "ultrafast", "x265-params": "pools=none:frame-threads=1:log-level=error:keyint=1:crf=28"}
    picture = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    packets = list(codec.encode(picture)) + list(codec.encode(None))
    assert len(packets) == 1
    v = SDKH265VideoInterface(FakeRobot(time.monotonic), video_decoder=backend)
    v.feed(dict(packet(), data=bytes(packets[0])))
    for decoded in v.codec.decode(None):  # Offline EOS includes the CUVID pipeline tail.
        v._decoded(decoded)  # noqa: SLF001
    decoded_eyes = crop_eyes(v.latest[0].to_ndarray(format="rgb24"))
    for i, eye in enumerate(EYES):
        np.testing.assert_allclose(decoded_eyes[eye][120, 120], colors[i], atol=8)
        np.testing.assert_allclose(decoded_eyes[eye][40, 30], [240] * 3, atol=8)
    images, _ = v.images()
    for camera, eye in VIEWS.items():
        image = images[camera]
        np.testing.assert_allclose(image[120, 120], colors[list(EYES).index(eye)], atol=8)
        np.testing.assert_allclose(image[40, 30], [240] * 3, atol=8)


def test_real_snapshot_to_wire():
    interface, robot, _ = rig()
    robot.get_state = sdk_loader.load_sdk()._offline_snapshot  # noqa: SLF001
    raw, wire, _ = interface._state(motion=False)  # noqa: SLF001
    expected = np.zeros(48, dtype=np.float32)
    for side in (0, 1):
        axes = np.arange(1, 8) + 8 * side
        positions = (1 if side == 0 else -1) * (0.25 + axes / 64)
        for start, values in zip((0, 16, 32), (positions, 16 + axes, 32 + axes), strict=True):
            expected[start + 8 * side : start + 8 * side + 7] = values
        ee = raw["arm"][side]["ee"]
        np.testing.assert_array_equal(ee["position"], np.arange(3) + 8 * side)
        np.testing.assert_array_equal(ee["orientation"], np.arange(4) + 3 + 8 * side)
    np.testing.assert_array_equal(raw["chassis"]["wheel_velocity"], np.arange(4) + 10)
    np.testing.assert_array_equal(wire, expected)
    interface.close()


def test_pyav_real_online_latency(bitstream, backend):
    bframes, units = bitstream
    seen, age, arrivals = [], [], []

    class OnlineDecoder(SDKH265VideoInterface):
        def _decoded(self, frame):
            super()._decoded(frame)
            views, meta = self.images()
            assert set(views) == set(VIEWS)
            seen.append(meta["seq"])
            age.append((time.monotonic() - meta["recv_mono_s"]) * 1000)

    v = OnlineDecoder(FakeRobot(time.monotonic), video_decoder=backend, sensor_timeout=2)
    first = None
    start = time.monotonic()
    for i, unit in enumerate(units):
        time.sleep(max(0, start + i / 45 - time.monotonic()))
        at = time.monotonic()
        arrivals.append(at)
        v.feed(dict(unit, recv_mono_s=at))
        if seen and first is None:
            first = time.monotonic() - start
    assert len(seen) == len(set(seen))
    assert first is not None
    tail = len(units) - len(seen)
    assert tail == len(v.pending)
    if not bframes:
        assert 0 <= tail <= int(backend == "hevc_cuvid")
    print(
        "45Hz online",
        backend,
        "B frames",
        bframes,
        "actual Hz",
        (len(units) - 1) / (arrivals[-1] - arrivals[0]),
        "first_ms",
        first * 1000,
        "online",
        len(seen),
        "tail",
        tail,
        "AU to RGB ms P50/P95/P99",
        np.percentile(age, [50, 95, 99]).tolist(),
    )


@pytest.mark.parametrize("bad", [None, True, 0, -1, 1.5, "1", 2**63, "duplicate", "missing"])
def test_decoder_rejects_ambiguous_pts(bad):
    v = SDKH265VideoInterface(FakeRobot(time.monotonic), decoder_factory=lambda _: SimpleNamespace(decode=lambda _: []))
    p = packet()
    v.feed(p)
    second = dict(p, seq=9, timestamp_us=p["timestamp_us"] if bad == "duplicate" else bad)
    if bad == "missing":
        del second["timestamp_us"]
    v.feed(second)
    assert not v.pending
    assert v.codec is None
    assert v.latest is None
    assert v.generation == 1


@pytest.mark.parametrize("backend_name", ["hevc", "hevc_cuvid", "auto"])
def test_decoder_preserves_application_exception(backend_name):
    v = SDKH265VideoInterface(
        FakeRobot(time.monotonic), video_decoder=backend_name, decoder_factory=lambda _: ImmediateCodec()
    )

    def reject(_):
        raise AssertionError("pixel mismatch")

    v._decoded = reject  # noqa: SLF001
    with pytest.raises(AssertionError, match="pixel mismatch"):
        v.feed(packet())
    assert not v.stats["hardware_fallbacks"]


@pytest.mark.parametrize("rtc", [False, True])
def test_late_wake_and_inference_cadence(monkeypatch, *, rtc):
    from openpi_client import rtc as broker_module

    from examples.teleavatar_v2_sdk.lib import sdk_interface

    args = main.Args(rtc=rtc, max_steps=45, open_loop_horizon=3)
    period = 1 / args.control_frequency
    submitted = []

    class Clock:
        t = 100.0
        late = True

        def monotonic(self):
            return self.t

        def sleep(self, d):
            self.t += d
            if len(submitted) == 2 and self.late:
                self.t += 0.9 * period
                self.late = False

    clock = Clock()
    interface, robot, _ = rig(args, clock.monotonic)
    policy = Policy(args, interface, robot)
    monkeypatch.setattr(main, "time", clock)
    monkeypatch.setattr(sdk_interface, "time", clock)
    original = interface.submit

    def submit(*a, **kw):
        stamp = original(*a, **kw)
        submitted.append(stamp)
        clock.t += 0.25 * period
        return stamp

    interface.submit = submit
    infer = policy.infer

    def delayed(obs):
        if len(submitted) == 6:
            clock.t += 2.7 * period
        return infer(obs)

    policy.infer = delayed

    class Broker:
        def __init__(self, *_args, **_kw):
            pass

        def infer(self, supplier):
            obs = supplier()
            stamp = obs.pop("_ee_observed_at")
            actions = policy.infer(obs)["actions"]
            return {"actions": actions[0], "rtc/observed_at": stamp}

        def close(self):
            policy.close()

    monkeypatch.setattr(broker_module, "RTCActionBroker", Broker)
    main.run_policy(args, interface, policy)
    intervals = np.diff(submitted) / period
    assert intervals.min() >= 0.8 - 1e-9
    assert intervals.max() > 2.5
    np.testing.assert_allclose(intervals[-30:], 1, atol=1e-9)


def test_rtc_broker_and_decoder_timeout_retain_original(monkeypatch):
    from openpi_client import websocket_client_policy

    args = main.Args(
        rtc=True,
        rtc_warmup_steps=0,
        rtc_calibration_steps=0,
        rtc_inference_delay=1,
        rtc_execution_horizon=2,
        rtc_max_wait_s=0.03,
        max_steps=4,
    )
    interface, robot, video = rig(args)
    client = Policy(args, interface, robot)
    release, worker = threading.Event(), threading.Event()
    decoder = SDKH265VideoInterface(robot)

    def blocked_reader(_):
        release.wait(3.0)

    robot.take_video_frame = blocked_reader
    decoder.start()
    video.stop = lambda: decoder.stop(0.02)
    infer = client.infer

    def slow(obs):
        if threading.current_thread().name.startswith("rtc-infer"):
            worker.set()
            release.wait(3.0)
        return infer(obs)

    client.infer = slow
    submit = interface.submit
    primary = ValueError("playback fault")

    def failing(*a, **kw):
        if len(client.queries) and interface.first_action is not None:
            assert worker.wait(1.0)
            raise primary
        return submit(*a, **kw)

    interface.submit = failing
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: interface)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **_: client)
    try:
        with pytest.raises(ValueError, match="playback fault") as caught:
            main.main(args)
        assert caught.value is primary
        report = primary.cleanup_report
        assert "worker still running" in report["transport"]
        assert any("Decoder still draining" in e for e in report["interface"]["errors"])
        assert robot.log.index("stop") < robot.log.index("policy.close")
        assert "close" not in robot.log
    finally:
        release.set()
        decoder.stop()
    assert primary.cleanup_session.close()[1] == []
    assert interface.closed


@pytest.mark.parametrize("fault", ["left_source", "right_source", "hidden_sample", "queue_gap"])
def test_home_requires_unbroken_callback_history(fault):
    args = zero_sdk.Args(publish=True, duration=0, total_timeout=0.8)
    i, r, _ = rig(args, joint_only=True)
    drain = r.drain_feedback

    def corrupted_batch():
        _, batch = drain()
        if fault == "queue_gap":
            return True, batch
        for s in batch:
            if fault in ("left_source", "right_source"):
                s["arm"][int(fault == "right_source")]["joint"]["sample_time_us"] = 1000
        if fault == "hidden_sample" and batch:
            # Mimic a bad intermediate callback followed by a healthy latest snapshot.
            hidden = deepcopy(batch[-1])
            hidden["arm"][1]["joint"]["position"][0] += 0.10
            batch.insert(len(batch) - 1, hidden)
        return False, batch

    r.drain_feedback = corrupted_batch
    try:
        with pytest.raises(TimeoutError, match="converge"):
            zero_sdk.run(args, i)
    finally:
        i.close()


@pytest.mark.parametrize("health", ["state_absent", "one_arm", "unknown_layout", "no_key"])
def test_probe_with_unhealthy_inputs(health, monkeypatch, capsys):
    args = main.Args(observe_only=True)
    i, r, v = rig(args)
    r.video_stats = r.link_stats = dict
    v.diagnostics = lambda: {"decoder": "hevc", "reason": health}
    r.video_drops = lambda: [{"reason": "keyframe_filter", "seq": 123}]
    if health == "state_absent":
        r.state_edit = lambda s: s.update(fresh_mask=0)
    elif health == "one_arm":
        r.info["flags"] = 1
    else:

        def no_image():
            raise RuntimeError(health)

        v.images = no_image
    original = v.metadata
    v.metadata = lambda: {**original(), "decoded_mono_s": time.monotonic()}
    i.wait_for_initial_data = lambda: pytest.fail("Probe required deployment health")
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: i)
    main.main(args)
    output = capsys.readouterr().out
    for field in ("health_errors", "session", "state", "cert_environment", "tls", "hevc", "keyframe_filter", health):
        assert field in output
    assert "admit" not in r.log


def test_contract_horizon_backend_and_float_overflow():
    args = main.Args(rtc=True)
    m = metadata(args)
    del m["backend"]
    # Legacy serve_policy.py omits backend/action_horizon when RTC is enabled; default mode accepts it.
    contract.validate_metadata(
        {"rtc_enabled": True, "rtc_mode": "GUIDED"}, publish=True, rtc=True, control_frequency=45
    )
    with pytest.raises(ValueError, match="backend"):
        contract.validate_metadata(m, publish=False, rtc=True, control_frequency=45, strict=True)
    policy = SimpleNamespace(infer=lambda _: {"actions": np.zeros((3, 16)), "rtc/action_horizon": 4})
    with pytest.raises(ValueError, match="rtc/action_horizon"):
        main.CheckedPolicy(policy, args, {"action_horizon": 3}).infer({})
    with pytest.raises(ValueError, match="Nonfinite"):
        contract.validate_chunk(np.full((1, 16), np.finfo(np.longdouble).max))


def test_compiled_joint_table_and_hash():
    sdk = sdk_loader.load_sdk()
    info = sdk.abi_metadata()
    limits = JointLimits.load()
    np.testing.assert_array_equal(info["joint_limits"], [limits.lower, limits.upper, limits.velocity])
    stale = SimpleNamespace(
        abi_metadata=lambda: {**info, "joint_config_sha256": "stale"}, monotonic=sdk.monotonic, __file__=sdk.__file__
    )
    sdk_loader.verify(stale, strict_manifest=False)
    with pytest.raises(RuntimeError, match="arm_config.yml"):
        sdk_loader.verify(stale, strict_manifest=True)


def test_strict_manifest_requires_header(tmp_path):
    info = sdk_loader.load_sdk().abi_metadata()
    missing = SimpleNamespace(abi_metadata=lambda: {**info, "horus_dir": str(tmp_path)})
    with pytest.raises(RuntimeError, match="^Missing SDK header$"):
        sdk_loader.verify(missing, strict_manifest=True)


def test_native_stop_between_submit_and_phase_update():
    i, r, _ = rig(main.Args(publish=True))
    i.enable_output()
    submit = r.submit

    def raced(*args):
        submit(*args)
        r.request_cancel()

    r.submit = raced
    try:
        with pytest.raises(RuntimeError, match="latched"):
            i.submit(ACTION, time.monotonic())
        assert i.phase == Phase.LATCHED_STOP
    finally:
        i.close()


def test_software_opaque_mismatch_invalidates_output():
    v = SDKH265VideoInterface(FakeRobot(time.monotonic), decoder_factory=lambda _: ImmediateCodec())
    p = packet()
    v.feed(p)
    v.codec = SimpleNamespace(decode=lambda pkt: [SimpleNamespace(pts=pkt.pts, opaque=(0, 8, 1))])
    v.feed(dict(p, seq=9, timestamp_us=2))
    assert v.stats["opaque_mismatch"] == 1
    with pytest.raises(RuntimeError, match="No decoded"):
        v.metadata()


@pytest.mark.parametrize("frequency", [0.5, 201, np.inf])
def test_frequency_rejected_before_connection(frequency, monkeypatch):
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: pytest.fail("Constructed before validation"))
    with pytest.raises(ValueError, match="frequency|timing"):
        main.main(main.Args(control_frequency=frequency))


def test_rtc_warmup_is_discarded_before_hold():
    args = main.Args(
        publish=True,
        rtc=True,
        max_steps=1,
        rtc_warmup_steps=2,
        rtc_calibration_steps=1,
        rtc_inference_delay=1,
        rtc_execution_horizon=4,
    )
    interface, robot, _ = rig(args)
    policy = Policy(args, interface, robot)
    calls = []
    infer = policy.infer

    def marked(obs):
        calls.append((interface.phase, obs["rtc/prev_chunk_id"]))
        return infer(obs)

    policy.infer = marked
    main.run_policy(args, interface, policy)
    assert robot.log.index("reset") < robot.log.index("admit")
    assert [phase for phase, _ in calls[:-1]] == [Phase.READ_ONLY] * 4
    assert calls[-1] == (Phase.HOLDING, 0)
    assert robot.writes[0][0][0] == pytest.approx(BASE[0] + 0.005)


def test_takeoff_step_and_command_to_feedback_limits():
    guard = JointGuard(JointLimits.load(), max_takeoff_dev_rad=0.005, max_command_dev_rad=0.015)
    row = ACTION.copy()
    row[0] += 0.01
    with pytest.raises(ValueError, match="Takeoff"):
        guard.preflight(row[None], measured=BASE, previous=BASE, dt=1 / 45)
    guard.preflight(row[None], measured=BASE, previous=BASE, dt=1 / 45, takeoff=False)
    row[0] += 0.01
    with pytest.raises(ValueError, match="Command-to-feedback"):
        guard.preflight(row[None], measured=BASE, previous=BASE, dt=1 / 45, takeoff=False)


def test_ergonomic_defaults_layout_autolock_fsm_and_boundary_home():
    # layout_version=None auto-locks to the first received layout (e.g. 2) and rejects subsequent changes.
    v = SDKH265VideoInterface(FakeRobot(time.monotonic), decoder_factory=lambda _: ImmediateCodec())
    p = packet()
    v.feed(dict(p, layout_version=2))
    assert v.layout == 2
    assert v.metadata()["layout_version"] == 2
    v.feed(dict(p, seq=9, timestamp_us=2, layout_version=3))
    assert v.stats["invalid_layout"] == 1
    # allowed_fsm permits UNSPECIFIED(0) when configured, but still rejects ERROR(1) and single-arm(5/6).
    main.Args(allowed_fsm=(0, 4, 7, 8)).validate()
    for bad in (1, 5, 6):
        with pytest.raises(ValueError, match="FSM"):
            main.Args(allowed_fsm=(bad,)).validate()
    # zero_sdk allows starting from a joint resting slightly past limit (within measured_limit_tolerance).
    limits = JointLimits.load(margin=0.0)
    guard = JointGuard(limits)
    edge_start = BASE.copy()
    edge_start[0] = limits.upper[0] + 0.015
    actions, _, _ = zero_sdk.home_path(edge_start, BASE, zero_sdk.Args(), guard)
    assert len(actions) >= 1
    assert actions[0, 0] <= limits.upper[0]


def test_rtc_image_conversion_does_not_block_control_loop():
    i, _, v = rig(main.Args(publish=True))
    i.enable_output()
    entered = threading.Event()
    release = threading.Event()
    orig_images = v.images

    def slow_images():
        entered.set()
        release.wait(1.0)
        return orig_images()

    v.images = slow_images
    worker = threading.Thread(target=lambda: i.get_policy_observation("test"), daemon=True)
    worker.start()
    try:
        assert entered.wait(1.0)
        t0 = time.monotonic()
        i.measured()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert elapsed_ms < 20.0, f"measured() stalled by video.images(): {elapsed_ms:.1f} ms"
    finally:
        release.set()
        worker.join(1.0)
        i.close()


def test_first_state_supplies_epoch_after_ready():
    i, r, _ = rig(main.Args(publish=True), joint_only=True)
    try:
        i.identity = (r.info["generation"], 0)
        i.measured()
        assert i.identity == (r.info["generation"], r.info["session_epoch"])
        r.info["session_epoch"] += 1
        with pytest.raises(RuntimeError, match="epoch"):
            i.measured()
    finally:
        i.close()


def test_zero_wire_state_epoch_with_nonzero_session_epoch():
    i, r, v = rig(main.Args(publish=True))
    r.info["session_epoch"] = 2544585373
    v.epoch = 0
    r.state_edit = lambda s: s.__setitem__("session_epoch", 0)
    i.identity = (r.info["generation"], r.info["session_epoch"])
    i.state_epoch = None
    try:
        obs = i.get_policy_observation("probe")
        assert obs["observation/state"].shape == (48,)
        i.enable_output()
        i.measured()
        # Mid-session state epoch drift (0 -> 9) is still rejected.
        r.state_edit = lambda s: s.__setitem__("session_epoch", 9)
        with pytest.raises(RuntimeError, match="epoch"):
            i.measured()
        # Session info epoch change is also still rejected.
        r.state_edit = lambda s: s.__setitem__("session_epoch", 0)
        r.info["session_epoch"] = 999
        with pytest.raises(RuntimeError, match="epoch"):
            i.measured()
    finally:
        i.close()


def test_perf_recorder_open_loop_rtc_and_analyzer(tmp_path):
    from examples.teleavatar_v2_sdk.lib import perf_recorder

    for rtc in (False, True):
        trace_path = tmp_path / f"perf_{'rtc' if rtc else 'ol'}.jsonl"
        plot_path = tmp_path / f"perf_{'rtc' if rtc else 'ol'}.png"
        csv_dir = tmp_path / f"csv_{'rtc' if rtc else 'ol'}"
        args = main.Args(
            publish=False,
            rtc=rtc,
            max_steps=6,
            open_loop_horizon=4,
            rtc_warmup_steps=1,
            rtc_calibration_steps=1,
            rtc_inference_delay=1,
            rtc_execution_horizon=4,
            perf_trace=str(trace_path),
            perf_plot=str(plot_path),
        )
        i, r, _ = rig(args)
        client = Policy(args, i, r)
        client.extra = {"server_timing": {"infer_ms": 12.5, "prev_total_ms": 13.0}}
        main.run_policy(args, i, client)
        assert trace_path.exists()
        assert plot_path.exists()
        assert plot_path.stat().st_size > 1000
        trace = perf_recorder.load_trace(trace_path)
        assert len(trace["steps"]) == 6
        assert len(trace["infer"]) >= 1
        assert len(trace["obs"]) >= 1
        report = perf_recorder.compute_report(trace)
        assert report["step_count"] == 6
        assert report["metrics"]["inference"]["server_infer_ms"]["p50"] == pytest.approx(12.5)
        assert report["metrics"]["control_loop"]["submit_ms"]["n"] == 6
        text = perf_recorder.format_report(report)
        assert "策略推理时延" in text
        assert "控制循环时延" in text
        csvs = perf_recorder.export_csv(trace, csv_dir)
        assert len(csvs) >= 3
