"""Joint SDK capture, offline export and real training/replay reader regressions."""

# ruff: noqa: SLF001 -- instrument codec and spool boundaries for fault injection.

from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
import io
import json
import multiprocessing
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import av
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.utils import check_timestamps_sync
import numpy as np
import pyarrow.parquet as pq
import pytest
import tyro

from examples.teleavatar_v2.replay_episode import load_episode
from examples.teleavatar_v2_sdk import main
from examples.teleavatar_v2_sdk.lib import lerobot_export
from examples.teleavatar_v2_sdk.lib import rollout_recorder as recorder
from examples.teleavatar_v2_sdk.lib import rollout_spool
from examples.teleavatar_v2_sdk.lib import runner
from examples.teleavatar_v2_sdk.lib.sdk_interface import StepRecord
from examples.teleavatar_v2_sdk.lib.sdk_video_interface import SDKH265VideoInterface
from examples.teleavatar_v2_sdk.tests import deployment_test as deployment

# Physical positions on the SDK canvas, independently of the exporter's crop table.
CAMERAS = {
    "head_camera": ((160, 960, 960, 960), (81, 70, 250), (255, 0, 0)),
    "left_color": ((640, 2320, 640, 400), (145, 24, 10), (0, 255, 0)),
    "right_color": ((0, 1920, 640, 400), (36, 255, 100), (0, 0, 255)),
}
SELECTED = (1, 1, 3, 4, 5)
FPS = 45
T = len(SELECTED)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def bitstream():
    return encode_stream(repeat_headers=True)


def encode_stream(*, repeat_headers, full_range=False, bframes=0):
    encoder = av.CodecContext.create("libx265", "w")
    encoder.width, encoder.height, encoder.pix_fmt = 1280, 2720, "yuv420p"
    encoder.time_base = Fraction(1, FPS)
    encoder.framerate = Fraction(FPS)
    encoder.options = {
        "preset": "ultrafast",
        "x265-params": f"pools=none:frame-threads=1:log-level=error:repeat-headers={int(repeat_headers)}:"
        f"keyint=6:min-keyint=6:bframes={bframes}:b-adapt=0:scenecut=0:open-gop=0:lossless=1",
    }
    if not repeat_headers:
        encoder.flags |= av.codec.context.Flags.global_header
    if full_range:
        encoder.color_primaries = encoder.color_trc = encoder.colorspace = 1  # BT.709
        encoder.color_range = 2
    black, white = (0, 255) if full_range else (16, 235)
    units = []
    for seq in range(12):
        frame = av.VideoFrame(1280, 2720, "yuv420p")
        for channel, plane in enumerate(frame.planes):
            pixels = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
            pixels.fill(16 if channel == 0 else 128)
            scale = 1 if channel == 0 else 2
            for (x, y, w, h), yuv, _ in CAMERAS.values():
                pixels[y // scale : (y + h) // scale, x // scale : (x + w) // scale] = yuv[channel]
                # Four black/white blocks identify the source frame in every camera.
                for bit in range(4):
                    left = x + 64 + bit * 96
                    value = (white if seq & (1 << bit) else black) if channel == 0 else 128
                    pixels[(y + 32) // scale : (y + 96) // scale, left // scale : (left + 64) // scale] = value
        frame.pts = seq
        units.extend(encoder.encode(frame))
    units.extend(encoder.encode(None))
    assert sorted(p.pts for p in units) == list(range(12))
    assert ([p.pts for p in units] != list(range(12))) == bool(bframes)
    assert [p.pts for p in units if p.is_keyframe] == [0, 6]
    return [
        {
            "data": (encoder.extradata if seq == 0 and not repeat_headers else b"") + bytes(unit),
            "width": 1280,
            "height": 2720,
            "source": 2,
            "seq": seq,
            "session_epoch": 3,
            "stream_generation": 0,
            "layout_version": 1,
            "key_frame": unit.is_keyframe,
            "timestamp_us": 1000 + round(unit.pts * 1e6 / FPS),
            "recv_time_us": 2000 + round(seq * 1e6 / FPS),
            "recv_mono_s": 10 + seq / FPS,
            "callback_mono_s": 10 + seq / FPS,
        }
        for seq, unit in enumerate(units)
    ]


def native_state(seq):
    """One 0x33 callback at 90 Hz, with bytes and clocks distinguishable at each sample."""
    stamp = 500_000 + round(seq * 1e6 / 90)
    arms = []
    for side in (0, 1):
        j = [side + seq / 1024 + i / 16 for i in range(7)]
        arms.append(
            {
                "joint": {
                    "struct_size": 200,
                    "fresh": 1,
                    "dof": 7,
                    "sample_time_us": stamp + side,
                    "position": j,
                    "velocity": [v + 1 for v in j],
                    "effort": [v + 2 for v in j],
                },
                "ee": {"position": [side + seq / 64, 0.25, 0.5], "orientation": [0, 0, 0, 1]},
                "gripper": {
                    "struct_size": 16,
                    "fresh": 0,
                    "position": (side + 1) / 4 + seq / 1024,
                    "effort": (-1 if side else 1) * (0.5 + seq / 1024),
                },
                "tracking_error": (side + 1) / 64,
                "last_reject": side,
                "last_reject_cmd_seq": 2**54 + seq,
            }
        )
    if seq == 3:
        arms[0]["ee"]["position"] = [0, 0, 0]
    return {
        "struct_size": 900,
        "seq": seq,
        "session_epoch": 3,
        "sample_time_us": stamp,
        "recv_time_us": stamp + 2,
        "recv_mono_s": 10 + seq / 90,
        "callback_mono_s": 10 + seq / 90 + 0.0001,
        "fresh_mask": 0x3F2 if seq == 3 else 0x3F3,  # S100 gripper sources clear, one left EE drop
        "arm": arms,
        "fsm": 4,
        "authority_active": 1,
        "fault_active": 0,
        "machine_error_code": 0,
        "lift": {"struct_size": 24, "fresh": 1, "enabled": 1, "position": 0.25, "velocity": -0.125},
        "chassis": {
            "struct_size": 32,
            "fresh": 1,
            "enabled": 1,
            "wheel_velocity": [1, -2, 3, -4],
            "target_vx": 0.125,
            "target_vy": -0.25,
            "target_wz": 0.5,
        },
    }


class Feedback:
    def __init__(self, samples):
        self.samples = samples
        self.lock = threading.Lock()

    def session_info(self):
        return {"session_epoch": 3}

    def start_feedback(self):
        pass

    def drain_feedback(self):
        with self.lock:
            samples, self.samples = self.samples, []
        return False, samples

    def link_stats(self):
        return {"state_hz": 90}


def make_recorder(root, *, samples=(), **options):
    args = main.Args(record_rollout=str(root), **options)
    interface = SimpleNamespace(robot=Feedback(samples), video=SimpleNamespace(diagnostics=dict))
    return recorder.RolloutRecorder(args, interface)


def action(step, *, chassis):
    values = np.arange(19 if chassis else 16, dtype=np.float32) / 32 + step / 64
    values[7], values[15] = 1.0, -0.8
    return values


def test_step_record_compatibility_imports():
    assert recorder.StepRecord is rollout_spool.StepRecord is StepRecord


def step_record(i, packet, *, chassis=False):
    return StepRecord(
        action=action(i, chassis=chassis),
        grip_trigger=(0.05, 0.55),
        state=native_state(2 * i + 1),
        video={k: v for k, v in packet.items() if k != "data"},
        submit_mono_s=packet["recv_mono_s"] + 0.001,
        obs_mono_s=packet["recv_mono_s"],
    )


@pytest.fixture(scope="module")
def dataset(tmp_path_factory, bitstream):
    root = tmp_path_factory.mktemp("two-episodes")
    for episode, prompt in enumerate(("prompt A", "prompt B")):
        units = bitstream[episode * 6 : episode * 6 + 6]
        capture = make_recorder(
            root,
            samples=[native_state(i) for i in range(2 * T)],
            prompt=prompt,
            advanced=main.AdvancedArgs(rollout_video_codec="libx264"),
            enable_chassis=bool(episode),
        )
        for packet in units[:2]:
            capture.on_video_packet(packet)
        capture.start_live({"action_space": "joint"})
        for packet in units[2:]:
            capture.on_video_packet(packet)
        for i, seq in enumerate(SELECTED):
            capture.record_step(i, "open_loop", step_record(i, units[seq], chassis=bool(episode)))
        capture.stop_live()
        capture.finish_session({"complete": True}, disconnected=True)
    return root


def check_pixels(sample, seq):
    for camera, ((_, _, w, h), _, color) in CAMERAS.items():
        image = sample["observation.images." + camera]
        assert image.shape == (3, h, w)
        np.testing.assert_array_equal((image[:, h // 2, w // 2] * 255).round(), color)
        for bit in range(4):
            np.testing.assert_array_equal(image[:, 64, 96 + bit * 96], np.full(3, (seq >> bit) & 1))


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_offline_threaded_transcode_matches_serial_decode(tmp_path, monkeypatch, capsys, codec):
    units = encode_stream(repeat_headers=True, bframes=2)
    display_indices = [round((p["timestamp_us"] - 1000) * FPS / 1e6) for p in units]
    units[1]["timestamp_us"] = units[0]["timestamp_us"]
    capture = make_recorder(tmp_path)
    capture.start_live({})
    for packet in units:
        capture.on_video_packet(packet)
        capture.record_step(packet["seq"], "open_loop", step_record(packet["seq"], packet))
    capture.stop_live()
    capture.finish_session({}, disconnected=False)
    packets = lines(capture.raw / "video_packets.jsonl")
    alignment = [(p, p["recv_mono_s"]) for p in packets]

    def export(name):
        paths = {k: tmp_path / name / (k + ".mp4") for k in recorder.CROPS}
        selected, stats, _ = recorder._transcode(capture.raw, packets, alignment, paths, FPS, codec, "hevc")
        assert selected == packets
        assert (stats["exact"], stats["prior"], stats["nearest"]) == (len(units), 0, 0)
        return paths

    clock = iter(range(len(units) + 1))
    assert recorder._offline_decoder("hevc").thread_type == av.codec.context.ThreadType.AUTO
    with monkeypatch.context() as patch:
        patch.setattr(lerobot_export, "time", SimpleNamespace(monotonic=lambda: next(clock)))
        threaded = export("threaded")
    assert "Finalizing rollout: 2/12 frames (16%)" in capsys.readouterr().out
    monkeypatch.setattr(lerobot_export, "_offline_decoder", recorder.create_decoder)
    serial = export("serial")
    for camera in threaded:
        with av.open(str(threaded[camera])) as output, av.open(str(serial[camera])) as reference:
            assert output.streams.video[0].frames == reference.streams.video[0].frames == len(units)
            frames = zip(output.decode(video=0), reference.decode(video=0), display_indices, strict=True)
            for frame, expected, seq in frames:
                np.testing.assert_array_equal(frame.to_ndarray(), expected.to_ndarray())
                marker = recorder._plane(frame.planes[0])[64, 96:385:96]
                np.testing.assert_array_equal(marker > 128, [bool(seq & (1 << bit)) for bit in range(4)])


@pytest.mark.parametrize("backend", ["pyav", None], ids=["pyav", "default"])
def test_lerobot_append_and_pixels(dataset, backend):
    ds = LeRobotDataset(repo_id="local/test_rollout", root=dataset, video_backend=backend)
    assert len(ds) == 2 * T
    assert ds.num_episodes == 2
    assert ds.meta.tasks == {0: "prompt A", 1: "prompt B"}
    indices = {k: np.asarray(v) for k, v in ds.episode_data_index.items()}
    assert check_timestamps_sync(
        np.asarray(ds.hf_dataset["timestamp"]), np.asarray(ds.hf_dataset["episode_index"]), indices, FPS, ds.tolerance_s
    )
    check_pixels(ds[-1], 6 + SELECTED[-1])
    for idx in range(len(ds)):
        sample = ds[idx]
        ep, step = divmod(idx, T)
        assert (sample["index"], sample["episode_index"], sample["frame_index"]) == (idx, ep, step)
        assert sample["task"] == ds.meta.tasks[ep]
        assert sample["timestamp"].item() == pytest.approx(step / FPS)
        check_pixels(sample, ep * 6 + SELECTED[step])
    stats = lines(dataset / "meta/episodes_stats.jsonl")
    assert [row["episode_index"] for row in stats] == [0, 1]
    for row in stats:
        assert row["stats"]["action"]["count"] == [T]
        for camera in CAMERAS:
            assert row["stats"]["observation.images." + camera]["count"] == [T]


def test_openpi_delta_timestamps_joint_ee_and_replay(dataset):
    joint_policy, ee_policy = deployment.wire_policies()
    ds = LeRobotDataset(
        repo_id="local/test_rollout", root=dataset, video_backend="pyav", delta_timestamps={"action": [0, 1 / FPS]}
    )
    for ep, chassis in enumerate((False, True)):
        step = 1  # state 3 lacks left EE; state 2 is fresh and was never a control step
        sample = ds[ep * T + step]
        data = {k.replace(".", "/"): np.asarray(v) for k, v in sample.items() if k.startswith("observation.")}
        data["prompt"] = sample["task"]
        data["action"] = np.asarray(sample["action"])
        assert data["action"].shape == (2, 76)
        state = native_state(3)
        positions = np.concatenate([a["joint"]["position"] for a in state["arm"]])
        expected = np.stack([action(i, chassis=chassis) for i in (step, step + 1)])
        converted = joint_policy.TeleavatarInputs("pi05", include_chassis_actions=chassis)(data)
        assert converted["prompt"] == sample["task"]
        np.testing.assert_array_equal(converted["state"], positions)
        triggers = expected.copy()
        triggers[:, [7, 15]] = [0.05, 0.55]
        np.testing.assert_allclose(converted["actions"], triggers, rtol=1e-6)
        np.testing.assert_allclose(
            joint_policy.TeleavatarOutputs(include_chassis_actions=chassis)(converted)["actions"], expected, rtol=1e-6
        )
        np.testing.assert_allclose(sample["action.gripper_trigger"], triggers[0, [7, 15]])
        # Joint recordings have measured EE state; the Joint policy commands no EE target.
        ee_data = {k: v for k, v in data.items() if k != "action"}
        ee = ee_policy.TeleavatarEEInputs("pi05", include_gripper_state=True)(ee_data)["state"]
        for side, seq in enumerate((2, 3)):
            arm = state["arm"][side]
            assert arm["gripper"]["fresh"] == 0
            expected_ee = [
                *native_state(seq)["arm"][side]["ee"]["position"],
                1,
                0,
                0,
                0,
                1,
                0,
                1 - arm["gripper"]["position"],
            ]
            np.testing.assert_array_equal(ee[side * 10 : (side + 1) * 10], expected_ee)
        last = ds[ep * T + T - 1]
        np.testing.assert_array_equal(last["action"][0], last["action"][1])
        np.testing.assert_array_equal(last["action_is_pad"], [False, True])

    for source in ("action", "state"):
        left, right, lt, rt, fps = load_episode(dataset, episode=0, source=source)
        assert fps == FPS
        for i in range(T):
            arms = native_state(2 * i + 1)["arm"]
            command = action(i, chassis=False)
            for side, (joints, trigger) in enumerate(((left, lt), (right, rt))):
                values = command[side * 8 : side * 8 + 7] if source == "action" else arms[side]["joint"]["position"]
                np.testing.assert_array_equal(joints[i], values)
                effort = command[side * 8 + 7] if source == "action" else arms[side]["gripper"]["effort"]
                expected_trigger = 0.1 * (1 - effort / 2) if effort > 0 else 0.1 - effort * 0.9 / 1.6
                assert trigger[i] == pytest.approx(expected_trigger)


def test_raw_preservation_and_offline_cli(dataset, bitstream, tmp_path):
    raw = dataset / "raw/episode_000000"
    assert {p.name for p in raw.iterdir()} == {
        "composite.h265",
        "video_packets.jsonl",
        "states_native.parquet",
        "steps_raw.jsonl",
        "rollout_meta.json",
    }
    assert pq.read_table(raw / "states_native.parquet").to_pylist() == [native_state(seq) for seq in range(2 * T)]
    assert (raw / "composite.h265").read_bytes() == b"".join(p["data"] for p in bitstream[:6])
    offset = 0
    for i, (unit, meta) in enumerate(zip(bitstream[:6], lines(raw / "video_packets.jsonl"), strict=True)):
        assert meta == {
            **{k: v for k, v in unit.items() if k != "data"},
            "byte_offset": offset,
            "byte_size": len(unit["data"]),
            "is_preroll": i < 2,
        }
        offset += len(unit["data"])
    assert [r["video"]["seq"] for r in lines(raw / "steps_raw.jsonl")] == list(SELECTED)
    meta = json.loads((raw / "rollout_meta.json").read_text())
    assert (meta["video_queue_drops"], meta["step_queue_drops"], meta["feedback_gaps"]) == (0, 0, 0)
    assert meta["accepted_steps"] == T

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.teleavatar_v2_sdk.lib.rollout_recorder",
            "finalize",
            str(tmp_path),
            str(raw),
            "--rollout-video-codec",
            "libx265",
            "--video-decoder",
            "hevc",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    for field in (
        "Episode 0",
        "5 steps",
        "0.11 s",
        "10 native states",
        "6 video packets",
        "exact=5 prior=0 nearest=0",
        "encoder=libx265",
        "finalized in",
        str(tmp_path),
    ):
        assert field in result.stdout
    ds = LeRobotDataset(repo_id="local/test_rollout", root=tmp_path, video_backend="pyav")
    assert len(ds) == T
    assert ds.num_episodes == 1
    split = json.loads((tmp_path / "raw/episode_000000/rollout_meta.json").read_text())["split_stats"]
    assert split["decoder"] == "hevc"
    assert "decoder_fallback" not in split
    check_pixels(ds[0], SELECTED[0])
    check_pixels(ds[-1], SELECTED[-1])


def sdk_integers(state):
    for arm in state["arm"]:
        arm["joint"]["fresh"] = 1


@pytest.mark.parametrize("rtc", [False, True], ids=["Open-Loop", "RTC"])
def test_main_interrupt_stops_before_export(tmp_path, monkeypatch, bitstream, caplog, capsys, *, rtc):
    from openpi_client import websocket_client_policy

    caplog.set_level("INFO", logger="examples.teleavatar_v2_sdk")

    args = main.Args(
        record_rollout=str(tmp_path),
        publish=True,
        rtc=rtc,
        advanced=main.AdvancedArgs(
            rollout_video_codec="libx264",
            rtc_warmup_steps=1,
            rtc_calibration_steps=1,
            rtc_inference_delay=1,
            rtc_execution_horizon=4,
            sensor_timeout=5,
            max_sensor_skew=5,
        ),
    )
    robot = deployment.FakeRobot(time.monotonic)
    def vr_holds_authority(state):
        sdk_integers(state)
        state["authority_active"] = 0

    robot.state_edit = vr_holds_authority
    robot.link_stats = dict
    video = SDKH265VideoInterface(robot, resize=True, sensor_timeout=5)
    interface = main.TeleavatarV2JointSDKInterface(args.to_sdk_config(), robot=robot, video=video)
    client = deployment.Policy(args, interface, robot)
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: interface)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **_: client)

    def feed(i):
        video.feed(dict(bitstream[i], recv_mono_s=time.monotonic()))

    connect = interface.connect

    def armed_connect():
        assert video.packet_tap is not None
        connect()

    monkeypatch.setattr(interface, "connect", armed_connect)

    def warmup():
        feed(0)
        if not rtc:
            feed(1)

    monkeypatch.setattr(video, "start", warmup)
    enable_output = interface.enable_output

    def enable():
        assert sum("still held by VR?" in msg for msg in caplog.messages) == 1
        assert not (tmp_path / "raw/episode_000000").exists()
        enable_output()

    monkeypatch.setattr(interface, "enable_output", enable)
    start_feedback = robot.start_feedback

    writes_before_playback = None

    def start_recording():
        nonlocal writes_before_playback
        writes_before_playback = len(robot.writes)
        assert robot.writes and robot.target_reached()
        raw, = (tmp_path / "raw").glob("run_*")
        meta = json.loads((raw / "rollout_meta.json").read_text())
        assert raw.name == "run_" + meta["run_id"][:12]
        assert meta["status"] == "recording"
        assert meta["writer_error"] is None
        assert (meta["fps"], meta["prompt"], meta["config"]["publish"]) == (FPS, args.prompt, True)
        assert "session_info" in meta
        start_feedback()

    monkeypatch.setattr(robot, "start_feedback", start_recording)
    if rtc:
        infer = client.infer

        def warmup_infer(obs):
            if not client.queries:
                feed(1)
            return infer(obs)

        monkeypatch.setattr(client, "infer", warmup_infer)

    submit = interface.submit

    def interrupted_submit(*args, **kwargs):
        if writes_before_playback is None:
            assert not (tmp_path / "raw/episode_000000").exists()
            return submit(*args, **kwargs)
        n = len(robot.writes) - writes_before_playback
        if n == 3:
            raise KeyboardInterrupt
        feed(n + 2)
        return submit(*args, **kwargs)

    monkeypatch.setattr(interface, "submit", interrupted_submit)

    close, finalize, transcode = interface.close, recorder.RolloutRecorder.finalize, recorder._transcode

    def closed(**kwargs):
        report = close(**kwargs)
        assert report["complete"]
        assert not report["errors"]
        robot.log.append("interface.close returned")
        return report

    def finalized(capture):
        robot.log.append("finalize")
        return finalize(capture)

    def transcoded(*args):
        robot.log.append("transcode")
        return transcode(*args)

    monkeypatch.setattr(interface, "close", closed)
    monkeypatch.setattr(recorder.RolloutRecorder, "finalize", finalized)
    monkeypatch.setattr(lerobot_export, "_transcode", transcoded)
    assert main.main(args) is None
    assert sum("Playback 3 steps" in msg for msg in caplog.messages) == 1
    assert "Finalizing rollout..." in caplog.messages
    assert any("Sensors ready (seq=" in msg and "decoder=hevc)" in msg for msg in caplog.messages)
    assert any("Smooth takeoff completed (max_dev=" in msg and "steps=" in msg and "duration=" in msg
               for msg in caplog.messages)
    assert "StopReport" not in capsys.readouterr().out
    events = ["stop", "close", "interface.close returned", "finalize", "transcode"]
    marks = [robot.log.index(event) for event in events]
    assert marks == sorted(marks)
    raw = tmp_path / "raw/episode_000000"
    steps = lines(raw / "steps_raw.jsonl")
    assert [r["mode"] for r in steps] == ["rtc" if rtc else "open_loop"] * 3
    for row, (joints, triggers, _, _) in zip(steps, robot.writes[-3:], strict=True):
        np.testing.assert_array_equal(row["action"][:7] + row["action"][8:15], joints)
        np.testing.assert_array_equal(row["grip_trigger"], triggers)
    if rtc:
        assert robot.log.index("reset") < robot.log.index("admit")
    packets = lines(raw / "video_packets.jsonl")
    assert [p["is_preroll"] for p in packets] == [True, True, False, False, False]
    assert [r["video"]["seq"] for r in steps] == [2, 3, 4]
    assert json.loads((raw / "rollout_meta.json").read_text())["split_stats"]["exact"] == 3
    ds = LeRobotDataset(repo_id="local/test_rollout", root=tmp_path, video_backend="pyav")
    assert len(ds) == len(steps) == 3
    check_pixels(ds[0], 2)
    check_pixels(ds[-1], 4)


@pytest.mark.parametrize("existing", [False, True], ids=["new", "append"])
def test_run_policy_zero_step_interrupt(tmp_path, monkeypatch, dataset, *, existing):
    if existing:
        shutil.copytree(dataset, tmp_path, dirs_exist_ok=True)
    manifests = {p.name: p.read_bytes() for p in (tmp_path / "meta").glob("*")}
    raw_dirs = sorted((tmp_path / "raw").glob("*"))
    args = main.Args(record_rollout=str(tmp_path))
    interface, robot, video = deployment.rig(args)
    robot.state_edit = sdk_integers
    robot.link_stats = dict
    video.diagnostics = dict
    client = deployment.Policy(args, interface, robot)

    def interrupt(_obs):
        raise KeyboardInterrupt

    client.infer = interrupt
    monkeypatch.setattr(recorder.RolloutRecorder, "finalize", lambda _: pytest.fail("finalized empty episode"))
    assert runner.run_policy(args, interface, client) is None
    assert robot.log.index("stop") < robot.log.index("close")
    assert {p.name: p.read_bytes() for p in (tmp_path / "meta").glob("*")} == manifests
    assert sorted((tmp_path / "raw").glob("*")) == raw_dirs


def test_packet_tap_isolation_and_trace_order(bitstream, caplog):
    robot = deployment.FakeRobot(time.monotonic)
    video = SDKH265VideoInterface(robot, clock=lambda: 10.1)
    video.trace_file = io.StringIO()

    def failed(_packet):
        raise OSError("spool unavailable")

    video.packet_tap = failed
    for packet in bitstream[:2]:
        video.feed(packet)
    assert video.metadata()["seq"] == 1
    assert video.stats["decoded"] == video.stats["packet_tap_errors"] == 2
    assert video.diagnostics()["last_tap_error"] == "OSError('spool unavailable')"
    assert "spool unavailable" not in caplog.text
    video.feed(dict(bitstream[2], width=640))
    assert video.last_packet["width"] == 640
    assert json.loads(video.trace_file.getvalue().splitlines()[-1])["width"] == 640
    assert video.stats["invalid_layout"] == 1
    assert video.stats["packet_tap_errors"] == 2


@pytest.mark.parametrize("writer_fails", [False, True])
def test_interrupted_join_preserves_raw(tmp_path, monkeypatch, *, writer_fails):
    capture = make_recorder(tmp_path)
    resume = threading.Event()
    meta_at_unlock = []
    capture.lock.callback(lambda: meta_at_unlock.append(json.loads((capture.raw / "rollout_meta.json").read_text())))

    def drain():
        resume.wait()
        if writer_fails:
            raise OSError("late writer failure")
        return False, []

    def interrupted_join():
        raise KeyboardInterrupt

    monkeypatch.setattr(capture.interface.robot, "drain_feedback", drain)
    capture.start_live({})
    try:
        with monkeypatch.context() as patch:
            patch.setattr(capture.thread, "join", interrupted_join)
            with pytest.raises(KeyboardInterrupt):
                capture.stop_live()
        assert capture.thread.is_alive()
        assert not capture.writer_stopped
        with pytest.raises(RuntimeError, match=f"writer did not finish cleanly; raw data preserved at {capture.raw}"):
            capture.finish_session({}, disconnected=True)
        assert (capture.raw / "rollout_meta.json").exists()
        assert not (tmp_path / "meta").exists()
        with pytest.raises(BlockingIOError), rollout_spool._directory_lock(capture.raw):
            pytest.fail("Raw spool is still being written")
    finally:
        resume.set()
        capture.thread.join()
    assert capture.raw.is_dir()
    if writer_fails:
        assert meta_at_unlock[0]["status"] == "failed"
        assert meta_at_unlock[0]["writer_error"] == "OSError('late writer failure')"
        with pytest.raises(ValueError, match="Incomplete raw spool: .*late writer failure"):
            recorder._finalize(tmp_path, capture.raw, "libx264")


def test_interrupt_before_writer_starts(tmp_path, monkeypatch):
    capture = make_recorder(tmp_path)

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr(capture.interface.robot, "start_feedback", interrupt)
    with pytest.raises(KeyboardInterrupt):
        capture.start_live({})
    assert capture.thread is None
    capture.finish_session({}, disconnected=True)
    assert not capture.raw.exists()
    with recorder._dataset_lock(tmp_path):
        assert not (tmp_path / "meta").exists()


@pytest.mark.parametrize(
    ("steps", "drops", "accepted", "error"),
    [
        ([0, 1], 1, 2, "Dropped 1 control steps"),
        ([0, 2], 0, 2, "expected step 1, found 2"),
        ([0], 0, 2, "expected 2 accepted steps"),
        ([], 0, 1, "expected 1 accepted steps"),
    ],
)
def test_missing_control_steps_preserve_raw(tmp_path, bitstream, steps, drops, accepted, error):
    capture = make_recorder(tmp_path, advanced=main.AdvancedArgs(rollout_keep_raw=False))
    capture.start_live({})
    capture.on_video_packet(bitstream[0])
    for step in steps:
        capture.record_step(step, "rtc", step_record(step, bitstream[0]))
    capture.step_queue_drops = drops
    capture.stop_live(accepted_steps=accepted)
    with pytest.raises(ValueError, match=error):
        capture.finish_session({}, disconnected=True)
    saved = {p.name: p.read_bytes() for p in capture.raw.iterdir()}
    assert len(lines(capture.raw / "steps_raw.jsonl")) == len(steps)
    with pytest.raises(ValueError, match=error):
        recorder._finalize(tmp_path, capture.raw, "libx264")
    assert {p.name: p.read_bytes() for p in capture.raw.iterdir()} == saved
    assert list(tmp_path.iterdir()) == [tmp_path / "raw"]


def test_interrupt_after_submit_preserves_unrecorded_step(tmp_path, monkeypatch, capsys):
    args = main.Args(record_rollout=str(tmp_path))
    interface, robot, video = deployment.rig(args)
    robot.state_edit = sdk_integers
    robot.link_stats = video.diagnostics = dict

    def interrupt_before_enqueue(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(recorder.RolloutRecorder, "record_step", interrupt_before_enqueue)
    with pytest.raises(ValueError, match="expected 1 accepted steps"):
        runner.run_policy(args, interface, deployment.Policy(args, interface, robot))
    raw, = (tmp_path / "raw").glob("run_*")
    assert json.loads((raw / "rollout_meta.json").read_text())["accepted_steps"] == 1
    assert (raw / "steps_raw.jsonl").read_bytes() == b""
    err = capsys.readouterr().err
    assert "Traceback (most recent call last)" in err
    assert "expected 1 accepted steps" in err
    assert not (tmp_path / "meta").exists()


def test_latch_before_submit_returns_stops_playback(tmp_path, monkeypatch):
    args = main.Args(record_rollout=str(tmp_path), publish=True, advanced=main.AdvancedArgs(smooth_takeoff=False))
    interface, robot, video = deployment.rig(args)
    robot.state_edit = sdk_integers
    robot.link_stats = video.diagnostics = dict
    submit = robot.submit

    def submit_then_latch(*args):
        submit(*args)
        robot.halted = True

    monkeypatch.setattr(robot, "submit", submit_then_latch)
    with pytest.raises(RuntimeError, match="Output latched during transition"):
        runner.run_policy(args, interface, deployment.Policy(args, interface, robot))
    assert len(robot.writes) == 1
    assert robot.halted
    assert not list((tmp_path / "raw").iterdir())
    assert not (tmp_path / "meta").exists()


def test_mid_gop_without_repeated_headers(tmp_path):
    units = encode_stream(repeat_headers=False)
    headers = recorder._parameter_sets(units[0]["data"])
    assert headers.keys() == {32, 33, 34}
    assert units[6]["key_frame"]
    assert not recorder._parameter_sets(units[6]["data"])
    complete = b"".join(headers.values()) + units[6]["data"]
    for nal in headers.values():
        assert recorder._preroll_data(nal + units[6]["data"], headers) == complete
    capture = make_recorder(tmp_path, advanced=main.AdvancedArgs(rollout_video_codec="libx264"))
    for packet in units[:8]:
        capture.on_video_packet(packet)
    capture.start_live({})
    capture.on_video_packet(units[8])
    capture.record_step(0, "rtc", step_record(0, units[8]))
    capture.stop_live()
    capture.finish_session({}, disconnected=True)
    first, second, _ = lines(capture.raw / "video_packets.jsonl")
    assert first["is_preroll"]
    assert first["seq"] == 6
    assert first["byte_size"] == second["byte_offset"] > len(units[6]["data"])
    ds = LeRobotDataset(repo_id="local/mid-gop", root=tmp_path, video_backend="pyav")
    check_pixels(ds[0], 8)


def _capture_until_killed(root, packets, ready):
    capture = make_recorder(root, samples=[native_state(i) for i in range(513)])
    capture.start_live({})
    for step, packet in enumerate(packets):
        capture.on_video_packet(packet)
        capture.record_step(step, "rtc", step_record(step, packet))
    steps = capture.raw / "steps_raw.jsonl"
    while not steps.exists() or len(steps.read_bytes().splitlines()) < len(packets):
        time.sleep(0.01)
    ready.set()
    threading.Event().wait()


def test_finalize_after_sigkill(tmp_path, bitstream):
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    process = ctx.Process(target=_capture_until_killed, args=(tmp_path, bitstream[:2], ready))
    process.start()
    try:
        assert ready.wait(60)
    finally:
        process.kill()
        process.join()
    raw, = (tmp_path / "raw").glob("run_*")
    interrupted = json.loads((raw / "rollout_meta.json").read_text())
    assert interrupted["status"] == "recording"
    assert raw.name == "run_" + interrupted["run_id"][:12]

    # The next run takes episode 0 while the interrupted spool awaits recovery.
    following = make_recorder(tmp_path, advanced=main.AdvancedArgs(rollout_keep_raw=False, rollout_video_codec="libx264"))
    following.start_live({})
    following.on_video_packet(bitstream[0])
    following.record_step(0, "rtc", step_record(0, bitstream[0]))
    following.stop_live(accepted_steps=1)
    following_run = following.raw
    following.finish_session({}, disconnected=True)
    assert not following_run.exists()
    assert not (tmp_path / "raw/episode_000000").exists()
    assert raw.is_dir()
    for name in ("steps_raw.jsonl", "video_packets.jsonl"):
        with (raw / name).open("ab") as spool:
            spool.write(b'{"partial":"\xe4\xb8')
    recorder._finalize(tmp_path, raw, "libx264", "hevc")
    assert not raw.exists()
    raw = tmp_path / "raw/episode_000001"
    recovered = json.loads((raw / "rollout_meta.json").read_text())
    assert (recovered["status"], recovered["run_id"]) == ("recovered", interrupted["run_id"])
    assert pq.ParquetFile(raw / "states_native.parquet").metadata.num_rows == 513
    ds = LeRobotDataset(repo_id="local/recovered", root=tmp_path, video_backend="pyav")
    assert len(ds) == 3 and ds.num_episodes == 2
    check_pixels(ds[2], 1)
    for name in ("steps_raw.jsonl", "video_packets.jsonl"):
        assert len(lines(raw / name)) == 2


@pytest.mark.parametrize("keep_raw", [False, True])
def test_resume_interrupted_raw_commit(tmp_path, monkeypatch, bitstream, keep_raw):
    capture = make_recorder(tmp_path, advanced=main.AdvancedArgs(rollout_keep_raw=keep_raw, rollout_video_codec="libx264"))
    capture.start_live({})
    run = capture.raw
    packet = bitstream[0]
    capture.on_video_packet(packet)
    capture.record_step(0, "rtc", step_record(0, packet))
    capture.stop_live(accepted_steps=1)
    rename = type(run).replace

    def interrupt_manifest(path, dest):
        if path.name == "info.json" and ".rollout-commit" in path.parts:
            raise InterruptedError("interrupted publish")
        return rename(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(type(run), "replace", interrupt_manifest)
        with pytest.raises(InterruptedError, match="interrupted publish"):
            capture.finish_session({}, disconnected=True)
    assert not (tmp_path / "meta/info.json").exists()
    monkeypatch.setattr(sys, "argv", ["rollout_recorder", "finalize", str(tmp_path), str(run)])
    recorder.main()
    assert json.loads((tmp_path / "meta/info.json").read_text())["total_episodes"] == 1
    assert (tmp_path / "raw/episode_000000").is_dir() == keep_raw
    assert not run.exists()


@pytest.mark.parametrize("name", ["steps_raw.jsonl", "video_packets.jsonl"])
@pytest.mark.parametrize(("status", "tail"), [("stopped", b"{"), ("recording", b"{\n{}\n")])
def test_finalize_rejects_malformed_jsonl(dataset, tmp_path, name, status, tail):
    raw = tmp_path / "raw/episode_000000"
    shutil.copytree(dataset / "raw/episode_000000", raw)
    path = raw / "rollout_meta.json"
    recorder._write_json(path, {**json.loads(path.read_text()), "status": status})
    with (raw / name).open("ab") as spool:
        spool.write(tail)
    with pytest.raises(json.JSONDecodeError):
        recorder._finalize(tmp_path, raw, "libx264", "hevc")


def test_clipped_gripper_round_trip(tmp_path, bitstream):
    joint_policy, _ = deployment.wire_policies()
    capture = make_recorder(tmp_path, advanced=main.AdvancedArgs(rollout_video_codec="libx264"))
    packet = bitstream[0]
    ctx = step_record(0, packet)
    command = ctx.action.copy()
    command[[7, 15]] = 4.0
    ctx = replace(ctx, action=command, grip_trigger=tuple(recorder.gripper_effort_to_trigger(command[i]) for i in (7, 15)))
    assert ctx.grip_trigger == (0.0, 0.0)
    capture.start_live({})
    capture.on_video_packet(packet)
    capture.record_step(0, "open_loop", ctx)
    capture.stop_live()
    capture.finish_session({}, disconnected=True)
    ds = LeRobotDataset(repo_id="local/clipped", root=tmp_path, video_backend="pyav")
    sample = ds[0]
    data = {k.replace(".", "/"): np.asarray(v) for k, v in sample.items() if k.startswith("observation.")}
    data["action"] = np.asarray(sample["action"])[None, :]
    np.testing.assert_array_equal(data["action"][0, [39, 47]], [2.0, 2.0])
    np.testing.assert_array_equal(data["action"][0, 48:62], np.zeros(14))
    inputs = joint_policy.TeleavatarInputs("pi05")(data)
    np.testing.assert_array_equal(inputs["actions"][0, [7, 15]], [0.0, 0.0])
    _, _, left, right, _ = load_episode(tmp_path, 0, "action")
    assert left[0] == right[0] == 0.0


def test_zero_quaternion_and_nonfinite_fields():
    poses = np.zeros((2, 7))
    recorder._update_poses(native_state(0), poses)
    previous = poses.copy()
    state = native_state(1)
    state["arm"][0]["ee"]["orientation"] = [0] * 4
    recorder._update_poses(state, poses)
    np.testing.assert_array_equal(poses[0], previous[0])
    assert poses[1, 0] != previous[1, 0]
    row = {"a": np.array([1, np.inf]), "b": ({"c": np.float32(-np.inf)}, float("nan"))}
    assert json.loads(recorder._step_json(row)) == {"a": [1, None], "b": [{"c": None}, None]}


@pytest.mark.parametrize("error", [OSError("disk full"), av.error.PermissionError(13, "permission denied")])
def test_encoder_filesystem_error_propagates(tmp_path, monkeypatch, error):
    calls = []

    def failed(*args, **kwargs):
        calls.append(args)
        raise error

    monkeypatch.setattr(av, "open", failed)
    with ExitStack() as files, pytest.raises(type(error)) as caught:
        recorder._Encoder(files, tmp_path / "encoded.mp4", FPS, av.VideoFrame(32, 32, "yuv420p"), "auto")
    assert caught.value is error
    assert len(calls) == 1


def test_mp4_color_tags_without_nvenc(tmp_path, monkeypatch):
    monkeypatch.setattr(av, "codecs_available", av.codecs_available - {"h264_nvenc"})
    source = av.VideoFrame(64, 64, "yuv420p")
    source.colorspace, source.color_range = 1, 2  # BT.709, full range
    frame = recorder._crop_yuv(source, (16, 16, 48, 48))
    path = tmp_path / "tagged.mp4"
    with ExitStack() as files:
        encoder = recorder._Encoder(files, path, FPS, frame, "auto")
        assert encoder.codec == "libx264"
        encoder.write(frame, 0)
        encoder.write(None, 1)
    with av.open(str(path)) as mp4:
        ctx = mp4.streams.video[0].codec_context
        assert (ctx.colorspace, ctx.color_range) == (1, 2)


def test_full_range_bt709_export(tmp_path):
    units = encode_stream(repeat_headers=True, full_range=True)
    capture = make_recorder(tmp_path)
    capture.start_live({})
    for unit in units[:2]:
        capture.on_video_packet(unit)
    capture.record_step(0, "rtc", step_record(0, units[1]))
    capture.stop_live()
    capture.finish_session({}, disconnected=False)
    with av.open(str(capture.raw / "composite.h265")) as source:
        assert next(source.decode(video=0)).format.name == "yuvj420p"
    recorder._finalize(tmp_path, capture.raw, "libx264", "hevc")
    for key in recorder.CROPS:
        path = recorder.VIDEO_PATH.format(episode_chunk=0, video_key=key, episode_index=0)
        with av.open(str(tmp_path / path)) as mp4:
            ctx = mp4.streams.video[0].codec_context
            assert (ctx.color_primaries, ctx.color_trc, ctx.colorspace, ctx.color_range) == (1, 1, 1, 2)
            frame = next(mp4.decode(video=0))
            np.testing.assert_array_equal(recorder._plane(frame.planes[0])[64, [96, 192]], [255, 0])


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--observe-only"], "policy playback"),
        (["--publish", "--advanced.hold-only"], "policy playback"),
        (["--advanced.control-frequency", "44.5"], "integer control frequency"),
        (["--advanced.rollout-video-codec", "vp9"], "Invalid --advanced.rollout-video-codec"),
    ],
)
def test_cli_validation(flags, message, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: pytest.fail("connected before validation"))
    args = tyro.cli(main.Args, args=["--record-rollout", str(tmp_path), *flags])
    with pytest.raises(ValueError, match=message):
        main.main(args)


@pytest.mark.parametrize("repeat_headers", [True, False])
def test_packet_gap_alignment_and_open_fallback(tmp_path, bitstream, monkeypatch, *, repeat_headers):
    if not repeat_headers:
        bitstream = encode_stream(repeat_headers=False)
        assert not recorder._parameter_sets(bitstream[6]["data"])
    monkeypatch.setattr(av, "codecs_available", av.codecs_available | {"h264_nvenc"})
    open_encoder = recorder._Encoder._open

    def without_nvenc(encoder, *args):
        if encoder.codec == "h264_nvenc":
            raise av.error.ExternalError(5, "NVENC unavailable")
        return open_encoder(encoder, *args)

    monkeypatch.setattr(recorder._Encoder, "_open", without_nvenc)

    create_decoder = recorder.create_decoder

    def without_cuvid(name):
        if name == "hevc_cuvid":
            raise OSError("CUVID unavailable")
        return create_decoder(name)

    monkeypatch.setattr(lerobot_export, "create_decoder", without_cuvid)

    capture = make_recorder(tmp_path)
    capture.start_live({})
    for seq in (0, 1, 3, 4, 5, 6, 7):
        capture.on_video_packet(bitstream[seq])
    # Before the first packet, repeated exact video, lost AU, orphan P frame, next intact GOP.
    for step, seq in enumerate((0, 1, 1, 2, 4, 7)):
        ctx = step_record(step, bitstream[seq])
        if step == 0:
            ctx = replace(ctx, video=None, submit_mono_s=9.9)
        capture.record_step(step, "open_loop", ctx)
    capture.stop_live()
    capture.finish_session({}, disconnected=True)
    stats = json.loads((capture.raw / "rollout_meta.json").read_text())["split_stats"]
    assert (stats["exact"], stats["prior"], stats["nearest"]) == (3, 2, 1)
    assert stats["decoder"] == "hevc"
    assert stats["decoder_fallback"] == "CUVID unavailable"
    assert all(e["codec"] == "libx264" and "NVENC unavailable" in e["fallback"] for e in stats["encoders"].values())
    ds = LeRobotDataset(repo_id="local/test_rollout", root=tmp_path, video_backend="pyav")
    assert len(ds) == 6
    rows = pq.read_table(tmp_path / "data/chunk-000/episode_000000.parquet").to_pylist()
    for i, expected in enumerate((0, 1, 1, 1, 1, 7)):
        sample = ds[i]
        check_pixels(sample, expected)
        for key in ("seq", "timestamp_us", "recv_mono_s"):
            assert rows[i]["observation.video_" + key] == bitstream[expected][key]
    for key in ds.meta.video_keys:
        with av.open(str(tmp_path / ds.meta.get_video_file_path(0, key))) as mp4:
            assert sum(1 for _ in mp4.decode(video=0)) == len(ds)


def test_codec_runtime_failures_propagate(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(av, "codecs_available", av.codecs_available | {"h264_nvenc"})
    calls = []

    class Fault:
        def encode(self, _frame):
            raise av.error.ExternalError(5, "driver failed during encode")

        def decode(self, _packet):
            raise av.error.ExternalError(5, "driver failed during decode")

    def opened(encoder, *_):
        calls.append(encoder.codec)
        stream = encoder.container.add_stream("libx264", rate=FPS)
        stream.width = stream.height = 32
        return Fault()

    monkeypatch.setattr(recorder._Encoder, "_open", opened)
    with ExitStack() as files:
        encoder = recorder._Encoder(files, tmp_path / "encoded.mp4", FPS, av.VideoFrame(32, 32, "yuv420p"), "auto")
        with pytest.raises(av.error.ExternalError, match="driver failed during encode"):
            encoder.write(av.VideoFrame(32, 32, "yuv420p"), 0)
    assert calls == ["h264_nvenc"]

    def opened_decoder(name):
        calls.append(name)
        return Fault()

    monkeypatch.setattr(lerobot_export, "create_decoder", opened_decoder)
    raw = dataset / "raw/episode_000000"
    with pytest.raises(av.error.ExternalError, match="driver failed during decode"):
        list(recorder._decode(raw, lines(raw / "video_packets.jsonl"), {}))
    assert calls == ["h264_nvenc", "hevc_cuvid"]


def test_external_finalize_locks_source(dataset, tmp_path, monkeypatch):
    raw = dataset / "raw/episode_000000"
    monkeypatch.setattr(sys, "argv", ["rollout_recorder", "finalize", str(tmp_path), str(raw)])
    with recorder._dataset_lock(dataset), pytest.raises(BlockingIOError):
        recorder.main()
    assert not (tmp_path / "meta").exists()


def test_failed_external_import_can_retry(dataset, tmp_path, monkeypatch):
    raw = dataset / "raw/episode_000000"
    original = (raw / "rollout_meta.json").read_bytes()
    write = recorder._Encoder.write

    def fail_midstream(encoder, frame, index):
        if index == 2:
            raise OSError("lost encoder")
        write(encoder, frame, index)

    with monkeypatch.context() as patch:
        patch.setattr(recorder._Encoder, "write", fail_midstream)
        with pytest.raises(OSError, match="lost encoder"):
            recorder._finalize(tmp_path, raw, "auto")
    assert (raw / "rollout_meta.json").read_bytes() == original
    assert not (tmp_path / "meta/info.json").exists()
    recorder._finalize(tmp_path, raw, "libx264")
    manifest = tmp_path / "meta/info.json"
    committed = manifest.read_bytes()
    meta = json.loads((tmp_path / "raw/episode_000000/rollout_meta.json").read_text())
    assert meta["run_id"]
    assert meta["run_id"] == json.loads(original)["run_id"]
    recorder._finalize(tmp_path, raw, "libx264")
    assert manifest.read_bytes() == committed
    assert not (tmp_path / "raw/episode_000001").exists()
    ds = LeRobotDataset(repo_id="local/test_rollout", root=tmp_path, video_backend="pyav")
    assert len(ds) == T
    check_pixels(ds[-1], SELECTED[-1])


def test_queue_headroom_drops_and_reference_transfer(tmp_path, bitstream, monkeypatch):
    capture = make_recorder(tmp_path)
    assert recorder.MAX_QUEUE_ITEMS == 4096
    assert recorder.MAX_VIDEO_BYTES == 64 << 20
    monkeypatch.setattr(rollout_spool, "MAX_QUEUE_ITEMS", 3)
    resume = threading.Event()

    write = capture._write

    def paused_write():
        resume.wait()
        write()

    gaps = iter([True])

    def drain():
        return next(gaps, False), []

    monkeypatch.setattr(capture.interface.robot, "drain_feedback", drain)
    monkeypatch.setattr(capture, "_write", paused_write)
    capture.start_live({})
    try:
        packet = bitstream[0]
        ctx = step_record(0, packet)
        capture.on_video_packet(packet)
        with monkeypatch.context() as patch:
            patch.setattr(rollout_spool, "MAX_VIDEO_BYTES", len(packet["data"]))
            capture.on_video_packet(packet)
            assert capture.video_queue_drops == 1
            assert capture.queue.qsize() == 2
        capture.record_step(0, "rtc", ctx)
        capture.on_video_packet(packet)
        capture.record_step(1, "rtc", ctx)
        preroll, video, step = [capture.queue.get_nowait() for _ in range(3)]
        assert preroll[0] == "preroll"
        assert video[1] is packet
        assert step[1][2] is ctx
        for item in (preroll, video, step):
            capture.queue.put(item)
    finally:
        resume.set()
        capture.stop_live()
        capture.finish_session({}, disconnected=False)
    meta = json.loads((capture.raw / "rollout_meta.json").read_text())
    assert meta["video_queue_drops"] == 2
    assert meta["step_queue_drops"] == meta["feedback_gaps"] == 1
    assert meta["accepted_steps"] == 2
    assert capture.pending_video_bytes == 0


def test_writer_failure_isolated_until_stop(tmp_path, bitstream, monkeypatch, caplog):
    capture = make_recorder(tmp_path)

    def failed(_row):
        raise OSError("disk full")

    monkeypatch.setattr(rollout_spool, "_step_json", failed)
    capture.start_live({})
    capture.on_video_packet(bitstream[0])
    capture.record_step(0, "rtc", step_record(0, bitstream[0]))
    capture.thread.join(2)
    assert not capture.thread.is_alive()
    capture.on_video_packet(bitstream[1])
    capture.record_step(1, "rtc", step_record(1, bitstream[1]))
    assert capture.queue.empty()
    capture.stop_live()
    with pytest.raises(RuntimeError, match="Rollout writer failed") as failure:
        capture.finish_session({}, disconnected=True)
    assert str(failure.value.__cause__) == "disk full"
    assert "disk full" in caplog.text
    assert json.loads((capture.raw / "rollout_meta.json").read_text())["writer_error"] == "OSError('disk full')"
    assert not (tmp_path / "meta/info.json").exists()


def test_small_frame_video_stats():
    stats = recorder._VideoStats()
    stats.add(av.VideoFrame.from_ndarray(np.full((16, 32, 3), 51, dtype=np.uint8), format="rgb24"))
    result = stats.result()
    assert result["count"] == [1]
    np.testing.assert_allclose(result["mean"], np.full((3, 1, 1), 0.2))


def test_live_enqueue_p99_and_export_throughput(tmp_path, bitstream, monkeypatch):
    ticks = 320
    capture = make_recorder(tmp_path, samples=[], advanced=main.AdvancedArgs(rollout_keep_raw=True))
    flushed = threading.Event()
    write_table = pq.ParquetWriter.write_table

    def observe_flush(writer, table, *args, **kwargs):
        write_table(writer, table, *args, **kwargs)
        if table.num_rows >= 512:
            flushed.set()

    monkeypatch.setattr(pq.ParquetWriter, "write_table", observe_flush)
    capture.start_live({"action_space": "joint"})
    packets = [
        dict(bitstream[i % len(bitstream)], seq=i, timestamp_us=1000 + round(i * 1e6 / FPS), recv_mono_s=10 + i / FPS)
        for i in range(ticks)
    ]
    video_ns, submit_ns = [], []
    start = time.perf_counter() + 0.025

    def wait_tick(i):
        time.sleep(max(0, start + i / FPS - time.perf_counter()))

    def produce_video():
        for i, packet in enumerate(packets):
            wait_tick(i)
            before = time.perf_counter_ns()
            capture.on_video_packet(packet)
            video_ns.append(time.perf_counter_ns() - before)

    producer = threading.Thread(target=produce_video)
    producer.start()
    robot = capture.interface.robot
    try:
        for i, packet in enumerate(packets):
            wait_tick(i)
            ctx = step_record(i, packet)
            with robot.lock:
                robot.samples.extend((native_state(2 * i), ctx.state))
            before = time.perf_counter_ns()
            capture.record_step(i, "open_loop", ctx)
            submit_ns.append(time.perf_counter_ns() - before)
        assert flushed.is_set()
    finally:
        producer.join()
        capture.stop_live()
    before = time.perf_counter()
    capture.finish_session({}, disconnected=True)
    elapsed = time.perf_counter() - before
    assert len(video_ns) == len(submit_ns) == ticks
    p99_ms = np.percentile(np.add(video_ns, submit_ns), 99) / 1e6
    print(f"Combined enqueue P99 {p99_ms:.4f} ms; exported {ticks / elapsed:.1f} three-camera steps/s")
    assert p99_ms < 0.5
    assert capture.video_queue_drops == capture.step_queue_drops == 0
    native = pq.ParquetFile(capture.raw / "states_native.parquet").metadata
    assert native.num_rows == ticks * 2
    assert native.num_row_groups >= 2
    counts = json.loads((capture.raw / "rollout_meta.json").read_text())["split_stats"]
    assert counts["video_packets"] == counts["exact"] == ticks
    # A loose offline regression bound also accommodates three simultaneous software encoders.
    assert ticks / elapsed > 5


def test_rollout_exports_mp4_on_clean_post_latch_abort(tmp_path, monkeypatch, bitstream):
    from openpi_client import websocket_client_policy

    args = main.Args(
        record_rollout=str(tmp_path),
        publish=True,
        rtc=False,
        advanced=main.AdvancedArgs(
            smooth_takeoff=False,
            rollout_video_codec="libx264",
            sensor_timeout=5,
            max_sensor_skew=5,
        ),
    )
    robot = deployment.FakeRobot(time.monotonic)
    robot.state_edit = sdk_integers
    robot.link_stats = lambda: (_ for _ in ()).throw(RuntimeError("link_stats unavailable after latch"))
    video = SDKH265VideoInterface(robot, resize=True, sensor_timeout=5)
    interface = main.TeleavatarV2JointSDKInterface(args.to_sdk_config(), robot=robot, video=video)
    client = deployment.Policy(args, interface, robot)
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: interface)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **_: client)

    def feed(i):
        video.feed(dict(bitstream[i], recv_mono_s=time.monotonic()))

    monkeypatch.setattr(video, "start", lambda: (feed(0), feed(1)))

    orig_submit = interface.submit

    def latch_after_three(*a, **kw):
        n = len(robot.writes)
        if n == 3:
            robot.halted = True
            raise RuntimeError("Output latched: Sensor health rejected")
        feed(n + 2)
        return orig_submit(*a, **kw)

    monkeypatch.setattr(interface, "submit", latch_after_three)
    monkeypatch.setattr(video, "diagnostics", lambda: (_ for _ in ()).throw(RuntimeError("video closed")))
    # Simulate C++ latch report: teardown completes cleanly, but report["errors"] is non-empty.
    orig_close = robot.close

    def close_with_latch_error():
        report = orig_close()
        return {**report, "complete": True, "errors": ["Sensor health rejected"]}

    monkeypatch.setattr(robot, "close", close_with_latch_error)

    with pytest.raises(RuntimeError, match="Sensor health rejected") as caught:
        main.main(args)
    # Cleanup note is still preserved on the primary exception.
    assert any("Sensor health rejected" in note for note in getattr(caught.value, "__notes__", []))

    parquet = tmp_path / "data/chunk-000/episode_000000.parquet"
    assert parquet.is_file()
    for video_key in recorder.CROPS:
        mp4 = tmp_path / recorder.VIDEO_PATH.format(episode_chunk=0, video_key=video_key, episode_index=0)
        assert mp4.is_file() and mp4.stat().st_size > 0
    ds = LeRobotDataset(repo_id="local/post_latch", root=tmp_path, video_backend="pyav")
    assert len(ds) == 3
    check_pixels(ds[0], 2)
    check_pixels(ds[-1], 4)


@pytest.mark.parametrize("failure_mode", ["incomplete_interface", "transport_close_fails"])
def test_rollout_skips_export_and_prints_hint_when_not_disconnected(
    tmp_path, monkeypatch, bitstream, capsys, failure_mode
):
    from openpi_client import websocket_client_policy

    args = main.Args(
        record_rollout=str(tmp_path),
        publish=True,
        rtc=False,
        advanced=main.AdvancedArgs(
            smooth_takeoff=False,
            rollout_video_codec="libx264",
            sensor_timeout=5,
            max_sensor_skew=5,
        ),
    )
    robot = deployment.FakeRobot(time.monotonic)
    robot.state_edit = sdk_integers
    robot.link_stats = dict
    video = SDKH265VideoInterface(robot, resize=True, sensor_timeout=5)
    interface = main.TeleavatarV2JointSDKInterface(args.to_sdk_config(), robot=robot, video=video)
    client = deployment.Policy(args, interface, robot)
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: interface)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **_: client)

    def feed(i):
        video.feed(dict(bitstream[i], recv_mono_s=time.monotonic()))

    monkeypatch.setattr(video, "start", lambda: (feed(0), feed(1)))

    orig_submit = interface.submit

    def abort_after_two(*a, **kw):
        n = len(robot.writes)
        if n == 2:
            raise RuntimeError("runtime abort")
        feed(n + 2)
        return orig_submit(*a, **kw)

    monkeypatch.setattr(interface, "submit", abort_after_two)
    if failure_mode == "incomplete_interface":
        monkeypatch.setattr(
            robot,
            "close",
            lambda: {"complete": False, "errors": ["close timed out"], "commands_attempted": True},
        )
    else:
        monkeypatch.setattr(client, "close", lambda: (_ for _ in ()).throw(RuntimeError("transport stuck")))

    with pytest.raises(RuntimeError, match="runtime abort"):
        main.main(args)

    raw, = (tmp_path / "raw").glob("run_*")
    assert (raw / "states_native.parquet").is_file()
    assert (raw / "composite.h265").is_file()
    assert (raw / "steps_raw.jsonl").is_file()
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "videos").exists()
    out = capsys.readouterr().out
    assert str(raw) in out
    assert "finalize" in out


def test_rollout_takeoff_abort_leaves_no_episode_and_allows_next_run(tmp_path, monkeypatch, bitstream):
    from openpi_client import websocket_client_policy

    monkeypatch.setattr(runner, "wait_tick", lambda _deadline: time.monotonic())
    iface_cls = main.TeleavatarV2JointSDKInterface

    def make_env(*, strict=False):
        args = main.Args(
            strict_guards=strict,
            record_rollout=str(tmp_path),
            publish=True,
            rtc=False,
            max_steps=2,
            advanced=main.AdvancedArgs(
                smooth_takeoff=True,
                takeoff_ramp_vel=1.0,
                rollout_video_codec="libx264",
                open_loop_horizon=4,
                sensor_timeout=5,
                max_sensor_skew=5,
            ),
        )
        robot = deployment.FakeRobot(time.monotonic)
        robot.state_edit = sdk_integers
        robot.link_stats = dict
        video = SDKH265VideoInterface(robot, resize=True, sensor_timeout=5)
        interface = iface_cls(args.to_sdk_config(), robot=robot, video=video)
        client = deployment.Policy(args, interface, robot)
        return args, robot, video, interface, client

    # Strict endpoint rejection happens before the recorder creates an episode.
    args0, robot0, video0, interface0, client0 = make_env(strict=True)
    big = deployment.ACTION.copy()
    big[0] += 0.80
    client0.infer = lambda _obs: {"actions": np.tile(big, (12, 1)), "rtc/chunk_id": 1, "rtc/action_horizon": 12}
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: interface0)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **_: client0)
    monkeypatch.setattr(video0, "start", lambda: video0.feed(dict(bitstream[0], recv_mono_s=time.monotonic())))
    with pytest.raises(ValueError, match="Takeoff deviation"):
        main.main(args0)
    assert not list((tmp_path / "raw").glob("*"))
    assert not (tmp_path / "meta/info.json").exists()

    # A fault after two accepted ramp waypoints also leaves the episode index free.
    args1, robot1, video1, interface1, client1 = make_env()
    target = deployment.ACTION.copy()
    target[0] += 0.35
    client1.infer = lambda _obs: {"actions": np.tile(target, (12, 1)), "rtc/chunk_id": 1, "rtc/action_horizon": 12}
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: interface1)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **_: client1)

    def feed1(idx):
        video1.feed(dict(bitstream[idx], recv_mono_s=time.monotonic()))

    monkeypatch.setattr(video1, "start", lambda: (feed1(0), feed1(1)))
    orig_submit1 = interface1.submit

    def abort_on_third_ramp_wp(*a, **kw):
        n = len(robot1.writes)
        if n == 2:
            raise RuntimeError("takeoff ramp fault")
        feed1(n + 2)
        return orig_submit1(*a, **kw)

    monkeypatch.setattr(interface1, "submit", abort_on_third_ramp_wp)
    with pytest.raises(RuntimeError, match="takeoff ramp fault"):
        main.main(args1)

    assert not (tmp_path / "raw/episode_000000").exists()
    assert not (tmp_path / "meta/info.json").exists()
    assert len(robot1.writes) == 2
    assert not list((tmp_path / "raw").glob("*"))

    # A subsequent RolloutRecorder run into the same dataset dir starts cleanly without FileExistsError.
    args2, robot2, video2, interface2, client2 = make_env()
    monkeypatch.setattr(main, "TeleavatarV2JointSDKInterface", lambda _: interface2)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **_: client2)

    def feed2(idx):
        video2.feed(dict(bitstream[idx], recv_mono_s=time.monotonic()))

    monkeypatch.setattr(video2, "start", lambda: (feed2(0), feed2(1)))
    orig_submit2 = interface2.submit

    def feed_and_submit(*a, **kw):
        feed2(len(robot2.writes) + 2)
        return orig_submit2(*a, **kw)

    monkeypatch.setattr(interface2, "submit", feed_and_submit)
    main.main(args2)
    assert (tmp_path / "meta/info.json").is_file()
    info = json.loads((tmp_path / "meta/info.json").read_text())
    assert info["total_episodes"] == 1
    assert info["total_frames"] == 2
    assert (tmp_path / "raw/episode_000000").is_dir()
