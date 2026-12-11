#!/usr/bin/env python3
"""Deploy a bimanual TeleAvatar V2 EE OpenPI policy through the C++ SDK."""

from __future__ import annotations

import dataclasses
import logging
import math
import pathlib
import sys
import time

import numpy as np
from openpi_client.ee_geometry import _matrix_to_quaternion  # noqa: F401
from openpi_client.ee_geometry import _rot6d_to_quaternion  # noqa: F401
from openpi_client.ee_geometry import _to_quaternion_action_chunk
from openpi_client.ee_geometry import blend_ee_actions
from openpi_client.ee_schema import validate_metadata as _validate_server_metadata

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.teleavatar_v2_ee.se3_trajectory import blend_chunk_start  # noqa: E402
from examples.teleavatar_v2_ee.se3_trajectory import smooth_ee_chunk  # noqa: E402
from examples.teleavatar_v2_ee.shutdown import handle_sigterm  # noqa: E402
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import SDKConfig  # noqa: E402
from examples.teleavatar_v2_ee_sdk.lib.sdk_interface import TeleavatarV2EESDKInterface  # noqa: E402
from examples.teleavatar_v2_sdk.lib.session import DeploymentSession  # noqa: E402
from examples.teleavatar_v2_sdk.lib.session import _next_deadline  # noqa: E402
from examples.teleavatar_v2_sdk.lib.perf_recorder import PerfRecorder  # noqa: E402
from examples.teleavatar_v2_sdk.lib.perf_recorder import compute_report  # noqa: E402
from examples.teleavatar_v2_sdk.lib.perf_recorder import format_report  # noqa: E402
from examples.teleavatar_v2_sdk.lib.perf_recorder import load_trace  # noqa: E402
from examples.teleavatar_v2_sdk.lib.perf_recorder import plot_trace  # noqa: E402


@dataclasses.dataclass
class Args(SDKConfig):
    observe_only: bool = False
    hold_only: bool = False
    pose_only: bool = False
    perf_trace: str = ""
    perf_plot: str = ""
    target_smoothing: float = 0.0

    remote_host: str = "127.0.0.1"
    """Policy server IP address."""

    remote_port: int = 8000
    """Policy server WebSocket port."""

    ws_connect_timeout: float = 30.0
    ws_request_timeout: float = 120.0

    prompt: str = "perform the manipulation task"
    """Language instruction passed to the policy."""

    open_loop_horizon: int = 30
    """Actions executed from each model chunk when RTC is disabled."""

    rtc: bool = False
    """Use Real-Time Chunking with background inference and one action per tick."""

    rtc_warmup_steps: int = 2
    """RTC warm start inferences discarded before latency calibration."""

    rtc_calibration_steps: int = 5
    """RTC inferences timed at startup to estimate the end-to-end delay."""

    rtc_inference_delay: int | None = None
    """Override the measured RTC inference delay in control steps."""

    rtc_execution_horizon: int | None = None
    """Override the RTC execution horizon; default is twice the delay."""

    rtc_max_wait_s: float = 5.0
    """Maximum wait if the RTC action queue runs dry."""

    chunk_blend_steps: int = 10
    """Without RTC: start each chunk at the previous last target and fade that offset out over
    this many targets. A single-waypoint chunk keeps its own target. Set 0 to disable blending."""

    rtc_blend_steps: int = 5
    """With RTC: cross-fade old/new chunk actions for this many steps after a switch; 0 disables."""

    max_steps: int = 0
    """Stop after this many submitted/dry-run actions; 0 runs until Ctrl+C."""


def _validate_args(args: Args) -> None:
    args.validate()
    if args.observe_only and (args.publish or args.rtc or args.hold_only):
        raise ValueError("--observe-only requires read-only mode")
    if args.hold_only and (not args.publish or args.rtc):
        raise ValueError("--hold-only requires --publish")
    if args.pose_only and not (args.observe_only or args.hold_only):
        raise ValueError("--pose-only is only valid with --observe-only or --hold-only")
    if args.perf_plot and not args.perf_trace:
        raise ValueError("--perf-plot requires --perf-trace")
    if not 0 <= args.target_smoothing < 1:
        raise ValueError("target_smoothing must be in [0, 1)")
    if not 0 < args.remote_port <= 65535 or not all(
        0 < value < math.inf for value in (args.ws_connect_timeout, args.ws_request_timeout)
    ):
        raise ValueError("Invalid policy port or timeout")
    if args.open_loop_horizon <= 0:
        raise ValueError("open_loop_horizon must be positive")
    for name in ("chunk_blend_steps", "rtc_blend_steps"):
        if getattr(args, name) < 0:
            raise ValueError(f"{name} cannot be negative")
    if args.rtc:
        if args.rtc_warmup_steps < 0:
            raise ValueError("rtc_warmup_steps cannot be negative")
        if args.rtc_calibration_steps < 0:
            raise ValueError("rtc_calibration_steps cannot be negative")
        if args.rtc_calibration_steps == 0 and args.rtc_inference_delay is None:
            raise ValueError("rtc_calibration_steps=0 requires rtc_inference_delay")
        if args.rtc_inference_delay is not None and args.rtc_inference_delay < 0:
            raise ValueError("rtc_inference_delay cannot be negative")
        if args.rtc_execution_horizon is not None and args.rtc_execution_horizon <= 0:
            raise ValueError("rtc_execution_horizon must be positive")
        if not np.isfinite(args.rtc_max_wait_s) or args.rtc_max_wait_s <= 0.0:
            raise ValueError("rtc_max_wait_s must be finite and positive")
    if args.max_steps < 0:
        raise ValueError("max_steps cannot be negative")


def _extract_action_chunk(result: dict, horizon: int | None = None) -> np.ndarray:
    if "actions" not in result:
        raise RuntimeError(f"Policy response has no 'actions' field: {result.keys()}")
    actions = np.asarray(result["actions"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 20:
        raise RuntimeError(f"Expected policy actions with shape (N, 20), got {actions.shape}")
    if not np.all(np.isfinite(actions)):
        raise RuntimeError("Policy returned non-finite actions")
    if horizon is not None and horizon > len(actions):
        raise RuntimeError(f"open_loop_horizon={horizon} exceeds returned chunk length {len(actions)}")
    return actions[:horizon]


class Playback:
    """Policy observation supplier and fixed-rate submission clock shared by both loops."""

    def __init__(self, args, interface, recorder=None):
        self.args = args
        self.interface = interface
        self.recorder = recorder
        self.period = 1 / args.control_frequency
        self.deadline = self.previous_submit = None
        self.steps = 0

    def observe(self):
        observation = self.interface.get_policy_observation(self.args.prompt)
        if self.recorder:
            self.recorder.record_obs(self.interface.last_obs_metrics)
        return observation

    def wait(self):
        if self.deadline is not None:
            time.sleep(max(0.0, self.deadline - time.monotonic()))
        return time.monotonic()

    def smoothing_anchor_live(self, observed_at, now, *, extra_reserve=0.0):
        reserve = max(2 * self.period, 0.05) + extra_reserve
        return observed_at is not None and now - observed_at < self.args.sensor_timeout - reserve

    def submit(self, action, observed_at, woke, *, broker_ms=0.0, preflight_ms=0.0, before_tick_ms=0.0):
        if self.previous_submit is not None:
            delay = self.previous_submit + 0.8 * self.period - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        start = time.monotonic()
        self.interface.submit(action, observed_at)
        submitted = time.monotonic()
        if self.recorder:
            self.recorder.record_step(
                step=self.steps,
                period_ms=None if self.previous_submit is None else 1000 * (submitted - self.previous_submit),
                jitter_ms=None if self.deadline is None else 1000 * (woke - self.deadline),
                broker_ms=broker_ms,
                preflight_ms=preflight_ms,
                submit_ms=1000 * (submitted - start),
                control_ms=1000 * (submitted - woke) + before_tick_ms,
                obs_to_submit_ms=1000 * (submitted - observed_at),
                mode="rtc" if self.args.rtc else "open_loop",
            )
        self.previous_submit = submitted
        self.steps += 1
        self.deadline = _next_deadline(self.deadline, self.period, submitted)


class RecordedPolicy:
    def __init__(self, client, recorder):
        self.client = client
        self.recorder = recorder

    def infer(self, observation):
        start = time.monotonic()
        result = self.client.infer(observation)
        received = time.monotonic()
        actions = _extract_action_chunk(result)
        self.recorder.record_infer(
            client_rtt_ms=1000 * (received - start),
            validate_ms=1000 * (time.monotonic() - received),
            server_timing=result.get("server_timing"),
            policy_timing=result.get("policy_timing"),
        )
        return {**result, "actions": actions}

    def close(self):
        self.client.close()

    def reset(self):
        self.client.reset()

    def get_server_metadata(self):
        return self.client.get_server_metadata()


def _run(args, interface, session=None, recorder=None):
    from openpi_client import websocket_client_policy

    client = websocket_client_policy.WebsocketClientPolicy(
        host=args.remote_host,
        port=args.remote_port,
        connect_timeout=args.ws_connect_timeout,
        request_timeout=args.ws_request_timeout,
    )
    if session is not None:
        session.transport = client
        _play(args, interface, client, recorder=recorder, session=session)
    else:
        try:
            _play(args, interface, client, recorder=recorder)
        finally:
            try:
                interface.disable_output()
            finally:
                client.close()


def _play(args, interface, client, *, recorder=None, session=None):
    metadata = client.get_server_metadata()
    logging.info("Connected to policy server; metadata=%s", metadata)
    _validate_server_metadata(
        metadata,
        publish=args.publish,
        control_frequency=args.control_frequency,
        rtc=args.rtc,
        delay=args.rtc_inference_delay,
        allow_legacy_20d_state=args.include_gripper_state,
    )
    if recorder:
        client = RecordedPolicy(client, recorder)
    playback = Playback(args, interface, recorder)
    if args.rtc:
        _run_rtc(args, interface, client, playback=playback, session=session)
        return
    if args.publish:
        interface.enable_output()
    if recorder:
        recorder.set_live_playback()
    previous = previous_stamp = None
    infer_s = 0.0
    while not args.max_steps or playback.steps < args.max_steps:
        observation = playback.observe()
        observed = observation.pop("_ee_observed_at")
        infer_start = time.monotonic()
        result = client.infer(observation)
        infer_s = max(infer_s, time.monotonic() - infer_start)
        actions = _to_quaternion_action_chunk(_extract_action_chunk(result, args.open_loop_horizon))
        if args.max_steps:
            actions = actions[: args.max_steps - playback.steps]
        start = time.monotonic()
        raw_actions = actions
        if args.target_smoothing and not playback.smoothing_anchor_live(
            previous_stamp, start, extra_reserve=len(actions) * playback.period + infer_s
        ):
            previous = previous_stamp = None
        blended = 0
        if previous is not None and len(actions) > 1 and args.chunk_blend_steps:
            actions = blend_chunk_start(previous, actions, args.chunk_blend_steps)
            blended = max(1, min(args.chunk_blend_steps, len(actions)) - 1)
        if args.target_smoothing:
            actions = smooth_ee_chunk(previous, actions, args.target_smoothing)
        interface.preflight(actions)
        preflight_ms = (time.monotonic() - start) * 1000
        for i in range(len(actions)):
            before_tick_ms = preflight_ms
            woke = playback.wait()
            if (
                args.target_smoothing
                and previous_stamp is not None
                and not playback.smoothing_anchor_live(
                    previous_stamp, woke, extra_reserve=(len(actions) - i) * playback.period + infer_s
                )
            ):
                # Replan the unsent suffix while the previous native lease is still live.
                start = time.monotonic()
                actions[i:] = smooth_ee_chunk(None, raw_actions[i:], args.target_smoothing)
                interface.preflight(actions[i:])
                preflight_ms += (time.monotonic() - start) * 1000
                previous_stamp = None
            inherits = previous_stamp is not None and (args.target_smoothing or i < blended)
            stamp = min(previous_stamp, observed) if inherits else observed
            playback.submit(actions[i], stamp, woke, preflight_ms=preflight_ms, before_tick_ms=before_tick_ms)
            preflight_ms = 0.0
        previous, previous_stamp = actions[-1], stamp
    if args.publish:
        interface.wait_for_last_target()


def _run_rtc(args, interface, client, *, playback=None, session=None):
    from openpi_client import rtc

    playback = playback or Playback(args, interface)
    smoothed_previous = smoothed_observed_at = None
    validated_rows = iter(())
    preflight_ms = 0.0

    def validate(chunk):
        nonlocal preflight_ms, smoothed_observed_at, validated_rows
        actions = _to_quaternion_action_chunk(chunk)
        if args.target_smoothing:
            if not playback.smoothing_anchor_live(
                smoothed_observed_at, time.monotonic(), extra_reserve=len(actions) * playback.period
            ):
                smoothed_observed_at = None
            anchor = smoothed_previous if smoothed_observed_at is not None else None
            actions = smooth_ee_chunk(anchor, actions, args.target_smoothing)
        start = time.monotonic()
        interface.preflight(actions)
        # The worker fetches chunks. The playback thread installs each validated suffix
        # under the broker lock before infer() returns its first row.
        validated_rows = iter(actions)
        preflight_ms += 1000 * (time.monotonic() - start)

    broker = rtc.RTCActionBroker(
        policy=client,
        action_blender=blend_ee_actions,
        chunk_validator=validate,
        config=rtc.RTCBrokerConfig(
            control_frequency=args.control_frequency,
            warmup_steps=args.rtc_warmup_steps,
            calibration_steps=args.rtc_calibration_steps,
            inference_delay=args.rtc_inference_delay,
            execution_horizon=args.rtc_execution_horizon,
            max_wait_s=args.rtc_max_wait_s,
            blend_steps=args.rtc_blend_steps,
            max_observation_age_s=args.sensor_timeout,
            rtc_training_max_delay=client.get_server_metadata().get("rtc_training_max_delay", 0),
        ),
    )
    if session is not None:
        session.transport = broker
    try:
        broker.infer(playback.observe)
        broker.reset()  # Keep the calibrated delay; discard all pre-admission rows.
        if args.publish:
            interface.enable_output()
        if playback.recorder:
            playback.recorder.set_live_playback()
        while not args.max_steps or playback.steps < args.max_steps:
            woke = playback.wait()
            preflight_ms = 0.0
            result = broker.infer(playback.observe)
            broker_ms = max(0.0, 1000 * (time.monotonic() - woke) - preflight_ms)
            action = next(validated_rows)
            observed = result["rtc/observed_at"]
            if args.target_smoothing and smoothed_observed_at is not None:
                observed = min(observed, smoothed_observed_at)
            playback.submit(action, observed, woke, broker_ms=broker_ms, preflight_ms=preflight_ms)
            if args.target_smoothing:
                smoothed_previous, smoothed_observed_at = action, observed
        if args.publish:
            interface.wait_for_last_target()
    finally:
        if session is None:
            try:
                interface.disable_output()
            finally:
                broker.close()


def _finish_trace(args, recorder, reports):
    recorder.record_summary({"stop_report": reports})
    error = recorder.close()
    if error:
        raise RuntimeError(f"Perf trace write failed: {error}")
    trace = load_trace(args.perf_trace)
    report = compute_report(trace)
    print(format_report(report))
    if args.perf_plot:
        plot_trace(trace, report, args.perf_plot)


@handle_sigterm()
def main(args: Args) -> int:
    _validate_args(args)
    interface = TeleavatarV2EESDKInterface(args, pose_only=True) if args.pose_only else TeleavatarV2EESDKInterface(args)
    with DeploymentSession(interface) as session:
        try:
            recorder = None
            if args.perf_trace:
                recorder = PerfRecorder(args.perf_trace, metadata=dataclasses.asdict(args))
                session.perf_finalize = lambda reports: _finish_trace(args, recorder, reports)
                recorder.start_periodic_sampler(interface)
            interface.connect()
            if args.observe_only:
                if args.pose_only:
                    interface.wait_for_initial_data()
                else:
                    interface.wait_for_probe_image()
                for i in range(args.max_steps or 1):
                    probe = interface.probe()
                    state = probe.pop("state")
                    if state and "arm" in state:
                        probe["ee"] = {
                            side: arm["ee"] for side, arm in zip(("left", "right"), state["arm"], strict=True)
                        }
                        probe["gripper"] = {
                            side: arm.get("gripper") for side, arm in zip(("left", "right"), state["arm"], strict=True)
                        }
                        probe["state"] = {
                            k: state[k]
                            for k in (
                                "seq",
                                "session_epoch",
                                "sample_time_us",
                                "fsm",
                                "fault_active",
                                "authority_active",
                                "fresh_mask",
                            )
                        }
                    print(probe)
                    if recorder and probe["observed_at"] is not None:
                        recorder.record_obs(interface.last_obs_metrics)
                    if i + 1 < args.max_steps:
                        time.sleep(1 / args.control_frequency)
            else:
                interface.wait_for_initial_data()
                if args.hold_only:
                    interface.enable_output()
                    end = time.monotonic() + 0.25
                    while time.monotonic() < end:
                        interface.measured()
                        time.sleep(0.005)
                else:
                    _run(args, interface, session, recorder)
        except KeyboardInterrupt:
            interface.robot.request_cancel()
            return 130
    return 0


if __name__ == "__main__":
    import tyro

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    raise SystemExit(main(tyro.cli(Args)))
