"""TeleAvatar V2 Joint SDK observation, open-loop and RTC deployment."""

import contextlib
import dataclasses
import logging
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Literal

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.teleavatar_v2_ee.shutdown import handle_sigterm
from examples.teleavatar_v2_sdk.lib.contract import validate_chunk
from examples.teleavatar_v2_sdk.lib.contract import validate_metadata
from examples.teleavatar_v2_sdk.lib.joint_safety import blend_joint_chunk_start
from examples.teleavatar_v2_sdk.lib.joint_safety import joints
from examples.teleavatar_v2_sdk.lib.perf_recorder import PerfRecorder
from examples.teleavatar_v2_sdk.lib.perf_recorder import compute_report
from examples.teleavatar_v2_sdk.lib.perf_recorder import format_report
from examples.teleavatar_v2_sdk.lib.perf_recorder import load_trace
from examples.teleavatar_v2_sdk.lib.perf_recorder import plot_trace
from examples.teleavatar_v2_sdk.lib.sdk_interface import JointSDKConfig
from examples.teleavatar_v2_sdk.lib.sdk_interface import Phase
from examples.teleavatar_v2_sdk.lib.sdk_interface import TeleavatarV2JointSDKInterface


LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass
class AdvancedArgs:
    """Session tuning, certificate enrollment, video queues and diagnostics."""

    listen_port: int = JointSDKConfig.listen_port
    server_cert: str = JointSDKConfig.server_cert
    server_key: str = JointSDKConfig.server_key
    client_ca: str = JointSDKConfig.client_ca
    log_dir: str = JointSDKConfig.log_dir
    platform_code: str = JointSDKConfig.platform_code
    hardware_id: str = JointSDKConfig.hardware_id
    login_url: str = JointSDKConfig.login_url
    issue_url: str = JointSDKConfig.issue_url
    http_timeout_ms: int = JointSDKConfig.http_timeout_ms
    sensor_timeout: float = JointSDKConfig.sensor_timeout
    max_sensor_skew: float = JointSDKConfig.max_sensor_skew
    max_source_skew: float | None = JointSDKConfig.max_source_skew
    initial_action_timeout: float = JointSDKConfig.initial_action_timeout
    action_lease: float = JointSDKConfig.action_lease
    writer_progress_timeout: float = JointSDKConfig.writer_progress_timeout
    ready_timeout: float = JointSDKConfig.ready_timeout
    initial_data_timeout: float = JointSDKConfig.initial_data_timeout
    takeoff_max_vel: float | None = JointSDKConfig.takeoff_max_vel
    max_takeoff_dev_rad: float = JointSDKConfig.max_takeoff_dev_rad
    max_command_dev_rad: float = JointSDKConfig.max_command_dev_rad
    max_tracking_error_rad: float = JointSDKConfig.max_tracking_error_rad
    soft_margin: float = JointSDKConfig.soft_margin
    clip_to_limits: bool = JointSDKConfig.clip_to_limits
    hard_limit_tolerance: float = JointSDKConfig.hard_limit_tolerance
    measured_limit_tolerance: float = JointSDKConfig.measured_limit_tolerance
    allowed_fsm: tuple[int, ...] = JointSDKConfig.allowed_fsm
    require_authority_flag: bool = JointSDKConfig.require_authority_flag
    layout_version: int | None = JointSDKConfig.layout_version
    video_queue: str = JointSDKConfig.video_queue
    max_frames: int = JointSDKConfig.max_frames
    max_bytes: int = JointSDKConfig.max_bytes
    strict_video_continuity: bool = JointSDKConfig.strict_video_continuity
    strict_manifest: bool = JointSDKConfig.strict_manifest
    strict_contract: bool = JointSDKConfig.strict_contract
    hold_only: bool = False
    packet_trace: str = ""
    perf_trace: str = ""
    perf_plot: str = ""
    ws_connect_timeout: float = 30.0
    chunk_blend_steps: int = 4
    rtc_warmup_steps: int = 2
    rtc_calibration_steps: int = 5
    rtc_inference_delay: int | None = None
    rtc_execution_horizon: int | None = None
    rtc_blend_steps: int = 5
    rtc_max_wait_s: float = 2.0


@dataclasses.dataclass
class _DailyArgs:
    address: str = JointSDKConfig.address
    pki_dir: str = JointSDKConfig.pki_dir
    cert_path: str = JointSDKConfig.cert_path
    key_path: str = JointSDKConfig.key_path
    tls: str = JointSDKConfig.tls
    cert_environment: str = JointSDKConfig.cert_environment
    remote_host: str = "127.0.0.1"
    remote_port: int = 8000
    prompt: str = "perform the manipulation task"
    #: Send motion commands to the robot.
    publish: bool = JointSDKConfig.publish
    rtc: bool = False
    enable_chassis: bool = JointSDKConfig.enable_chassis
    chassis_limits: tuple[float, float, float] = JointSDKConfig.chassis_limits
    record_rollout: str = ""  # Dataset directory for LeRobot episodes.
    #: Offline encoder for the recorded camera views.
    rollout_video_codec: str = "auto"
    rollout_keep_raw: bool = True
    #: Playback steps (0 runs until interrupted).
    max_steps: int = 0
    observe_only: bool = JointSDKConfig.observe_only
    screenshot_dir: str = ""
    control_frequency: float = JointSDKConfig.control_frequency
    open_loop_horizon: int = 10
    smooth_takeoff: bool = True
    takeoff_ramp_vel: float = 1.0
    #: Maximum joint velocity in rad/s.
    max_joint_vel: float = JointSDKConfig.max_joint_vel
    #: Maximum joint displacement per control tick in radians.
    max_step_rad: float = JointSDKConfig.max_step_rad
    strict_guards: bool = JointSDKConfig.strict_guards
    ws_request_timeout: float = 120.0
    video_decoder: Literal["hevc", "hevc_cuvid", "auto"] = JointSDKConfig.video_decoder
    resize_images: bool = JointSDKConfig.resize_images


@dataclasses.dataclass
class Args(_DailyArgs):
    advanced: AdvancedArgs = dataclasses.field(default_factory=AdvancedArgs)

    def to_sdk_config(self) -> JointSDKConfig:
        options = vars(self) | vars(self.advanced)
        fields = dataclasses.fields(JointSDKConfig)
        return JointSDKConfig(**{field.name: options[field.name] for field in fields if field.name in options})

    def validate(self):
        self.to_sdk_config().validate()
        if not 0 < self.takeoff_ramp_vel < math.inf:
            raise ValueError("Invalid takeoff ramp velocity")


class CheckedPolicy:
    def __init__(self, client, args, metadata, recorder=None):
        self.client = client
        self.args = args
        self.rtt_ms = 0.0
        self.horizon = metadata.get("action_horizon")
        self.recorder = recorder

    def infer(self, observation):
        t0 = time.monotonic()
        result = self.client.infer(observation)
        t1 = time.monotonic()
        self.rtt_ms = (t1 - t0) * 1000
        actions = validate_chunk(
            result["actions"], chassis=self.args.enable_chassis,
            horizon=None if self.args.rtc else self.args.open_loop_horizon,
        )
        if self.args.rtc or "rtc/action_horizon" in result:
            declared = result.get("rtc/action_horizon")
            if type(declared) is not int or declared != len(actions):
                raise ValueError("Response rtc/action_horizon differs from actual action count")
        if self.horizon is not None and self.horizon != len(actions):
            raise ValueError("Response length differs from declared action_horizon")
        t2 = time.monotonic()
        if self.recorder is not None:
            req_meta = {}
            for src, dst in (
                ("rtc/prev_chunk_id", "rtc_prev_chunk_id"),
                ("rtc/prefix_start", "rtc_prefix_start"),
                ("rtc/inference_delay", "rtc_inference_delay"),
                ("rtc/execution_horizon", "rtc_execution_horizon"),
            ):
                if src in observation:
                    req_meta[dst] = observation[src]
            resp_meta = {"action_rows": len(actions)}
            for src, dst in (
                ("rtc/chunk_id", "rtc_chunk_id"),
                ("rtc/action_horizon", "rtc_action_horizon"),
                ("rtc/prefix_shortfall", "rtc_prefix_shortfall"),
            ):
                if src in result:
                    resp_meta[dst] = result[src]
            self.recorder.record_infer(
                client_rtt_ms=self.rtt_ms,
                validate_ms=(t2 - t1) * 1000.0,
                server_timing=result.get("server_timing"),
                policy_timing=result.get("policy_timing"),
                request_meta=req_meta,
                response_meta=resp_meta,
            )
        return {**result, "actions": actions}

    def reset(self):
        self.client.reset()

    def close(self):
        self.client.close()


def _next_deadline(previous, period, submitted):
    if previous is None:
        return submitted + period
    periods = max(1, math.floor((submitted - previous) / period) + 1)
    return previous + periods * period


def wait_tick(deadline):
    if deadline is not None:
        time.sleep(max(0.0, deadline - time.monotonic()))
    return time.monotonic()


class DeploymentSession:
    def __init__(self, interface):
        self.interface = interface
        self.transport = None
        self.perf_finalize = None
        self.rollout = None

    def arm_rollout(self, args):
        if args.record_rollout:
            from examples.teleavatar_v2_sdk.lib.rollout_spool import RolloutRecorder

            self.rollout = RolloutRecorder(args, self.interface)

    def __enter__(self):
        return self

    def close(self):
        reports = {}
        errors = []
        try:
            reports["disable_output"] = self.interface.disable_output()
        except BaseException as exc:
            errors.append(exc)
        if self.transport is not None:
            try:
                self.transport.close()
                self.transport = None
                reports["transport"] = "closed"
            except BaseException as exc:
                reports["transport"] = repr(exc)
                errors.append(exc)
        try:
            report = self.interface.close(transport_drained=self.transport is None)
            reports["interface"] = report
            if not report["complete"] or report["errors"]:
                errors.append(RuntimeError(f"Session stop: {report}"))
        except BaseException as exc:
            errors.append(exc)
        return reports, errors

    def __exit__(self, _kind, primary, _traceback):
        reports, errors = self.close()
        if self.rollout is not None:
            try:
                interface_report = reports.get("interface")
                disconnected = bool(
                    isinstance(interface_report, dict)
                    and interface_report.get("complete")
                    and self.transport is None
                )
                if disconnected and self.rollout.owns_raw:
                    LOGGER.info("Finalizing rollout...")
                self.rollout.finish_session(reports, disconnected=disconnected)
            except Exception as exc:
                errors.append(exc)
                print(f"Rollout export failed at {self.rollout.raw}: {exc}")
                traceback.print_exc()
        if primary is not None or errors:
            print("StopReport", reports)
        if self.perf_finalize is not None:
            self.perf_finalize(reports)
            self.perf_finalize = None
        if errors:
            error = primary if primary is not None else errors[0]
            error.cleanup_report = reports
            error.cleanup_session = self  # Retain both owners for a drain retry.
            for exc in errors:
                error.add_note(f"Cleanup: {exc!r}")
            error.add_note(f"Cleanup report: {reports}")
            if primary is None:
                raise error
        return False


class OpenLoopBroker:
    def __init__(self, policy, interface, horizon, blend_steps):
        self.policy = policy
        self.interface = interface
        self.horizon = horizon
        self.blend_steps = blend_steps
        self.reset()

    def reset(self):
        self.chunk = self.stamps = ()
        self.cursor = 0

    def close(self):
        self.policy.close()

    def infer(self, supplier):
        preflight_ms = 0.0
        if self.cursor == len(self.chunk):
            obs = supplier()
            stamp = obs.pop("_ee_observed_at")
            actions = self.policy.infer(obs)["actions"]
            previous = self.chunk[-1].copy() if self.cursor else None
            if previous is not None:
                q = self.interface.previous(joints(previous))
                previous[:7], previous[8:15] = q[:7], q[7:]
            chunk = blend_joint_chunk_start(previous, actions[:self.horizon], self.blend_steps)
            if self.interface.config.strict_guards:
                entered = time.monotonic()
                actions = actions.copy()
                actions[:len(chunk)] = chunk
                chunk = self.interface.preflight(actions)[:self.horizon]
                preflight_ms = (time.monotonic() - entered) * 1000
            self.chunk = chunk
            stamps = np.full(len(chunk), stamp)
            if previous is not None and len(chunk) > 1 and self.blend_steps:
                mixed = max(1, min(len(chunk), self.blend_steps) - 1)
                stamps[:mixed] = min(stamp, self.stamps[-1])
            self.stamps, self.cursor = stamps, 0
        i = self.cursor
        self.cursor += 1
        return {"actions": self.chunk[i], "rtc/observed_at": self.stamps[i], "preflight_ms": preflight_ms}


def ramp_to_pose(args, interface, target_action):
    target = interface.guard.sanitize_chunk(target_action[None], chassis=args.enable_chassis)[0]
    target_q = joints(target)
    interface.guard.limits.check(target_q)
    start = np.asarray(interface.robot.last_command())
    delta = target_q - start
    if args.strict_guards:
        interface.guard.check_takeoff(np.abs(delta))
    period = 1 / args.control_frequency
    eff_vel = min(args.takeoff_ramp_vel, args.advanced.takeoff_max_vel or math.inf, args.max_joint_vel)
    step_cap = 0.95 * np.minimum(args.max_step_rad, np.minimum(interface.guard.limits.velocity, eff_vel) * period)
    n = math.ceil(np.max(np.abs(delta) / step_cap))
    if n == 0 and not target[[7, 15]].any():
        LOGGER.info("At takeoff pose")
        return None
    n = max(1, n)
    wp = np.zeros_like(target)
    deadline = last = None
    for step in range(1, n + 1):
        wait_tick(deadline)
        alpha = step / n
        q = start + alpha * delta
        wp[:7], wp[8:15], wp[[7, 15]] = q[:7], q[7:], alpha * target[[7, 15]]
        _, _, observed = interface.measured()
        record = interface.submit(wp, observed, not_before=None if last is None else last + 0.8 * period)
        last = record.submit_mono_s
        deadline = _next_deadline(deadline, period, last)
    interface.wait_for_last_target()
    LOGGER.info("Smooth takeoff complete (%d steps, %.3f rad)", n, np.max(np.abs(delta)))
    return last


def _make_broker(args, interface, policy, meta):
    advanced = args.advanced
    if not args.rtc:
        if meta.get("action_horizon", args.open_loop_horizon) < args.open_loop_horizon:
            raise ValueError("Open-loop horizon exceeds server action_horizon")
        return OpenLoopBroker(policy, interface, args.open_loop_horizon, advanced.chunk_blend_steps)

    from openpi_client.rtc import RTCActionBroker
    from openpi_client.rtc import RTCBrokerConfig

    horizon = meta.get("action_horizon")
    if horizon is not None:
        if advanced.rtc_inference_delay is not None and not 0 <= advanced.rtc_inference_delay < horizon:
            raise ValueError("RTC inference delay must leave a free action")
        if (
            advanced.rtc_execution_horizon is not None
            and not (advanced.rtc_inference_delay or 0) < advanced.rtc_execution_horizon <= horizon
        ):
            raise ValueError("RTC execution horizon outside handshake bounds")
    config = RTCBrokerConfig(
        control_frequency=args.control_frequency,
        warmup_steps=advanced.rtc_warmup_steps,
        calibration_steps=advanced.rtc_calibration_steps,
        inference_delay=advanced.rtc_inference_delay,
        execution_horizon=advanced.rtc_execution_horizon,
        max_wait_s=advanced.rtc_max_wait_s,
        blend_steps=advanced.rtc_blend_steps,
        max_observation_age_s=advanced.sensor_timeout,
        rtc_training_max_delay=meta.get("rtc_training_max_delay", 0),
    )

    def validate_chunk_for_phase(actions):
        if not args.publish or interface.phase != Phase.READ_ONLY:
            interface.preflight(actions)

    return RTCActionBroker(policy, config, chunk_validator=validate_chunk_for_phase if args.strict_guards else None)


def run_policy(args, interface, client):
    with DeploymentSession(interface) as session:
        session.arm_rollout(args)
        _play(args, session, client)


def _play(args, session, client):
    advanced = args.advanced
    interface = session.interface
    session.transport = client
    rollout = session.rollout
    meta = client.get_server_metadata()
    LOGGER.debug("Policy metadata %s", meta)
    validate_metadata(
        meta,
        publish=args.publish,
        rtc=args.rtc,
        control_frequency=args.control_frequency,
        chassis=args.enable_chassis,
        strict=advanced.strict_contract,
    )
    recorder = None
    if advanced.perf_trace:
        recorder = PerfRecorder(
            advanced.perf_trace,
            metadata={
                **{key: getattr(args, key) for key in (
                    "address", "remote_host", "remote_port", "publish", "rtc", "control_frequency",
                    "open_loop_horizon", "video_decoder", "max_steps", "prompt",
                )},
                "chunk_blend_steps": advanced.chunk_blend_steps,
                "rtc_blend_steps": advanced.rtc_blend_steps,
                "video_queue": advanced.video_queue,
                "server_metadata": meta,
            },
        )
        recorder.start_periodic_sampler(interface)
    policy = CheckedPolicy(client, args, meta, recorder=recorder)
    broker = _make_broker(args, interface, policy, meta)
    session.transport = broker

    def supplier():
        obs = interface.get_policy_observation(args.prompt)
        if recorder is not None and interface.last_obs_metrics is not None:
            recorder.record_obs(interface.last_obs_metrics)
        return obs

    count = 0
    period = 1 / args.control_frequency
    mode = "rtc" if args.rtc else "open_loop"
    started_playback = time.monotonic()
    last = None
    try:
        if args.publish:
            if args.rtc:
                target = broker.infer(supplier)["actions"]
                broker.reset()
            else:
                obs = supplier()
                obs.pop("_ee_observed_at")
                target = policy.infer(obs)["actions"][0]
            LOGGER.info("Policy warmup complete (RTT %.1f ms)", policy.rtt_ms)
            interface.enable_output()
        if args.publish and args.smooth_takeoff:
            last = ramp_to_pose(args, interface, target)
        else:
            LOGGER.info("Smooth takeoff skipped")
        if rollout is not None:
            rollout.start_live(meta)
        if recorder is not None:
            recorder.set_live_playback(active=True)
        started_playback = heartbeat = time.monotonic()
        deadline = None if last is None else last + period
        while not args.max_steps or count < args.max_steps:
            woke = wait_tick(deadline)
            result = broker.infer(supplier)
            ready = time.monotonic()
            stamp = result["rtc/observed_at"]
            earliest = None if last is None else last + 0.8 * period
            record = interface.submit(result["actions"], stamp, not_before=earliest)
            count += 1
            submitted = record.submit_mono_s
            if rollout is not None:
                rollout.record_step(count - 1, mode, record)
            if recorder is not None:
                submit_ms = (time.monotonic() - ready) * 1000
                preflight_ms = result.get("preflight_ms", 0.0)
                broker_ms = (ready - woke) * 1000 if args.rtc else 0.0
                recorder.record_step(
                    step=count - 1, mode=mode, period_ms=None if last is None else (submitted - last) * 1000,
                    jitter_ms=None if deadline is None else (woke - deadline) * 1000, preflight_ms=preflight_ms,
                    broker_ms=broker_ms, submit_ms=submit_ms,
                    control_ms=submit_ms + broker_ms + preflight_ms, obs_to_submit_ms=(submitted - stamp) * 1000,
                )
            if submitted - heartbeat >= 2.0:
                LOGGER.info("Step %d | %.1f Hz | RTT %.1f ms", count, count / (submitted - started_playback), policy.rtt_ms)
                heartbeat = submitted
            last, deadline = submitted, _next_deadline(deadline, period, submitted)
        interface.wait_for_last_target()
    except KeyboardInterrupt:
        pass
    finally:
        LOGGER.info("Playback %d steps in %.2f s", count, time.monotonic() - started_playback)
        if rollout is not None:
            try:
                interface.disable_output()
            finally:
                rollout.stop_live(accepted_steps=count)
        if recorder is not None:
            summary_payload = {
                "steps": count,
                "elapsed_s": round(time.monotonic() - started_playback, 4),
                "first_action": interface.first_action,
            }
            with contextlib.suppress(Exception):
                summary_payload["link_stats"] = interface.robot.link_stats()
            with contextlib.suppress(Exception):
                if not interface.joint_only:
                    summary_payload["video_diagnostics"] = interface.video.diagnostics()

            def _finalize_perf(stop_reports):
                summary_payload["stop_report"] = stop_reports
                recorder.record_summary(summary_payload)
                writer_err = recorder.close()
                if writer_err:
                    print(f"PerfRecorder writer warning: {writer_err}")
                    return
                try:
                    trace_data = load_trace(advanced.perf_trace)
                    report = compute_report(trace_data)
                    print(format_report(report))
                    print(f"Perf trace saved to: {advanced.perf_trace}")
                    if advanced.perf_plot:
                        out_png = plot_trace(trace_data, report, advanced.perf_plot)
                        print(f"Perf plot saved to: {out_png}")
                except Exception as exc:
                    print(f"PerfRecorder summary error: {exc}")

            session.perf_finalize = _finalize_perf


def main(args):
    advanced = args.advanced
    if args.observe_only and (args.publish or args.rtc or advanced.hold_only):
        raise ValueError("--observe-only requires read-only mode")
    if advanced.hold_only and (not args.publish or args.rtc):
        raise ValueError("--advanced.hold-only requires --publish")
    if args.max_steps < 0 or args.open_loop_horizon < 1 or advanced.chunk_blend_steps < 0:
        raise ValueError("Invalid playback parameters")
    args.validate()
    if args.rollout_video_codec != "auto":
        from examples.teleavatar_v2_sdk.lib.rollout_schema import CODECS

        if args.rollout_video_codec not in CODECS:
            raise ValueError("Invalid --rollout-video-codec")
    if args.record_rollout:
        if args.observe_only or advanced.hold_only:
            raise ValueError("--record-rollout requires policy playback")
        if round(args.control_frequency) != args.control_frequency:
            raise ValueError("--record-rollout requires an integer control frequency")
    if not (
        0 < args.remote_port < 65536
        and all(0 < x < math.inf for x in (advanced.ws_connect_timeout, args.ws_request_timeout, advanced.rtc_max_wait_s))
    ):
        raise ValueError("Invalid network port or timeout")
    if (
        min(advanced.rtc_warmup_steps, advanced.rtc_calibration_steps, advanced.rtc_blend_steps) < 0
        or (advanced.rtc_inference_delay is not None and advanced.rtc_inference_delay < 0)
        or (advanced.rtc_execution_horizon is not None and advanced.rtc_execution_horizon < 1)
        or (args.rtc and not advanced.rtc_calibration_steps and advanced.rtc_inference_delay is None)
    ):
        raise ValueError("Invalid RTC timing parameters")
    interface = TeleavatarV2JointSDKInterface(args.to_sdk_config())
    with DeploymentSession(interface) as session, contextlib.suppress(KeyboardInterrupt):
        session.arm_rollout(args)
        if advanced.packet_trace:
            interface.video.trace_path = advanced.packet_trace
        interface.connect()
        LOGGER.info("Connected to robot %s", args.address)
        if not args.observe_only:
            state = interface.wait_for_initial_data()
            LOGGER.info("Sensors ready (seq=%s)", state["seq"])
            if args.publish and state["authority_active"] != 1:
                LOGGER.warning("Control authority is not active on robot (still held by VR?); commands may be ignored")
        if advanced.hold_only:
            interface.enable_output()
            end = time.monotonic() + 0.25
            while time.monotonic() < end:
                interface.measured()
                time.sleep(0.005)
        elif args.observe_only:
            if args.screenshot_dir:
                interface.wait_for_probe_image()
            for i in range(args.max_steps or 1):
                print(interface.probe(args.screenshot_dir))
                if i + 1 < args.max_steps:
                    time.sleep(1 / args.control_frequency)
        else:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy

            client = WebsocketClientPolicy(
                host=args.remote_host,
                port=args.remote_port,
                connect_timeout=advanced.ws_connect_timeout,
                request_timeout=args.ws_request_timeout,
            )
            _play(args, session, client)


if __name__ == "__main__":
    import tyro

    if "--help-advanced" in sys.argv[1:]:
        tyro.cli(Args, args=["--help"])
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        tyro.cli(
            _DailyArgs, args=["--help"], description="Deploy a joint policy. See --help-advanced for --advanced.* options."
        )

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("openpi_client.rtc").setLevel(logging.WARNING)
    with handle_sigterm():
        main(tyro.cli(Args))
