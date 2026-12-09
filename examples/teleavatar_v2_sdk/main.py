"""TeleAvatar V2 Joint SDK observation, open-loop and RTC deployment."""

import contextlib
import dataclasses
import functools
import math
from pathlib import Path
import sys
import time
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.teleavatar_v2_ee.shutdown import handle_sigterm
from examples.teleavatar_v2_sdk.lib.contract import validate_chunk
from examples.teleavatar_v2_sdk.lib.contract import validate_metadata
from examples.teleavatar_v2_sdk.lib.joint_safety import blend_joint_chunk_start
from examples.teleavatar_v2_sdk.lib.perf_recorder import PerfRecorder
from examples.teleavatar_v2_sdk.lib.perf_recorder import compute_report
from examples.teleavatar_v2_sdk.lib.perf_recorder import format_report
from examples.teleavatar_v2_sdk.lib.perf_recorder import load_trace
from examples.teleavatar_v2_sdk.lib.perf_recorder import plot_trace
from examples.teleavatar_v2_sdk.lib.sdk_interface import JointSDKConfig
from examples.teleavatar_v2_sdk.lib.sdk_interface import TeleavatarV2JointSDKInterface


@dataclasses.dataclass
class Args(JointSDKConfig):
    observe_only: bool = False
    screenshot_dir: str = ""
    hold_only: bool = False
    packet_trace: str = ""
    perf_trace: str = ""
    perf_plot: str = ""
    record_rollout: str = ""
    rollout_video_codec: str = "auto"
    rollout_keep_raw: bool = True
    remote_host: str = "127.0.0.1"
    remote_port: int = 8000
    ws_connect_timeout: float = 30.0
    ws_request_timeout: float = 10.0
    prompt: str = "perform the manipulation task"
    open_loop_horizon: int = 10
    chunk_blend_steps: int = 4
    rtc: bool = False
    rtc_warmup_steps: int = 2
    rtc_calibration_steps: int = 5
    rtc_inference_delay: int | None = None
    rtc_execution_horizon: int | None = None
    rtc_blend_steps: int = 5
    rtc_max_wait_s: float = 2.0
    max_steps: int = 0


class CheckedPolicy:
    def __init__(self, client, args, metadata, recorder=None):
        self.client = client
        self.args = args
        self.horizon = metadata.get("action_horizon")
        self.recorder = recorder

    def infer(self, observation):
        t0 = time.monotonic()
        result = self.client.infer(observation)
        t1 = time.monotonic()
        actions = validate_chunk(result["actions"], chassis=self.args.enable_chassis)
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
                client_rtt_ms=(t1 - t0) * 1000.0,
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
            from examples.teleavatar_v2_sdk.lib.rollout_recorder import RolloutRecorder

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
        print("StopReport", reports)
        if self.rollout is not None:
            try:
                self.rollout.finish_session(reports, disconnected=not errors)
            except Exception as exc:
                errors.append(exc)
                print(f"Rollout export failed at {self.rollout.raw}: {exc}")
                traceback.print_exc()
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


def run_policy(args, interface, client):
    with DeploymentSession(interface) as session:
        session.arm_rollout(args)
        _play(args, session, client)


def _play(args, session, client):
    interface = session.interface
    session.transport = client
    rollout = session.rollout
    broker = None
    meta = client.get_server_metadata()
    print("Policy metadata", meta)
    validate_metadata(
        meta,
        publish=args.publish,
        rtc=args.rtc,
        control_frequency=args.control_frequency,
        chassis=args.enable_chassis,
        strict=args.strict_contract,
    )
    recorder = None
    if getattr(args, "perf_trace", ""):
        recorder = PerfRecorder(
            args.perf_trace,
            metadata={
                "address": args.address,
                "remote_host": args.remote_host,
                "remote_port": args.remote_port,
                "publish": args.publish,
                "rtc": args.rtc,
                "control_frequency": args.control_frequency,
                "open_loop_horizon": args.open_loop_horizon,
                "chunk_blend_steps": args.chunk_blend_steps,
                "rtc_blend_steps": args.rtc_blend_steps,
                "video_decoder": args.video_decoder,
                "video_queue": args.video_queue,
                "max_steps": args.max_steps,
                "prompt": args.prompt,
                "server_metadata": meta,
            },
        )
        recorder.start_periodic_sampler(interface)
    policy = CheckedPolicy(client, args, meta, recorder=recorder)
    if args.rtc:
        from openpi_client.rtc import RTCActionBroker
        from openpi_client.rtc import RTCBrokerConfig

        horizon = meta.get("action_horizon")
        if horizon is not None:
            if args.rtc_inference_delay is not None and not 0 <= args.rtc_inference_delay < horizon:
                raise ValueError("RTC inference delay must leave a free action")
            if (
                args.rtc_execution_horizon is not None
                and not (args.rtc_inference_delay or 0) < args.rtc_execution_horizon <= horizon
            ):
                raise ValueError("RTC execution horizon outside handshake bounds")
        config = RTCBrokerConfig(
            control_frequency=args.control_frequency,
            warmup_steps=args.rtc_warmup_steps,
            calibration_steps=args.rtc_calibration_steps,
            inference_delay=args.rtc_inference_delay,
            execution_horizon=args.rtc_execution_horizon,
            max_wait_s=args.rtc_max_wait_s,
            blend_steps=args.rtc_blend_steps,
            max_observation_age_s=args.sensor_timeout,
            rtc_training_max_delay=meta.get("rtc_training_max_delay", 0),
        )
        broker = RTCActionBroker(policy, config, chunk_validator=interface.preflight)
    elif meta.get("action_horizon", args.open_loop_horizon) < args.open_loop_horizon:
        raise ValueError("Open-loop horizon exceeds server action_horizon")
    raw_supplier = functools.partial(interface.get_policy_observation, args.prompt)
    if recorder is None:
        supplier = raw_supplier
    else:

        def supplier():
            obs = raw_supplier()
            if interface.last_obs_metrics is not None:
                recorder.record_obs(interface.last_obs_metrics)
            return obs

    count = 0
    started_playback = time.monotonic()
    try:
        if broker is not None:
            session.transport = broker
            if args.publish:
                broker.infer(supplier)
                broker.reset()  # Discard all rows, retain measured delay and execution horizon.
        if rollout is not None:
            rollout.start_live(meta)
        if args.publish:
            interface.enable_output()
        if recorder is not None:
            recorder.set_live_playback(active=True)
        period = 1 / args.control_frequency
        deadline = previous = previous_stamp = earliest_submit = prev_submit = None
        started_playback = time.monotonic()
        while not args.max_steps or count < args.max_steps:
            if broker is not None:
                woke = wait_tick(deadline)
                jitter_ms = None if deadline is None else (woke - deadline) * 1000.0
                t_b0 = time.monotonic()
                result = broker.infer(supplier)
                t_b1 = time.monotonic()
                submitted = interface.submit(result["actions"], result["rtc/observed_at"], not_before=earliest_submit)
                count += 1
                if rollout is not None:
                    rollout.record_step(count - 1, "rtc", interface.last_submit_context)
                t_s1 = time.monotonic()
                if recorder is not None:
                    recorder.record_step(
                        step=count - 1,
                        period_ms=None if prev_submit is None else (submitted - prev_submit) * 1000.0,
                        jitter_ms=jitter_ms,
                        broker_ms=(t_b1 - t_b0) * 1000.0,
                        preflight_ms=0.0,
                        submit_ms=(t_s1 - t_b1) * 1000.0,
                        control_ms=(t_s1 - t_b0) * 1000.0,
                        obs_to_submit_ms=(submitted - result["rtc/observed_at"]) * 1000.0,
                        mode="rtc",
                    )
                prev_submit = submitted
                earliest_submit = submitted + 0.8 * period
                deadline = _next_deadline(deadline, period, submitted)
                continue
            obs = supplier()
            stamp = obs.pop("_ee_observed_at")
            chunk = validate_chunk(
                policy.infer(obs)["actions"], chassis=args.enable_chassis, horizon=args.open_loop_horizon
            )
            full_chunk = chunk.copy()
            chunk = full_chunk[: args.open_loop_horizon]
            if previous is not None and args.publish:
                q = interface.robot.last_command()
                previous[:7], previous[8:15] = q[:7], q[7:]
            t_pf0 = time.monotonic()
            chunk = blend_joint_chunk_start(previous, chunk, args.chunk_blend_steps)
            full_chunk[: len(chunk)] = chunk
            interface.preflight(full_chunk)
            preflight_ms = (time.monotonic() - t_pf0) * 1000.0
            mixed = min(len(chunk), args.chunk_blend_steps) if previous is not None and len(chunk) > 1 else 0
            anchor_stamp = previous_stamp
            for i, action in enumerate(chunk):
                woke = wait_tick(deadline)
                jitter_ms = None if deadline is None else (woke - deadline) * 1000.0
                effective = min(stamp, anchor_stamp) if i < max(1, mixed - 1) and mixed else stamp
                t_s0 = time.monotonic()
                submitted = interface.submit(action, effective, not_before=earliest_submit)
                count += 1
                if rollout is not None:
                    rollout.record_step(count - 1, "open_loop", interface.last_submit_context)
                t_s1 = time.monotonic()
                if recorder is not None:
                    step_pf = preflight_ms if i == 0 else 0.0
                    recorder.record_step(
                        step=count - 1,
                        period_ms=None if prev_submit is None else (submitted - prev_submit) * 1000.0,
                        jitter_ms=jitter_ms,
                        broker_ms=0.0,
                        preflight_ms=step_pf,
                        submit_ms=(t_s1 - t_s0) * 1000.0,
                        control_ms=(t_s1 - t_s0) * 1000.0 + step_pf,
                        obs_to_submit_ms=(submitted - effective) * 1000.0,
                        mode="open_loop",
                    )
                prev_submit = submitted
                previous, previous_stamp = action.copy(), effective
                earliest_submit = submitted + 0.8 * period
                deadline = _next_deadline(deadline, period, submitted)
                if args.max_steps and count >= args.max_steps:
                    break
        interface.wait_for_last_target()
        print(
            "Playback",
            {"steps": count, "elapsed_s": time.monotonic() - started_playback, "first_action": interface.first_action},
        )
    finally:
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
                    trace_data = load_trace(args.perf_trace)
                    report = compute_report(trace_data)
                    print(format_report(report))
                    print(f"Perf trace saved to: {args.perf_trace}")
                    if getattr(args, "perf_plot", ""):
                        out_png = plot_trace(trace_data, report, args.perf_plot)
                        print(f"Perf plot saved to: {out_png}")
                except Exception as exc:
                    print(f"PerfRecorder summary error: {exc}")

            session.perf_finalize = _finalize_perf


def main(args):
    if args.observe_only and (args.publish or args.rtc or args.hold_only):
        raise ValueError("--observe-only requires read-only mode")
    if args.hold_only and (not args.publish or args.rtc):
        raise ValueError("--hold-only requires --publish")
    if args.max_steps < 0 or args.open_loop_horizon < 1 or args.chunk_blend_steps < 0:
        raise ValueError("Invalid playback parameters")
    args.validate()
    if args.rollout_video_codec != "auto":
        from examples.teleavatar_v2_sdk.lib.rollout_recorder import CODECS

        if args.rollout_video_codec not in CODECS:
            raise ValueError("Invalid --rollout-video-codec")
    if args.record_rollout:
        if args.observe_only or args.hold_only:
            raise ValueError("--record-rollout requires policy playback")
        if round(args.control_frequency) != args.control_frequency:
            raise ValueError("--record-rollout requires an integer control frequency")
    if not (
        0 < args.remote_port < 65536
        and all(0 < x < math.inf for x in (args.ws_connect_timeout, args.ws_request_timeout, args.rtc_max_wait_s))
    ):
        raise ValueError("Invalid network port or timeout")
    if (
        min(args.rtc_warmup_steps, args.rtc_calibration_steps, args.rtc_blend_steps) < 0
        or (args.rtc_inference_delay is not None and args.rtc_inference_delay < 0)
        or (args.rtc_execution_horizon is not None and args.rtc_execution_horizon < 1)
        or (args.rtc and not args.rtc_calibration_steps and args.rtc_inference_delay is None)
    ):
        raise ValueError("Invalid RTC timing parameters")
    interface = TeleavatarV2JointSDKInterface(args)
    with DeploymentSession(interface) as session:
        session.arm_rollout(args)
        if args.packet_trace:
            interface.video.trace_path = args.packet_trace
        interface.connect()
        if not args.observe_only:
            interface.wait_for_initial_data()
        if args.hold_only:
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
                connect_timeout=args.ws_connect_timeout,
                request_timeout=args.ws_request_timeout,
            )
            _play(args, session, client)


if __name__ == "__main__":
    import tyro

    with handle_sigterm():
        main(tyro.cli(Args))
