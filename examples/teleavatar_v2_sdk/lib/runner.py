"""Warm up the policy, ramp to its first target and play at the requested cadence."""

import logging
import math
import time

import numpy as np

from .joint_safety import joints
from .perf_recorder import PerfRecorder
from .sdk_interface import Phase
from .session import CheckedPolicy
from .session import DeploymentSession
from .session import OpenLoopBroker
from .session import _next_deadline

LOGGER = logging.getLogger(__name__)


def wait_tick(deadline):
    if deadline is not None:
        time.sleep(max(0.0, deadline - time.monotonic()))
    return time.monotonic()


def ramp_to_pose(args, interface, target_action):
    started = time.monotonic()
    advanced = args.advanced
    target = interface.guard.sanitize_chunk(target_action[None], chassis=args.enable_chassis)[0]
    target_q = joints(target)
    interface.guard.limits.check(target_q)
    start = np.asarray(interface.robot.last_command())
    delta = target_q - start
    if args.strict_guards:
        interface.guard.check_takeoff(np.abs(delta))
    period = 1 / advanced.control_frequency
    eff_vel = min(advanced.takeoff_ramp_vel, advanced.takeoff_max_vel or math.inf, args.max_joint_vel)
    step_cap = 0.95 * np.minimum(advanced.max_step_rad, np.minimum(interface.guard.limits.velocity, eff_vel) * period)
    n = math.ceil(np.max(np.abs(delta) / step_cap))
    if target[[7, 15]].any():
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
    if n:
        interface.wait_for_last_target()
    LOGGER.info(
        "Smooth takeoff completed (max_dev=%.3f rad, steps=%d, duration=%.3f s)",
        np.max(np.abs(delta)), n, time.monotonic() - started,
    )
    return last


def _make_broker(args, interface, policy, meta):
    advanced = args.advanced
    if not args.rtc:
        return OpenLoopBroker(policy, interface, advanced.open_loop_horizon, advanced.chunk_blend_steps)

    from openpi_client.rtc import RTCActionBroker
    from openpi_client.rtc import RTCBrokerConfig

    config = RTCBrokerConfig(
        control_frequency=advanced.control_frequency,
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
        play(args, session, client)


def play(args, session, client):
    advanced = args.advanced
    interface = session.interface
    session.transport = client
    rollout = session.rollout
    meta = client.get_server_metadata()
    LOGGER.debug("Policy metadata %s", meta)
    args.validate(metadata=meta)
    mode = "rtc" if args.rtc else "open_loop"
    LOGGER.info("Policy server connected to %s:%d (mode=%s)", args.remote_host, args.remote_port, mode)
    recorder = None
    if advanced.perf_trace:
        recorder = PerfRecorder(
            advanced.perf_trace,
            metadata={
                **{key: getattr(args, key) for key in (
                    "address", "remote_host", "remote_port", "publish", "rtc", "max_steps", "prompt",
                )},
                **{key: getattr(advanced, key) for key in (
                    "control_frequency", "open_loop_horizon", "video_decoder", "chunk_blend_steps",
                    "rtc_blend_steps", "video_queue",
                )},
                "server_metadata": meta,
            },
        )
        recorder.start_periodic_sampler(interface)
    policy = CheckedPolicy(client, args, meta, recorder=recorder)

    def supplier():
        obs = interface.get_policy_observation(args.prompt)
        if recorder is not None and interface.last_obs_metrics is not None:
            recorder.record_obs(interface.last_obs_metrics)
        return obs

    count = 0
    period = 1 / advanced.control_frequency
    started_playback = time.monotonic()
    last = None
    try:
        broker = _make_broker(args, interface, policy, meta)
        session.transport = broker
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
            if advanced.smooth_takeoff:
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
            if count == 0 and not args.publish:
                LOGGER.info("Policy warmup complete (RTT %.1f ms)", policy.rtt_ms)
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
                LOGGER.info(
                    "Step %d | %.1f Hz | RTT %.1f ms | clip=%d slew=%d",
                    count, count / (submitted - started_playback), policy.rtt_ms,
                    interface.guard.clip_count, interface.guard.slew_count,
                )
                heartbeat = submitted
            last, deadline = submitted, _next_deadline(deadline, period, submitted)
        interface.wait_for_last_target()
    finally:
        LOGGER.info("Playback %d steps in %.2f s", count, time.monotonic() - started_playback)
        if rollout is not None:
            try:
                interface.disable_output()
            finally:
                rollout.stop_live(accepted_steps=count)
        if recorder is not None:
            session.perf_finalize = recorder.finish_playback(
                interface, count, time.monotonic() - started_playback, advanced.perf_plot
            )
