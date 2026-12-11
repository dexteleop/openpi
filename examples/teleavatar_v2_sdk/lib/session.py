"""Shared deployment lifecycle, policy adapters and command-line help."""

from dataclasses import fields
import logging
import math
import sys
import time
import traceback

import numpy as np

from .contract import validate_chunk
from .joint_safety import blend_joint_chunk_start
from .joint_safety import joints

LOGGER = logging.getLogger(__name__)


def parse_cli(args_type, daily_type, description, argv=None):
    """Show daily or advanced help and preserve literal help tokens used as values."""
    import tyro

    advanced_type = next(f.type for f in fields(args_type) if f.name == "advanced")
    value_options = {
        "--" + prefix + f.name.replace("_", "-")
        for cls, prefix in ((daily_type, ""), (advanced_type, "advanced."))
        for f in fields(cls) if f.type is not bool
    }
    tokens = []
    for token in sys.argv[1:] if argv is None else argv:
        if token in ("-h", "--help", "--help-advanced") and "--" not in tokens:
            if tokens and tokens[-1].replace("_", "-") in value_options:
                tokens[-1] += "=" + token
                continue
            help_type = args_type if token == "--help-advanced" else daily_type
            return tyro.cli(help_type, args=["--help"], description=description)
        tokens.append(token)
    return tyro.cli(args_type, args=tokens, description=description)


def log_connected(config):
    LOGGER.info("Connected to robot %s (tls=%s, cert_env=%s)", config.address, config.tls, config.cert_environment)


def log_sensors_ready(interface, state):
    decoder = "" if interface.state_only else f", decoder={interface.video.decoder_name}"
    LOGGER.info("Sensors ready (seq=%s%s)", state["seq"], decoder)
    if interface.config.publish and state["authority_active"] != 1:
        LOGGER.warning("Control authority is not active on robot (still held by VR?). Switch control to AI/SDK for motion.")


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
                errors.append(RuntimeError("Session stop failed"))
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
        if self.perf_finalize is not None:
            try:
                self.perf_finalize(reports)
            except Exception as exc:
                errors.append(exc)
            self.perf_finalize = None
        interrupted = isinstance(primary, KeyboardInterrupt)
        if errors or (primary is not None and not interrupted):
            error = errors[0] if primary is None or interrupted else primary
            error.cleanup_report = reports
            if errors:
                error.cleanup_session = self  # Retain both owners for a drain retry.
            for exc in errors:
                if exc is not error:
                    error.add_note(f"Cleanup: {exc!r}")
            error.add_note(f"StopReport {reports}")
            if error is not primary:
                raise error from None
        return interrupted


def _next_deadline(previous, period, submitted):
    if previous is None:
        return submitted + period
    periods = max(1, math.floor((submitted - previous) / period) + 1)
    return previous + periods * period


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
            horizon=None if self.args.rtc else self.args.advanced.open_loop_horizon,
        )
        if self.args.rtc or "rtc/action_horizon" in result:
            declared = result.get("rtc/action_horizon")
            if type(declared) is not int or declared != len(actions):
                raise ValueError("Response rtc/action_horizon differs from actual action count")
        if self.horizon is not None and self.horizon != len(actions):
            raise ValueError("Response length differs from declared action_horizon")
        t2 = time.monotonic()
        if self.recorder is not None:
            self.recorder.record_policy_infer(observation, result, len(actions), self.rtt_ms, (t2 - t1) * 1000)
        return {**result, "actions": actions}

    def reset(self):
        self.client.reset()

    def close(self):
        self.client.close()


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
