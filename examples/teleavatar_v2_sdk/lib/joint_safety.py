from dataclasses import dataclass
import logging
from pathlib import Path
import time

import numpy as np
import yaml

from .contract import validate_chunk

LOGGER = logging.getLogger(__name__)
ARM_CONFIG = Path(__file__).resolve().parents[3] / "arm_config.yml"


def joints(actions):
    return np.concatenate((actions[..., :7], actions[..., 8:15]), axis=-1)


@dataclass(frozen=True)
class JointLimits:
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray
    margin: float = 0.0

    @classmethod
    def load(cls, margin=0.0):
        config = yaml.safe_load(ARM_CONFIG.read_text())["arms"]

        def both(key):
            return np.array(config["left_arm"][key] + config["right_arm"][key])

        limits = cls(both("lower"), both("upper"), np.tile(config["vel_limit"], 2), margin)
        if not np.isfinite(margin) or margin < 0 or np.any(limits.upper - limits.lower <= 2 * margin):
            raise ValueError("Invalid soft joint margin")
        return limits

    def check(self, q, *, tolerance=0.0, check_soft=True):
        q = np.asarray(q)
        if q.shape[-1:] != (14,) or not np.isfinite(q).all():
            raise ValueError("Expected finite left/right 14 joint angles")
        if np.any(q < self.lower - tolerance) or np.any(q > self.upper + tolerance):
            raise ValueError("Hard joint limit")
        if check_soft and self.margin > 0 and (np.any(q < self.lower + self.margin) or np.any(q > self.upper - self.margin)):
            raise ValueError("Soft joint limit")

    def clip(self, q):
        return np.clip(np.asarray(q, dtype=np.float64), self.lower + self.margin, self.upper - self.margin)


@dataclass
class JointGuard:
    limits: JointLimits
    max_joint_vel_rad_s: float = 4.0
    max_step_rad: float = 0.10
    max_takeoff_dev_rad: float = 0.25
    max_tracking_error_rad: float = 0.35
    max_command_dev_rad: float = 0.30
    clip_to_limits: bool = True
    hard_limit_tolerance: float = 0.05
    measured_limit_tolerance: float = 0.02
    _last_clip_warn: float = 0.0

    def __post_init__(self):
        for v in (
            self.max_joint_vel_rad_s,
            self.max_step_rad,
            self.max_takeoff_dev_rad,
            self.max_tracking_error_rad,
            self.max_command_dev_rad,
        ):
            if not 0 < v < np.inf:
                raise ValueError("Invalid motion bound")
        for v in (self.hard_limit_tolerance, self.measured_limit_tolerance):
            if not 0 <= v < np.inf:
                raise ValueError("Invalid limit tolerance")

    def sanitize_chunk(self, actions, *, chassis=False):
        arr = validate_chunk(actions, chassis=chassis).copy()
        if not self.clip_to_limits:
            return arr
        q = joints(arr)
        # Wildly out-of-range predictions still hard-fail; mild boundary touches clip like ROS2.
        self.limits.check(q, tolerance=self.hard_limit_tolerance, check_soft=False)
        clipped = self.limits.clip(q)
        if not np.allclose(clipped, q, atol=1e-12):
            now = time.monotonic()
            if now - self._last_clip_warn >= 2.0:
                self._last_clip_warn = now
                max_over = float(np.max(np.abs(q - clipped)))
                LOGGER.warning("Joint command clipped to arm_config.yml limits (max overshoot=%.4f rad)", max_over)
            arr[:, :7] = clipped[:, :7]
            arr[:, 8:15] = clipped[:, 7:]
        return arr

    def preflight(self, actions, *, measured, previous, dt, chassis=False, takeoff=True):
        if not 0 < dt < np.inf:
            raise ValueError("Invalid step period")
        arr = self.sanitize_chunk(actions, chassis=chassis)
        q = joints(arr)
        measured = np.asarray(measured)
        previous = np.asarray(previous)
        if np.shape(measured) != (14,) or np.shape(previous) != (14,):
            raise ValueError("Invalid joint baseline")
        self.limits.check(measured, tolerance=self.measured_limit_tolerance, check_soft=False)
        self.limits.check(previous, tolerance=self.measured_limit_tolerance, check_soft=False)
        self.limits.check(q)
        if np.any(np.abs(previous - measured) > self.max_tracking_error_rad):
            raise ValueError("Measured tracking deviation")
        if takeoff and np.any(np.abs(q[0] - measured) > self.max_takeoff_dev_rad):
            raise ValueError("Takeoff deviation")
        if not takeoff and np.any(np.abs(q[0] - measured) > self.max_command_dev_rad):
            raise ValueError("Command-to-feedback deviation")
        if np.any(np.abs(q[0] - measured) > self.max_tracking_error_rad):
            raise ValueError("Target tracking deviation")
        delta = np.abs(np.diff(np.vstack((previous, q)), axis=0))
        if np.any(delta > self.max_step_rad + 1e-10):
            idx = np.unravel_index(int(np.argmax(delta)), delta.shape)
            raise ValueError(
                f"Joint step limit (step={idx[0]}, joint={idx[1]}, delta={delta[idx]:.4f} > {self.max_step_rad:.4f} rad)"
            )
        vel_cap = np.minimum(self.limits.velocity, self.max_joint_vel_rad_s) * dt
        if np.any(delta > vel_cap + 1e-10):
            excess = delta - vel_cap
            idx = np.unravel_index(int(np.argmax(excess)), excess.shape)
            raise ValueError(
                f"Joint velocity limit (step={idx[0]}, joint={idx[1]}, delta={delta[idx]:.4f} > {vel_cap[idx[1]]:.4f} rad)"
            )
        return arr


def blend_joint_chunk_start(previous, actions, steps):
    out = np.array(actions, dtype=float, copy=True)
    if steps < 0:
        raise ValueError("Negative blend length")
    n = min(steps, len(out))
    if previous is not None and n and len(out) > 1:
        out[:n] += (np.asarray(previous) - out[0]) * (1 - np.arange(n) / max(1, n - 1))[:, None]
    return out
