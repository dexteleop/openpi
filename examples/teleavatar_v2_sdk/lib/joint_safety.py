from dataclasses import dataclass, field
import logging
from pathlib import Path
import time

import numpy as np
import yaml

from .contract import validate_chunk

LOGGER = logging.getLogger(__name__)
ARM_CONFIG = Path(__file__).resolve().parents[3] / "arm_config.yml"
JOINT_NAMES = (
    "l_joint1",
    "l_joint2",
    "l_joint3",
    "l_joint4",
    "l_joint5",
    "l_joint6",
    "l_joint7",
    "r_joint1",
    "r_joint2",
    "r_joint3",
    "r_joint4",
    "r_joint5",
    "r_joint6",
    "r_joint7",
)


def joints(actions):
    return np.concatenate((actions[..., :7], actions[..., 8:15]), axis=-1)


def _fmt_joint_dev(prefix, diff, limit):
    j = int(np.argmax(diff))
    return f"{prefix} (joint={j} [{JOINT_NAMES[j]}], delta={float(diff[j]):.4f} > {limit:.4f} rad)"


def _delta_bounds(origin, cap):
    # An endpoint rounded outwards can fail the native abs(target - origin) <= cap check.
    origin = np.asarray(origin, dtype=np.float64)
    low, high = origin - cap, origin + cap
    return (
        np.where(origin - low > cap, np.nextafter(low, origin), low),
        np.where(high - origin > cap, np.nextafter(high, origin), high),
    )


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
        low_hard = self.lower - tolerance
        high_hard = self.upper + tolerance
        hard_excess = np.maximum(low_hard - q, q - high_hard)
        if np.any(hard_excess > 0):
            idx = np.unravel_index(int(np.argmax(hard_excess)), hard_excess.shape)
            j = idx[-1]
            step_part = f"step={idx[0]}, " if q.ndim > 1 else ""
            raise ValueError(
                f"Hard joint limit ({step_part}joint={j} [{JOINT_NAMES[j]}], "
                f"value={float(q[idx]):.4f} rad, limit=[{float(low_hard[j]):.4f}, {float(high_hard[j]):.4f}] rad)"
            )
        if check_soft and self.margin > 0:
            low_soft = self.lower + self.margin
            high_soft = self.upper - self.margin
            soft_excess = np.maximum(low_soft - q, q - high_soft)
            if np.any(soft_excess > 0):
                idx = np.unravel_index(int(np.argmax(soft_excess)), soft_excess.shape)
                j = idx[-1]
                step_part = f"step={idx[0]}, " if q.ndim > 1 else ""
                raise ValueError(
                    f"Soft joint limit ({step_part}joint={j} [{JOINT_NAMES[j]}], "
                    f"value={float(q[idx]):.4f} rad, limit=[{float(low_soft[j]):.4f}, {float(high_soft[j]):.4f}] rad)"
                )

    def clip(self, q):
        return np.clip(np.asarray(q, dtype=np.float64), self.lower + self.margin, self.upper - self.margin)


@dataclass
class JointGuard:
    limits: JointLimits
    max_joint_vel_rad_s: float = 7.0
    max_step_rad: float = 0.15
    max_takeoff_dev_rad: float = 0.50
    max_tracking_error_rad: float = 0.50
    max_command_dev_rad: float = 0.45
    clip_to_limits: bool = True
    hard_limit_tolerance: float = 0.05
    measured_limit_tolerance: float = 0.02
    strict_guards: bool = False
    _last_clip_warn: float = -np.inf
    _last_slew_warn: float = -np.inf
    clip_count: int = field(init=False)
    slew_count: int = field(init=False)

    def __post_init__(self):
        self.clip_count = 0
        self.slew_count = 0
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
        if self.strict_guards:
            self.limits.check(q, tolerance=self.hard_limit_tolerance, check_soft=False)
        clipped = self.limits.clip(q)
        if self.strict_guards and np.allclose(clipped, q, atol=1e-12):
            return arr
        if np.any(clipped != q):
            self.clip_count += 1
            excess = np.abs(q - clipped)
            i, j = np.unravel_index(excess.argmax(), excess.shape)
            if excess[i, j] > 1e-12:
                now = time.monotonic()
                if now - self._last_clip_warn >= 2.0:
                    self._last_clip_warn = now
                    LOGGER.warning(
                        "Joint command clipped to arm_config.yml limits (%s, max overshoot=%.4f rad)",
                        JOINT_NAMES[j],
                        excess[i, j],
                    )
            arr[:, :7] = clipped[:, :7]
            arr[:, 8:15] = clipped[:, 7:]
        return arr

    def _limit_slew(self, arr, q, previous, measured, step_cap, feedback_cap, first_step_cap):
        limited = q.copy()
        for i in range(len(q)):
            origin = previous if i == 0 else limited[i - 1]
            low, high = _delta_bounds(origin, first_step_cap if i == 0 else step_cap)
            if i == 0:
                feedback_low, feedback_high = _delta_bounds(measured, feedback_cap)
                low = np.maximum(np.maximum(low, feedback_low), self.limits.lower + self.limits.margin)
                high = np.minimum(np.minimum(high, feedback_high), self.limits.upper - self.limits.margin)
                if np.any(low > high):
                    j = int(np.argmax(low - high))
                    raise ValueError(
                        f"No target satisfies joint step, position and feedback limits for {JOINT_NAMES[j]}"
                    )
            limited[i] = np.clip(q[i], low, high)

        excess = np.abs(q - limited)
        i, j = np.unravel_index(excess.argmax(), excess.shape)
        if excess[i, j] > 0:
            self.slew_count += 1
        if excess[i, j] > 1e-10:
            now = time.monotonic()
            if now - self._last_slew_warn >= 2.0:
                self._last_slew_warn = now
                origin = previous if i == 0 else limited[i - 1]
                delta, cap = abs(q[i, j] - origin[j]), (first_step_cap if i == 0 else step_cap)[j]
                if i == 0 and abs(q[0, j] - measured[j]) - feedback_cap > delta - cap:
                    delta, cap = abs(q[0, j] - measured[j]), feedback_cap
                LOGGER.warning(
                    "Joint command slew clipped (%s, requested delta=%.4f rad, limit=%.4f rad)",
                    JOINT_NAMES[j],
                    delta,
                    cap,
                )
        arr[:, :7], arr[:, 8:15] = limited[:, :7], limited[:, 7:]
        return arr

    def check_takeoff(self, deviation):
        if np.any(deviation > self.max_takeoff_dev_rad):
            raise ValueError(_fmt_joint_dev("Takeoff deviation", deviation, self.max_takeoff_dev_rad))

    def preflight(
        self, actions, *, measured, previous, dt, chassis=False, takeoff=True, takeoff_max_vel: float | None = None
    ):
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
        prev_dev = np.abs(previous - measured)
        if np.any(prev_dev > self.max_tracking_error_rad):
            raise ValueError(_fmt_joint_dev("Measured tracking deviation", prev_dev, self.max_tracking_error_rad))
        first_dev = np.abs(q[0] - measured)
        if not self.strict_guards:
            step_cap = np.minimum(self.max_step_rad, np.minimum(self.limits.velocity, self.max_joint_vel_rad_s) * dt)
            command_cap = self.max_takeoff_dev_rad if takeoff else self.max_command_dev_rad
            feedback_cap = min(self.max_tracking_error_rad, command_cap)
            first_step_cap = step_cap
            if takeoff and takeoff_max_vel is not None:
                if not 0 < takeoff_max_vel < np.inf:
                    raise ValueError("Invalid takeoff speed bound")
                first_step_cap = np.minimum(step_cap, takeoff_max_vel * dt)
                feedback_cap = min(feedback_cap, takeoff_max_vel * dt)
            return self._limit_slew(arr, q, previous, measured, step_cap, feedback_cap, first_step_cap)
        if takeoff:
            self.check_takeoff(first_dev)
        if not takeoff and np.any(first_dev > self.max_command_dev_rad):
            raise ValueError(_fmt_joint_dev("Command-to-feedback deviation", first_dev, self.max_command_dev_rad))
        if np.any(first_dev > self.max_tracking_error_rad):
            raise ValueError(_fmt_joint_dev("Target tracking deviation", first_dev, self.max_tracking_error_rad))
        delta = np.abs(np.diff(np.vstack((previous, q)), axis=0))
        if np.any(delta > self.max_step_rad + 1e-10):
            idx = np.unravel_index(int(np.argmax(delta)), delta.shape)
            j = idx[1]
            raise ValueError(
                f"Joint step limit (step={idx[0]}, joint={j} [{JOINT_NAMES[j]}], "
                f"delta={delta[idx]:.4f} > {self.max_step_rad:.4f} rad)"
            )
        vel_cap = np.minimum(self.limits.velocity, self.max_joint_vel_rad_s) * dt
        if np.any(delta > vel_cap + 1e-10):
            excess = delta - vel_cap
            idx = np.unravel_index(int(np.argmax(excess)), excess.shape)
            j = idx[1]
            raise ValueError(
                f"Joint velocity limit (step={idx[0]}, joint={j} [{JOINT_NAMES[j]}], "
                f"delta={delta[idx]:.4f} > {vel_cap[j]:.4f} rad)"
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
