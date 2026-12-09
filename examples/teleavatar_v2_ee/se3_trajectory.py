"""Dependency-free SE(3) interpolation for command-side EE waypoints.

``SE3Interpolator`` traverses each target over one control period with linear
position, optional trigger interpolation, and shortest-path SLERP for
orientation — adding no extra multi-period lag.
"""

from __future__ import annotations

import numpy as np
from openpi_client.ee_geometry import _normalize_quaternion
from openpi_client.ee_geometry import _quaternion_conjugate
from openpi_client.ee_geometry import _quaternion_multiply
from openpi_client.ee_geometry import _quaternion_to_rotvec
from openpi_client.ee_geometry import _rotvec_to_quaternion
from openpi_client.ee_geometry import slerp


def _validate_bimanual_action(action: np.ndarray) -> np.ndarray:
    value = np.asarray(action, dtype=np.float64)
    if value.shape != (16,) or not np.all(np.isfinite(value)):
        raise ValueError(f"Expected a finite 16D quaternion action, got shape {value.shape}")
    for start in (0, 8):
        if float(np.linalg.norm(value[start + 3 : start + 7])) < 1e-8:
            raise ValueError("Quaternion action contains a near-zero quaternion")
    return value.copy()


def blend_chunk_start(previous: np.ndarray, chunk: np.ndarray, steps: int) -> np.ndarray:
    """Start a new bimanual chunk at ``previous`` and fade that offset out over ``steps`` targets.

    A new chunk is anchored on the measured pose, which lags the previous chunk's last
    target while the arm moves; without blending the command snaps back by that lag in one
    control period. Each arm's position offset and rotation offset (left-multiplied, i.e.
    in the shoulder frame) between ``previous`` and the chunk's first target are scaled by
    a cosine fade from 1 to 0. Single-waypoint chunks retain their target.
    Gripper triggers keep the chunk's values. ``steps <= 0`` returns an unchanged copy.
    """
    previous = _validate_bimanual_action(previous)
    values = np.array(chunk, dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[1] != 16 or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected a finite (N, 16) quaternion chunk, got shape {values.shape}")
    if steps <= 0 or len(values) <= 1:
        return values
    for start in (0, 8):
        position_offset = previous[start : start + 3] - values[0, start : start + 3]
        rotation_offset = _quaternion_to_rotvec(
            _quaternion_multiply(
                previous[start + 3 : start + 7], _quaternion_conjugate(values[0, start + 3 : start + 7])
            )
        )
        count = min(steps, len(values))
        values[0, start : start + 7] = previous[start : start + 7]
        for index in range(1, count - 1):
            fade = 0.5 + 0.5 * float(np.cos(np.pi * index / (count - 1)))
            values[index, start : start + 3] += fade * position_offset
            values[index, start + 3 : start + 7] = _quaternion_multiply(
                _rotvec_to_quaternion(fade * rotation_offset), values[index, start + 3 : start + 7]
            )
    return values


def _slerp_pair(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc SLERP for two unit xyzw quaternions with shape ``(2, 4)``."""
    dots = np.einsum("ij,ij->i", q0, q1)
    q1_aligned = np.where(dots[:, None] < 0.0, -q1, q1)
    dots = np.minimum(np.abs(dots), 1.0)
    linear = dots > 0.999999
    safe_dots = np.where(linear, 0.0, dots)
    theta = np.arccos(safe_dots)
    sin_theta = np.where(linear, 1.0, np.sin(theta))
    w0 = np.where(linear, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / sin_theta)
    w1 = np.where(linear, alpha, np.sin(alpha * theta) / sin_theta)
    out = w0[:, None] * q0 + w1[:, None] * q1_aligned
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def smooth_ee_action(previous: np.ndarray, target: np.ndarray, smoothing: float) -> np.ndarray:
    """Apply exponential SE(3) smoothing between ``previous`` and ``target`` (16D xyzw actions).

    ``smoothing=0.0`` returns ``target`` unchanged; larger values in ``(0, 1)`` retain more of
    ``previous`` for both arms' positions and orientations while keeping gripper triggers direct.
    """
    if not np.isfinite(smoothing) or not 0.0 <= smoothing < 1.0:
        raise ValueError(f"target smoothing must be in [0, 1), got {smoothing}")
    prev = _validate_bimanual_action(previous)
    cur = _validate_bimanual_action(target)
    if smoothing == 0.0:
        return cur
    alpha = 1.0 - float(smoothing)
    prev_arms = prev.reshape(2, 8)
    cur_arms = cur.reshape(2, 8)
    q0 = prev_arms[:, 3:7] / np.linalg.norm(prev_arms[:, 3:7], axis=-1, keepdims=True)
    q1 = cur_arms[:, 3:7] / np.linalg.norm(cur_arms[:, 3:7], axis=-1, keepdims=True)
    out = cur.copy()
    out_arms = out.reshape(2, 8)
    out_arms[:, :3] = (1.0 - alpha) * prev_arms[:, :3] + alpha * cur_arms[:, :3]
    out_arms[:, 3:7] = _slerp_pair(q0, q1, alpha)
    return out


def smooth_ee_chunk(previous: np.ndarray | None, chunk: np.ndarray, smoothing: float) -> np.ndarray:
    """Apply exponential SE(3) smoothing sequentially across an ``(N, 16)`` quaternion chunk."""
    if not np.isfinite(smoothing) or not 0.0 <= smoothing < 1.0:
        raise ValueError(f"target smoothing must be in [0, 1), got {smoothing}")
    values = np.array(chunk, dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[1] != 16 or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected a finite (N, 16) quaternion chunk, got shape {values.shape}")
    if smoothing == 0.0 or len(values) == 0:
        return values
    arms = values.reshape(len(values), 2, 8)
    norms = np.linalg.norm(arms[:, :, 3:7], axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Quaternion action contains a near-zero quaternion")
    arms[:, :, 3:7] /= norms
    alpha = 1.0 - float(smoothing)
    one_minus_alpha = 1.0 - alpha
    if previous is not None:
        prev_arms = _validate_bimanual_action(previous).reshape(2, 8)
        prev_pos = prev_arms[:, :3].copy()
        prev_quat = prev_arms[:, 3:7] / np.linalg.norm(prev_arms[:, 3:7], axis=-1, keepdims=True)
        start_index = 0
    else:
        prev_pos = arms[0, :, :3].copy()
        prev_quat = arms[0, :, 3:7].copy()
        start_index = 1
    for i in range(start_index, len(arms)):
        prev_pos = one_minus_alpha * prev_pos + alpha * arms[i, :, :3]
        prev_quat = _slerp_pair(prev_quat, arms[i, :, 3:7], alpha)
        arms[i, :, :3] = prev_pos
        arms[i, :, 3:7] = prev_quat
    return values


class SE3Interpolator:
    """One-period linear/SLERP bimanual target interpolator for ``left(8D) + right(8D)``."""

    def __init__(self, *, duration: float, interpolate_gripper: bool = True) -> None:
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Interpolation duration must be positive and finite")
        self.duration = float(duration)
        self.interpolate_gripper = interpolate_gripper
        self._start: np.ndarray | None = None
        self._target: np.ndarray | None = None
        self._command: np.ndarray | None = None
        self._started_at: float = 0.0
        self._time: float = 0.0

    @property
    def initialized(self) -> bool:
        return self._command is not None

    @property
    def at_target(self) -> bool:
        return self.initialized and (
            self._time - self._started_at >= self.duration or np.array_equal(self._start, self._target)
        )

    @staticmethod
    def _validated(action: np.ndarray) -> np.ndarray:
        value = _validate_bimanual_action(action)
        for arm in value.reshape(2, 8):
            arm[3:7] = _normalize_quaternion(arm[3:7])
            arm[7] = np.clip(arm[7], 0.0, 1.0)
        return value

    def reset(self, action: np.ndarray | None = None, *, now: float = 0.0) -> None:
        if action is None:
            self._start = self._target = self._command = None
            self._started_at = self._time = float(now)
            return
        value = self._validated(action)
        self._start = value.copy()
        self._target = value.copy()
        self._command = value.copy()
        self._started_at = self._time = float(now)

    def set_target(self, action: np.ndarray, *, now: float | None = None) -> None:
        if now is not None:
            if not np.isfinite(now) or now < self._time:
                raise ValueError("Interpolation requires monotonic time")
            if self.initialized:
                self.sample(now)
            else:
                self._time = float(now)
        if not self.initialized:
            self.reset(action, now=self._time)
            return
        target = self._validated(action)
        for offset in (3, 11):
            rot = slice(offset, offset + 4)
            if float(np.dot(self._command[rot], target[rot])) < 0.0:
                target[rot] *= -1.0
        self._start = self._command.copy()
        self._target = target
        self._started_at = self._time

    def sample(self, now: float) -> np.ndarray:
        if not self.initialized:
            raise RuntimeError("Interpolator must be initialized before stepping")
        if not np.isfinite(now) or now < self._time:
            raise ValueError("Interpolation requires monotonic time")
        self._time = float(now)
        alpha = min((self._time - self._started_at) / self.duration, 1.0)
        command = np.empty(16, dtype=np.float64)
        for start in (0, 8):
            command[start : start + 3] = (1.0 - alpha) * self._start[start : start + 3] + alpha * self._target[
                start : start + 3
            ]
            command[start + 3 : start + 7] = slerp(
                self._start[start + 3 : start + 7], self._target[start + 3 : start + 7], alpha
            )
            command[start + 7] = (
                np.clip((1.0 - alpha) * self._start[start + 7] + alpha * self._target[start + 7], 0.0, 1.0)
                if self.interpolate_gripper
                else self._target[start + 7]
            )
        self._command = command
        return command.copy()

    def step(self, dt: float) -> np.ndarray:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Interpolation step dt must be finite and positive")
        return self.sample(self._time + float(dt))
