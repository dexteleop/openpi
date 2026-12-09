"""Acceptance checks for two TCP waypoints. Position units are metres, angles radians."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import logging

import numpy as np
from openpi_client.ee_geometry import _normalize_quaternion
from openpi_client.ee_geometry import _pose7_to_matrix
from openpi_client.ee_geometry import rotation_delta


@dataclasses.dataclass(frozen=True)
class CartesianLimits:
    # Per-arm command coordinates. When `right_to_left_pose` is set, the separation
    # check transforms the right TCP into the left frame; when None, separation is skipped.
    workspace_min: tuple[float, float, float] = (-0.8, -0.8, -0.9)
    workspace_max: tuple[float, float, float] = (0.8, 0.8, 0.8)
    right_to_left_pose: tuple[float, float, float, float, float, float, float] | None = None
    min_separation: float = 0.08
    separation_margin: float = 0.0  # Additional combined TCP position uncertainty, metres.
    max_step: float = 0.15
    max_angle_step: float = 1.0
    max_speed: float = 4.5
    max_angular_speed: float = 12.0
    max_acceleration: float | None = None
    max_angular_acceleration: float | None = None
    max_tracking_distance: float = 0.25
    max_tracking_angle: float = 1.2
    trigger_min: float = 0.0
    trigger_max: float = 1.0


class CartesianGuard:
    """Keep independent histories for accepted waypoints and actual transmissions."""

    def __init__(self, limits: CartesianLimits):
        self.limits = limits
        if limits.right_to_left_pose is None:
            self.right_to_left = None
            logging.info("CartesianGuard: --limits.right-to-left-pose not set; skipping dual-arm separation check")
        else:
            if np.shape(limits.right_to_left_pose) != (7,):
                raise ValueError("right_to_left_pose requires xyz xyzw")
            self.right_to_left = _pose7_to_matrix(np.asarray(limits.right_to_left_pose))
        self.low, self.high = np.asarray(limits.workspace_min), np.asarray(limits.workspace_max)
        if not (
            self.low.shape == self.high.shape == (3,)
            and np.all(np.isfinite([self.low, self.high]))
            and np.all(self.low < self.high)
        ):
            raise ValueError("Invalid Cartesian workspace")
        for name, value in vars(limits).items():
            if not name.startswith(("max_", "min_")):
                continue
            if value is None and name in ("max_acceleration", "max_angular_acceleration"):
                continue
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid Cartesian limit {name}")
        if not 0 <= limits.trigger_min <= limits.trigger_max <= 1:
            raise ValueError("Invalid trigger range")
        if not np.isfinite(limits.separation_margin) or limits.separation_margin < 0:
            raise ValueError("Invalid TCP separation margin")
        self.previous_dt = None
        self.previous = None
        self.velocity = np.zeros((2, 2, 3))

    def _validate_poses(self, action: np.ndarray) -> np.ndarray:
        value = np.array(action, dtype=np.float64, copy=True)
        if value.ndim not in (1, 2) or value.shape[-1] != 16 or not np.all(np.isfinite(value)):
            raise ValueError("Expected finite bimanual xyz/xyzw/trigger")
        arms = value.reshape(*value.shape[:-1], 2, 8)
        if np.any((arms[..., :3] < self.low) | (arms[..., :3] > self.high)):
            raise ValueError("TCP outside workspace")
        if np.any((arms[..., 7] < self.limits.trigger_min) | (arms[..., 7] > self.limits.trigger_max)):
            raise ValueError("Gripper trigger outside configured range")
        arms[..., 3:7] = _normalize_quaternion(arms[..., 3:7])
        return value

    def pose(self, action: np.ndarray) -> np.ndarray:
        value = self._validate_poses(action)
        if value.ndim != 1:
            raise ValueError("Expected finite bimanual xyz/xyzw/trigger")
        return value

    def _check_clearance(
        self, left_start: np.ndarray, left_end: np.ndarray, right_start: np.ndarray, right_end: np.ndarray
    ) -> None:
        if self.right_to_left is None:
            return
        # Minimize |r + s*u - t*v| over the unit square. Its minimum is
        # either on one of the four edges or at the closest points of the two lines.
        rotation = self.right_to_left[:3, :3]
        r = left_start - (rotation @ right_start + self.right_to_left[:3, 3])
        u = left_end - left_start
        v = rotation @ (right_end - right_start)
        minimum = (self.limits.min_separation + self.limits.separation_margin) ** 2

        def edge_distance(origin: np.ndarray, direction: np.ndarray) -> float:
            length2 = float(direction @ direction)
            fraction = float(np.clip(-(origin @ direction) / length2, 0.0, 1.0)) if length2 else 0.0
            residual = origin + fraction * direction
            return float(residual @ residual)

        if min(edge_distance(r, u), edge_distance(r - v, u), edge_distance(r, -v), edge_distance(r + u, -v)) < minimum:
            raise ValueError("TCP path violates minimum arm separation")
        normal = np.cross(u, v)
        det = float(normal @ normal)
        if det:
            s = float(np.cross(v, r) @ normal / det)
            t = float(np.cross(u, r) @ normal / det)
            if 0 < s < 1 and 0 < t < 1 and (r @ normal) ** 2 < minimum * det:
                raise ValueError("TCP path violates minimum arm separation")

    @staticmethod
    def displacement(start: np.ndarray, target: np.ndarray) -> np.ndarray:
        starts = start.reshape(*start.shape[:-1], 2, 8)
        ends = target.reshape(*target.shape[:-1], 2, 8)
        rotations = rotation_delta(starts[..., 3:7], ends[..., 3:7])
        return np.stack([ends[..., :3] - starts[..., :3], rotations], axis=-2)

    def tracking(self, measured: np.ndarray, target: np.ndarray) -> np.ndarray:
        measured, target = self.pose(measured), self.pose(target)
        self._check_clearance(measured[:3], target[:3], measured[8:11], target[8:11])
        errors = np.linalg.norm(self.displacement(measured, target), axis=-1)
        if np.any(errors > [self.limits.max_tracking_distance, self.limits.max_tracking_angle]):
            raise ValueError("Target exceeds measured TCP tracking tolerance")
        return target

    def accept(self, target: np.ndarray, measured: np.ndarray, dt: float) -> np.ndarray:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Cartesian command interval must be finite and positive")
        target = self.tracking(measured, target)
        start = self.previous if self.previous is not None else self.pose(measured)
        if self.previous is not None and not np.array_equal(start, measured):
            self._check_clearance(start[:3], target[:3], start[8:11], target[8:11])
        displacement = self.displacement(start, target)
        velocity = displacement / dt
        limits = self.limits
        checks = [
            ("step", displacement, [limits.max_step, limits.max_angle_step]),
            ("velocity", velocity, [limits.max_speed, limits.max_angular_speed]),
        ]
        if limits.max_acceleration is not None or limits.max_angular_acceleration is not None:
            interval = (dt + (self.previous_dt or dt)) / 2
            acceleration = (velocity - self.velocity) / interval
            max_acc = [
                limits.max_acceleration if limits.max_acceleration is not None else float("inf"),
                limits.max_angular_acceleration if limits.max_angular_acceleration is not None else float("inf"),
            ]
            checks.append(("acceleration", acceleration, max_acc))
        for name, vector, maximum in checks:
            if np.any(np.linalg.norm(vector, axis=-1) > maximum):
                raise ValueError(f"Cartesian {name} limit exceeded")
        self.previous, self.velocity, self.previous_dt = target, velocity, dt
        return target

    def preflight(
        self, actions: Sequence[np.ndarray] | np.ndarray, measured: np.ndarray, period: float, *, elapsed: float = 0.0
    ) -> None:
        del elapsed
        if not np.isfinite(period) or period <= 0:
            raise ValueError("Cartesian command interval must be finite and positive")
        batch = np.asarray(actions, dtype=np.float64)
        if batch.ndim == 1 and len(batch) == 0:
            return
        if batch.ndim != 2:
            raise ValueError("Expected finite bimanual xyz/xyzw/trigger")
        if len(batch) == 0:
            return
        targets = self._validate_poses(batch)
        measured = self.pose(measured)
        self._check_clearance(measured[:3], targets[0, :3], measured[8:11], targets[0, 8:11])
        tracking0 = np.linalg.norm(self.displacement(measured, targets[0]), axis=-1)
        if np.any(tracking0 > [self.limits.max_tracking_distance, self.limits.max_tracking_angle]):
            raise ValueError("Target exceeds measured TCP tracking tolerance")

        start0 = self.previous if self.previous is not None else measured
        if self.previous is not None and not np.array_equal(start0, measured):
            self._check_clearance(start0[:3], targets[0, :3], start0[8:11], targets[0, 8:11])
        if self.right_to_left is not None:
            for index in range(1, len(targets)):
                prev, cur = targets[index - 1], targets[index]
                self._check_clearance(prev[:3], cur[:3], prev[8:11], cur[8:11])

        starts = np.vstack((start0[None, :], targets[:-1]))
        displacements = self.displacement(starts, targets)
        velocities = displacements / period
        limits = self.limits
        if len(targets) > 1:
            tracking_rest = np.linalg.norm(displacements[1:], axis=-1)
            if np.any(tracking_rest > [limits.max_tracking_distance, limits.max_tracking_angle]):
                raise ValueError("Target exceeds measured TCP tracking tolerance")
        if np.any(np.linalg.norm(displacements, axis=-1) > [limits.max_step, limits.max_angle_step]):
            raise ValueError("Cartesian step limit exceeded")
        if np.any(np.linalg.norm(velocities, axis=-1) > [limits.max_speed, limits.max_angular_speed]):
            raise ValueError("Cartesian velocity limit exceeded")
        if limits.max_acceleration is not None or limits.max_angular_acceleration is not None:
            prev_vel = np.concatenate((self.velocity[None, ...], velocities[:-1]), axis=0)
            intervals = np.full(len(targets), period, dtype=np.float64)
            intervals[0] = (period + (self.previous_dt or period)) / 2
            accelerations = (velocities - prev_vel) / intervals[:, None, None, None]
            max_acc = [
                limits.max_acceleration if limits.max_acceleration is not None else float("inf"),
                limits.max_angular_acceleration if limits.max_angular_acceleration is not None else float("inf"),
            ]
            if np.any(np.linalg.norm(accelerations, axis=-1) > max_acc):
                raise ValueError("Cartesian acceleration limit exceeded")
