"""Dataset zero poses and the shared cubic SE(3) zeroing trajectory."""

import numpy as np
from openpi_client.ee_geometry import slerp

from examples.teleavatar_v2_ee.cartesian_safety import CartesianGuard
from examples.teleavatar_v2_ee.cartesian_safety import CartesianLimits

PERIOD = 0.02
# Leave 15% headroom below CartesianLimits during planning so normal ROS2 timer jitter
# (e.g. a 19.5 ms callback after a slightly late tick) does not exceed velocity limits.
_PLAN_LIMIT_FACTOR = 0.85
ZERO_POSES = np.array(
    [
        [0.234892075346119, -0.012588418568609, -0.324043021852943, -(2**-0.5), 0, 0, 2**-0.5],
        [0.179305963089754, -0.044530757185709, -0.326983165001047, 2**-0.5, 0, 0, 2**-0.5],
    ]
)


def _default_zero_limits() -> CartesianLimits:
    """Use conservative zeroing speeds so physical arms can track from arbitrary start poses."""
    return CartesianLimits(
        max_step=0.01,
        max_angle_step=0.03,
        max_speed=0.15,
        max_angular_speed=0.4,
    )


def plan(
    start: np.ndarray,
    end: np.ndarray,
    guard: CartesianGuard,
    timeout: float,
    hold_time: float = 0.0,
    *,
    period: float = PERIOD,
    writer_tick: float | None = None,
    interpolate: bool = True,
) -> list[np.ndarray]:
    """Cubic ease-in/out has peak slope 1.5 and peak absolute second derivative 6."""
    if not (0 < period < np.inf and 0 < timeout < np.inf and 0 <= hold_time < np.inf):
        raise ValueError("Invalid zeroing period, timeout or hold time")
    limits = guard.limits
    start, end = guard.pose(start), guard.pose(end)
    delta = guard.displacement(start, end)
    linear, angular = np.max(np.linalg.norm(delta, axis=-1), axis=0)
    terms = [
        period,
        1.5 * linear / (limits.max_speed * _PLAN_LIMIT_FACTOR),
        1.5 * angular / (limits.max_angular_speed * _PLAN_LIMIT_FACTOR),
        1.5 * period * linear / (limits.max_step * _PLAN_LIMIT_FACTOR),
        1.5 * period * angular / (limits.max_angle_step * _PLAN_LIMIT_FACTOR),
    ]
    if writer_tick is not None and not 0 < writer_tick <= period:
        raise ValueError("Invalid native writer tick")
    for travel, cap in ((linear, limits.max_acceleration), (angular, limits.max_angular_acceleration)):
        if cap is None:
            continue
        terms.append(np.sqrt(6 * travel / (cap * _PLAN_LIMIT_FACTOR)))
        if writer_tick is not None:
            # Any waypoint may start from rest or end in a hold. The native
            # check allows cap * tick of velocity change over a single tick.
            # Direct waypoints can move their full distance in that tick.
            travel_dt = period if interpolate else writer_tick
            max_waypoint = 0.95 * cap * writer_tick * travel_dt
            terms.append(1.5 * travel * period / max_waypoint)
    duration = max(terms)
    steps = int(np.ceil(duration / period))
    # Feedback callbacks can fall just before a timer tick. Reserve the tick
    # that observes both streams crossing the end of the requested hold.
    hold_steps = int(np.ceil(hold_time / period)) + int(hold_time > 0)
    if (steps + hold_steps) * period >= timeout:
        raise ValueError("Zero trajectory plus hold exceeds motion timeout")
    path = []
    for index in range(steps + 1):
        u = index / steps
        fraction = u * u * (3 - 2 * u)
        action = start + fraction * (end - start)
        for offset in (3, 11):
            rot = slice(offset, offset + 4)
            action[rot] = slerp(start[rot], end[rot], fraction)
        path.append(action)
    guard.preflight(path, start, period)
    return path
