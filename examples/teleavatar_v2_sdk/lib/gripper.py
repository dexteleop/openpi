import math


def gripper_effort_to_trigger(effort: float) -> float:
    if not math.isfinite(effort):
        raise ValueError("Nonfinite gripper effort")
    return max(0.0, min(1.0, 0.10 * (1.0 - effort / 2.0) if effort > 0 else 0.10 - effort * 0.90 / 1.6))


def gripper_trigger_to_effort(trigger: float) -> float:
    if not math.isfinite(trigger):
        raise ValueError("Nonfinite gripper trigger")
    t = min(1.0, max(0.0, trigger))
    return 2.0 * (1.0 - t / 0.10) if t < 0.10 else -1.6 * (t - 0.10) / 0.90
