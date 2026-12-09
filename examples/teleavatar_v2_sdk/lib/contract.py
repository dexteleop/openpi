"""Wire representation after TeleavatarOutputs and before SDK unit conversion."""

import logging
import math

import numpy as np

LOGGER = logging.getLogger(__name__)
CAMERAS = ("head_camera", "left_color", "right_color")


def _wire_fields(control_frequency, *, chassis):
    return {
        "action_space": "joint",
        "action_dim": 19 if chassis else 16,
        "joint_units": "rad",
        "joint_mode": "absolute",
        "gripper_units": "Nm",
        "arm_order": ["left", "right"],
        "cameras": list(CAMERAS),
        "control_frequency": control_frequency,
        "chassis_axes": ["right_m_s", "forward_m_s", "ccw_rad_s"] if chassis else [],
    }


def metadata_for_training_config(train_config, *, control_frequency, chassis_axes=()):
    """Server-side helper. Use the training config that actually loads the checkpoint."""
    from openpi.training.config import LeRobotTeleavatarV2DataConfig

    if not isinstance(train_config.data, LeRobotTeleavatarV2DataConfig) or train_config.data.rotate_head_camera:
        raise ValueError("Expected a TeleAvatar V2 Joint checkpoint with upright head-camera images")
    fields = _wire_fields(control_frequency, chassis=train_config.data.include_chassis_actions)
    if list(chassis_axes) != fields["chassis_axes"]:
        raise ValueError("Verified dataset chassis axes must match the SDK contract")
    prior = train_config.policy_metadata or {}
    fields.update(
        action_horizon=train_config.model.action_horizon,
        rtc_training_max_delay=getattr(train_config.model, "rtc_training_max_delay", 0),
    )
    for key in fields.keys() & prior.keys():
        if fields[key] != prior[key]:
            raise ValueError(f"Training metadata conflict for {key}")
    fields = {**prior, **fields}
    validate_metadata(
        fields,
        publish=True,
        rtc=False,
        control_frequency=control_frequency,
        chassis=train_config.data.include_chassis_actions,
    )
    return fields


def validate_metadata(meta, *, publish, rtc, control_frequency, chassis=False, strict=False):
    fields = _wire_fields(control_frequency, chassis=chassis)
    missing = []
    for key, value in fields.items():
        if key in meta and meta[key] != value:
            raise ValueError(f"Incompatible Joint contract {key}={meta[key]!r}, expected {value!r}")
        if key not in meta:
            if strict and publish:
                raise ValueError(f"Missing Joint contract {key}")
            missing.append(key)
    if missing and publish:
        LOGGER.warning(
            "Policy server metadata omits legacy Joint contract fields %s; relying on per-chunk shape/finite checks",
            missing,
        )
    if "action_horizon" in meta:
        if type(meta.get("action_horizon")) is not int or meta["action_horizon"] < 1:
            raise ValueError("Invalid action_horizon")
    elif strict and (publish or rtc):
        raise ValueError("Invalid action_horizon")
    if rtc and meta.get("rtc_enabled") is not True:
        raise ValueError("Server lacks RTC support")
    if rtc and (type(meta.get("rtc_training_max_delay", 0)) is not int or meta.get("rtc_training_max_delay", 0) < 0):
        raise ValueError("Invalid RTC training delay")
    if rtc:
        mode = meta.get("rtc_mode")
        maximum = meta.get("rtc_training_max_delay")
        backend = meta.get("backend")
        if mode not in ("GUIDED", "TRAINED"):
            raise ValueError("Invalid RTC mode/backend")
        if backend is not None and backend != "jax":
            raise ValueError("Invalid RTC mode/backend")
        if strict and backend != "jax":
            raise ValueError("Invalid RTC mode/backend")
        if mode == "TRAINED" and "action_horizon" in meta and (
            not maximum or maximum >= meta.get("action_horizon", 0)
        ):
            raise ValueError("Missing or invalid trained RTC delay bound")
        if strict and mode == "TRAINED" and not maximum:
            raise ValueError("Missing or invalid trained RTC delay bound")
    if not math.isfinite(control_frequency) or control_frequency <= 0:
        raise ValueError("Invalid policy frequency")


def validate_chunk(actions, *, chassis=False, horizon=None):
    arr = np.asarray(actions)
    dim = 19 if chassis else 16
    if arr.dtype.kind not in "fiu" or arr.ndim != 2 or arr.shape[1] != dim or not len(arr):
        raise ValueError(f"Expected nonempty numeric (N,{dim}), got {arr.shape} {arr.dtype}")
    with np.errstate(over="ignore"):
        arr = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(arr).all() or (horizon is not None and not 1 <= horizon <= len(arr)):
        raise ValueError("Nonfinite action or invalid execution horizon")
    return arr
