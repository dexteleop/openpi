"""TeleAvatar V2 end-effector wire and training schema."""

from __future__ import annotations

from collections.abc import Mapping
import logging
import math
from typing import Any

CAMERA_VIEWS = {
    "head_camera": "head_left_eye",
    "left_color": "left_wrist_right_eye",
    "right_color": "right_wrist_left_eye",
}

EE_FIELDS = {
    "schema_version": "teleavatar_v2_ee_v2",
    "robot_type": "teleavatar_v2",
    "action_space": "bimanual_end_effector",
    "state_dim": 18,
    "action_dim": 20,
    "state_representation": "bimanual_absolute_xyz_rot6d_rows",
    "action_representation": "observation_relative_se3_xyz_rot6d_rows_trigger",
    "wire_action_representation": "absolute_xyz_rot6d_rows_trigger",
    "cameras": list(CAMERA_VIEWS),
    "camera_views": CAMERA_VIEWS,
    "image_format": "rgb_uint8_letterbox_224",
    "pose_frame": "per_arm_shoulder",
    "position_unit": "metre",
}


def validate_model_fields(metadata: Mapping[str, Any]) -> None:
    for key in ("paligemma_variant", "action_expert_variant"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"Missing EE {key}")
    if type(metadata.get("prompt_from_task")) is not bool:
        raise ValueError("Invalid EE prompt_from_task")
    if metadata.get("model_type") not in ("pi0", "pi05"):
        raise ValueError("Unsupported EE model_type")


def validate_metadata(
    metadata: Mapping[str, Any],
    *,
    publish: bool = False,
    control_frequency: float = 45.0,
    rtc: bool = False,
    delay: int | None = None,
    allow_legacy_20d_state: bool = False,
) -> None:
    core_expected = {
        "action_space": EE_FIELDS["action_space"],
        "action_dim": EE_FIELDS["action_dim"],
        "state_dim": 20 if allow_legacy_20d_state else EE_FIELDS["state_dim"],
        "cameras": EE_FIELDS["cameras"],
    }
    extended_expected = {
        **{k: v for k, v in EE_FIELDS.items() if k not in core_expected},
        "state_representation": (
            "bimanual_absolute_xyz_rot6d_rows_trigger" if allow_legacy_20d_state else EE_FIELDS["state_representation"]
        ),
        "discrete_state_input": bool(allow_legacy_20d_state),
        "control_frequency": control_frequency,
        "rotate_head_camera": False,
    }
    for key, wanted in core_expected.items():
        if key not in metadata and not publish:
            logging.warning("EE metadata missing %s", key)
        elif metadata.get(key) != wanted:
            raise ValueError(f"EE metadata mismatch for {key}: expected {wanted!r}, got {metadata.get(key)!r}")
    for key, wanted in extended_expected.items():
        if key not in metadata:
            logging.warning("EE metadata missing %s", key)
        elif metadata.get(key) != wanted:
            raise ValueError(f"EE metadata mismatch for {key}: expected {wanted!r}, got {metadata.get(key)!r}")
    if not publish:
        return
    legacy = bool(metadata.get("legacy_checkpoint"))
    if any(k in metadata for k in ("paligemma_variant", "action_expert_variant", "prompt_from_task", "model_type")):
        validate_model_fields(metadata)
    horizon, maximum = metadata.get("action_horizon"), metadata.get("rtc_training_max_delay")
    if horizon is not None or maximum is not None:
        if type(horizon) is not int or type(maximum) is not int or not 0 <= maximum < horizon:
            raise ValueError("Invalid action_horizon or rtc_training_max_delay")
    if "stats_sha256" in metadata:
        digest = metadata["stats_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid checkpoint stats_sha256")
    elif not legacy:
        logging.warning("EE metadata missing stats_sha256; serving an unverified or legacy checkpoint")
    if "backend" in metadata and metadata["backend"] not in ("jax", "pytorch"):
        raise ValueError("Invalid EE backend")
    if not math.isfinite(control_frequency):
        raise ValueError("Invalid control frequency")
    if "model_action_dim" in metadata and metadata["model_action_dim"] != 32:
        raise ValueError("Unsupported EE model layout")
    if "quantile_norm" in metadata and "model_type" in metadata:
        if metadata["quantile_norm"] is not (metadata["model_type"] == "pi05"):
            raise ValueError("Inconsistent EE normalization mode")
    if rtc:
        if (
            metadata.get("backend", "jax") != "jax"
            or not metadata.get("rtc_enabled")
            or metadata.get("rtc_mode") not in ("GUIDED", "TRAINED")
        ):
            raise ValueError("EE RTC requires an RTC-enabled JAX server")
        if metadata["rtc_mode"] == "TRAINED" and not maximum:
            raise ValueError("TRAINED requires an RTC-trained checkpoint")
        if maximum and delay is not None and delay > maximum:
            raise ValueError(f"RTC delay {delay} exceeds rtc_training_max_delay={maximum}")
