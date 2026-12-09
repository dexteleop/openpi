"""End-effector transforms for the TeleAvatar V2 robot.

The raw TeleAvatar V2 LeRobot action/state layout is kept unchanged so the
existing rosbag converter can be reused.  This module projects both arms into
a compact end-effector representation:

    state (18D):   [left EE (position 3, rotation-6D 6),
                    right EE (position 3, rotation-6D 6)]
    actions (20D): [left EE (position 3, rotation-6D 6, gripper trigger 1),
                    right EE (position 3, rotation-6D 6, gripper trigger 1)]

The rotation-6D convention matches the UMI deployment code: the first two
*rows* of a rotation matrix are flattened.
As in the joint-space ``TeleavatarInputs``, the state has no gripper entries.
Action gripper effort (Nm) is converted to the normalized trigger used by the
robot API (0=open, 1=closed).
Actions are encoded as waypoints relative to the current end-effector pose;
``TeleavatarEEOutputs`` composes both arms back to absolute poses for deployment.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from openpi_client.ee_geometry import _as_float_array
from openpi_client.ee_geometry import _matrix_to_pose9
from openpi_client.ee_geometry import _matrix_to_rot6d  # noqa: F401
from openpi_client.ee_geometry import _pose7_to_matrix
from openpi_client.ee_geometry import _pose9_to_matrix
from openpi_client.ee_geometry import _rot6d_to_matrix  # noqa: F401

from openpi import transforms
from openpi.models import model as _model
from openpi.policies.teleavatar_v2_policy import _extract_stereo_view
from openpi.policies.teleavatar_v2_policy import _gripper_effort_to_trigger
from openpi.policies.teleavatar_v2_policy import _parse_image

_matrix_to_pose10 = _matrix_to_pose9
_pose10_to_matrix = _pose9_to_matrix

EE_ARM_STATE_DIM = 9
EE_STATE_DIM = 2 * EE_ARM_STATE_DIM
EE_ARM_ACTION_DIM = 10
EE_ACTION_DIM = 2 * EE_ARM_ACTION_DIM
RAW_EE_OFFSET = {"left": 48, "right": 55}
RAW_GRIPPER_POSITION_INDEX = {"left": 7, "right": 15}
# Gripper effort (Nm) in the raw action vector.
RAW_GRIPPER_EFFORT_INDEX = {"left": 39, "right": 47}


def _gripper_position_to_trigger(position: np.ndarray) -> np.ndarray:
    """Convert measured normalized openness (1=open, 0=closed) to trigger (0=open, 1=closed)."""
    position = _as_float_array(position, name="gripper position")
    return 1.0 - np.clip(position, 0.0, 1.0)


@dataclasses.dataclass(frozen=True)
class TeleavatarEEInputs(transforms.DataTransformFn):
    """Map raw TeleAvatar V2 records to an 18D (or legacy 20D) bimanual EE state and 20D EE actions."""

    model_type: _model.ModelType
    rotate_head_camera: bool = False
    include_gripper_state: bool = False

    def __call__(self, data: dict) -> dict:
        left_color = _extract_stereo_view(_parse_image(data["observation/images/left_color"]), "right")
        right_color = _extract_stereo_view(_parse_image(data["observation/images/right_color"]), "left")
        head_color = _extract_stereo_view(
            _parse_image(data["observation/images/head_camera"]), "left", rotate=self.rotate_head_camera
        )

        raw_state = _as_float_array(data["observation/state"], name="observation/state")
        if raw_state.shape[-1] < 62:
            raise ValueError("TeleAvatar V2 EE training requires the 62D state with EE poses")
        state_matrices = {
            arm: _pose7_to_matrix(raw_state[RAW_EE_OFFSET[arm] : RAW_EE_OFFSET[arm] + 7]) for arm in ("left", "right")
        }
        if self.include_gripper_state:
            state_parts = []
            for arm in ("left", "right"):
                pose9 = _matrix_to_pose9(state_matrices[arm])
                grip = _gripper_position_to_trigger(raw_state[RAW_GRIPPER_POSITION_INDEX[arm]])
                state_parts.append(np.concatenate((pose9, np.atleast_1d(grip)), axis=-1))
            state = np.concatenate(state_parts, axis=-1)
        else:
            # Poses only; the raw gripper entries (indices 7/15) are not read.
            state = np.concatenate([_matrix_to_pose9(state_matrices[arm]) for arm in ("left", "right")], axis=-1)

        inputs = {
            "state": state.astype(np.float32),
            "image": {
                "base_0_rgb": head_color,
                "left_wrist_0_rgb": left_color,
                "right_wrist_0_rgb": right_color,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "action" in data:
            raw_action = _as_float_array(data["action"], name="action")
            if raw_action.shape[-1] < 62:
                raise ValueError("TeleAvatar V2 EE training requires the 62D action with EE poses")
            action_parts = []
            for arm in ("left", "right"):
                target_matrix = _pose7_to_matrix(raw_action[..., RAW_EE_OFFSET[arm] : RAW_EE_OFFSET[arm] + 7])
                relative_pose = _matrix_to_pose9(np.linalg.inv(state_matrices[arm]) @ target_matrix)
                # Keep the recorded force labels, including any out-of-range samples.
                trigger = _gripper_effort_to_trigger(raw_action[..., RAW_GRIPPER_EFFORT_INDEX[arm]])
                action_parts.append(np.concatenate((relative_pose, trigger[..., None]), axis=-1))
            inputs["actions"] = np.concatenate(action_parts, axis=-1).astype(np.float32)

        inputs["prompt"] = data.get("prompt", "perform the manipulation task")
        return inputs

    def rtc_action_anchor(self, data: dict) -> np.ndarray:
        """Return the absolute EE frames used to encode the relative actions.

        RTC needs this because the relative pose action is expressed in the observation
        frame. Unlike joint deltas, changing that frame is an SE(3) composition rather than
        an elementwise subtraction.
        """
        raw_state = _as_float_array(data["observation/state"], name="observation/state")
        if raw_state.ndim != 1 or raw_state.shape[-1] < 62:
            raise ValueError("TeleAvatar V2 EE RTC anchoring requires a 62D unbatched state")
        return np.stack(
            [_pose7_to_matrix(raw_state[RAW_EE_OFFSET[arm] : RAW_EE_OFFSET[arm] + 7]) for arm in ("left", "right")],
            axis=0,
        ).astype(np.float32)

    def rtc_reanchor(
        self,
        actions: np.ndarray,
        previous_anchor: np.ndarray,
        current_anchor: np.ndarray,
    ) -> np.ndarray:
        """Move relative EE waypoints from the previous observation frame to the current one."""
        values = _as_float_array(actions, name="RTC previous actions").copy()
        if values.ndim != 2 or values.shape[-1] < EE_ACTION_DIM:
            raise ValueError(f"Expected RTC actions with shape (N, >= {EE_ACTION_DIM}), got {values.shape}")
        previous = _as_float_array(previous_anchor, name="RTC previous anchor")
        current = _as_float_array(current_anchor, name="RTC current anchor")
        if previous.shape != (2, 4, 4) or current.shape != (2, 4, 4):
            raise ValueError(f"Expected two 4x4 RTC anchors, got previous={previous.shape}, current={current.shape}")

        for arm_index, start in enumerate((0, EE_ARM_ACTION_DIM)):
            frame_change = np.linalg.inv(current[arm_index]) @ previous[arm_index]
            relative = _pose9_to_matrix(
                values[:, start : start + 9], name=f"{'right' if start else 'left'} RTC actions"
            )
            values[:, start : start + 9] = _matrix_to_pose9(frame_change @ relative)
            # The wire output clipped these triggers before the client received them.
            values[:, start + 9] = np.clip(values[:, start + 9], 0.0, 1.0)
        return values


@dataclasses.dataclass(frozen=True)
class TeleavatarEEOutputs(transforms.DataTransformFn):
    """Convert relative bimanual 20D waypoints back to absolute EE actions."""

    include_gripper_state: bool = False

    def __call__(self, data: dict) -> dict:
        actions = _as_float_array(data["actions"][..., :EE_ACTION_DIM], name="EE actions").copy()
        single_action = actions.ndim == 1
        if single_action:
            actions = actions[None, ...]
        state = _as_float_array(data["state"], name="state")
        arm_state_dim = EE_ARM_ACTION_DIM if self.include_gripper_state else EE_ARM_STATE_DIM
        min_state_dim = 2 * arm_state_dim
        if state.shape[-1] < min_state_dim:
            raise ValueError(f"Expected at least {min_state_dim} state dimensions, got {state.shape}")

        for state_start, start in ((0, 0), (arm_state_dim, EE_ARM_ACTION_DIM)):
            current_matrix = _pose9_to_matrix(
                state[..., state_start : state_start + 9], name=f"{'right' if start else 'left'} state"
            )
            relative_matrix = _pose9_to_matrix(
                actions[..., start : start + 9], name=f"{'right' if start else 'left'} relative action"
            )
            absolute_matrix = current_matrix[..., None, :, :] @ relative_matrix
            actions[..., start : start + 9] = _matrix_to_pose9(absolute_matrix)
            # Needed: sampled triggers overshoot the 0/1 training targets, and the API accepts only [0, 1].
            actions[..., start + 9] = np.clip(actions[..., start + 9], 0.0, 1.0)
        if single_action:
            actions = actions[0]
        return {"actions": actions}
