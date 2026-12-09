"""TeleAvatar EE geometry. Quaternion order is xyzw and rot6d stores matrix rows."""

from __future__ import annotations

import numpy as np


def _as_float_array(value: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _pose7_to_matrix(pose: np.ndarray) -> np.ndarray:
    """Convert ``[x, y, z, qx, qy, qz, qw]`` to homogeneous matrices."""
    pose = _as_float_array(pose, name="pose")
    if not pose.ndim or pose.shape[-1] != 7:
        raise ValueError(f"Expected pose[..., 7], got {pose.shape}")
    quaternion = np.asarray(pose[..., 3:7], dtype=np.float64)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("Pose contains a zero-length quaternion")
    quaternion = quaternion / norm
    x, y, z, w = np.moveaxis(quaternion, -1, 0)
    matrix = np.zeros((*pose.shape[:-1], 4, 4), dtype=np.float32)
    # Quaternion convention is xyzw, matching ROS geometry_msgs.
    matrix[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrix[..., 0, 1] = 2.0 * (x * y - z * w)
    matrix[..., 0, 2] = 2.0 * (x * z + y * w)
    matrix[..., 1, 0] = 2.0 * (x * y + z * w)
    matrix[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrix[..., 1, 2] = 2.0 * (y * z - x * w)
    matrix[..., 2, 0] = 2.0 * (x * z - y * w)
    matrix[..., 2, 1] = 2.0 * (y * z + x * w)
    matrix[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    matrix[..., :3, 3] = pose[..., :3]
    matrix[..., 3, 3] = 1.0
    return matrix


def _matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """Flatten the first two rotation-matrix rows, matching UMI's format."""
    return np.asarray(matrix[..., :2, :], dtype=np.float32).reshape((*matrix.shape[:-2], 6))


def _unit_row(row: np.ndarray, label: str, scale: float | np.ndarray = 1.0) -> np.ndarray:
    norm = np.linalg.norm(row, axis=-1, keepdims=True)
    bad = (~np.isfinite(norm) | (norm < 1e-7 * scale))[..., 0]
    if np.any(bad):
        raise ValueError(f"Degenerate rot6d {label}: indices={np.argwhere(bad).tolist()}, norms={norm[..., 0][bad]}")
    return row / norm


def _rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Recover an orthonormal rotation matrix from the UMI row-wise 6D form."""
    rot6d = np.asarray(rot6d, dtype=np.float64)
    if not np.all(np.isfinite(rot6d)):
        raise ValueError("Non-finite rotation-6D")
    if not rot6d.ndim or rot6d.shape[-1] != 6:
        raise ValueError(f"Expected rotation-6D[..., 6], got {rot6d.shape}")
    row_1 = rot6d[..., :3]
    row_2 = rot6d[..., 3:]
    row_1 = _unit_row(row_1, "first row")
    residual = row_2 - np.sum(row_1 * row_2, axis=-1, keepdims=True) * row_1
    row_2 = _unit_row(residual, "second row residual", np.maximum(1, np.linalg.norm(row_2, axis=-1, keepdims=True)))
    row_3 = np.cross(row_1, row_2, axis=-1)
    return np.stack((row_1, row_2, row_3), axis=-2).astype(np.float32)


def _matrix_to_pose9(matrix: np.ndarray) -> np.ndarray:
    pose = np.zeros((*matrix.shape[:-2], 9), dtype=np.float32)
    pose[..., :3] = matrix[..., :3, 3]
    pose[..., 3:] = _matrix_to_rot6d(matrix[..., :3, :3])
    return pose


def _pose9_to_matrix(pose: np.ndarray, *, name="pose9") -> np.ndarray:
    pose = _as_float_array(pose, name="pose9")
    if not pose.ndim or pose.shape[-1] != 9:
        raise ValueError(f"Expected pose9[..., 9], got {pose.shape}")
    matrix = np.zeros((*pose.shape[:-1], 4, 4), dtype=np.float32)
    try:
        matrix[..., :3, :3] = _rot6d_to_matrix(pose[..., 3:])
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    matrix[..., :3, 3] = pose[..., :3]
    matrix[..., 3, 3] = 1.0
    return matrix


def _matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3, 3)`` rotation matrices to ``(..., 4)`` xyzw quaternions."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim < 2 or m.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrix shape (..., 3, 3), got {m.shape}")

    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    trace = m00 + m11 + m22

    with np.errstate(divide="ignore", invalid="ignore"):
        s0 = 2.0 * np.sqrt(np.maximum(trace + 1.0, 0.0))
        q0 = np.stack([(m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0, 0.25 * s0], axis=-1)

        s1 = 2.0 * np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 0.0))
        q1 = np.stack([0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1, (m21 - m12) / s1], axis=-1)

        s2 = 2.0 * np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 0.0))
        q2 = np.stack([(m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2, (m02 - m20) / s2], axis=-1)

        s3 = 2.0 * np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 0.0))
        q3 = np.stack([(m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3, (m10 - m01) / s3], axis=-1)

    q = np.where((m11 >= m22)[..., None], q2, q3)
    q = np.where(((m00 >= m11) & (m00 >= m22))[..., None], q1, q)
    q = np.where((trace > 0.0)[..., None], q0, q)

    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm)) or np.any(norm < 1e-7):
        raise ValueError("Rotation matrix produced a degenerate quaternion")
    return (q / norm).astype(np.float32)


def _rot6d_to_quaternion(rot6d: np.ndarray) -> np.ndarray:
    return _matrix_to_quaternion(_rot6d_to_matrix(rot6d))


def _to_quaternion_action_chunk(actions: np.ndarray) -> np.ndarray:
    """Change rotation representation without composing poses again.

    TeleavatarEEOutputs on the policy server already returns absolute EE poses,
    even when the model's action_representation metadata describes relative EE.
    The SDK interface handles the normalized gripper entries.
    """
    values = np.asarray(actions, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 20 or len(values) == 0:
        raise ValueError(f"Expected nonempty action chunk with shape (N, 20), got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Action chunk contains non-finite values")

    quaternion_actions = np.empty((len(values), 16), dtype=np.float32)
    for source_start, target_start in ((0, 0), (10, 8)):
        quaternion_actions[:, target_start : target_start + 3] = values[:, source_start : source_start + 3]
        quaternions = _rot6d_to_quaternion(values[:, source_start + 3 : source_start + 9])
        if len(quaternions) > 1:
            flips = np.cumprod(np.where(np.sum(quaternions[:-1] * quaternions[1:], axis=-1) < 0.0, -1.0, 1.0))
            quaternions[1:] *= flips[:, None]
        quaternion_actions[:, target_start + 3 : target_start + 7] = quaternions
        quaternion_actions[:, target_start + 7] = values[:, source_start + 9]
    return quaternion_actions


def _to_quaternion_action(action: np.ndarray) -> np.ndarray:
    """Convert one absolute 20D EE action to the 16D xyzw SDK-interface format."""
    values = np.asarray(action, dtype=np.float32)
    if values.shape != (20,):
        raise ValueError(f"Expected one action with shape (20,), got {values.shape}")
    return _to_quaternion_action_chunk(values[None, ...])[0]


def _normalize_quaternion(value: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    if quaternion.ndim == 0 or quaternion.shape[-1] != 4 or not np.all(np.isfinite(quaternion)):
        raise ValueError(f"Expected finite quaternion(s) with shape (..., 4), got {quaternion.shape}")
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm)) or np.any(norm < 1e-8):
        raise ValueError("Quaternion has near-zero norm")
    return quaternion / norm


def _quaternion_conjugate(value: np.ndarray) -> np.ndarray:
    quaternion = _normalize_quaternion(value)
    out = quaternion.copy()
    out[..., :3] *= -1.0
    return out


def _quaternion_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    q1 = _normalize_quaternion(first)
    q2 = _normalize_quaternion(second)
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return _normalize_quaternion(
        np.stack(
            (
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ),
            axis=-1,
        )
    )


def _rotvec_to_quaternion(rotvec: np.ndarray) -> np.ndarray:
    value = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(value, axis=-1, keepdims=True)
    small = angle < 1e-8
    safe_angle = np.where(small, 1.0, angle)
    half_angle = 0.5 * angle
    xyz = np.where(small, 0.5 * value, value * (np.sin(half_angle) / safe_angle))
    w = np.where(small, 1.0, np.cos(half_angle))
    return _normalize_quaternion(np.concatenate((xyz, w), axis=-1))


def _quaternion_to_rot6d(quaternion: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4)`` xyzw quaternion(s) directly to row-wise rot6d."""
    q = _normalize_quaternion(quaternion)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ),
        axis=-1,
    ).astype(np.float32)


def _quaternion_to_rotvec(value: np.ndarray) -> np.ndarray:
    """Return the shortest-path rotation vector(s) represented by ``value``."""
    quaternion = _normalize_quaternion(value)
    sign = np.where(quaternion[..., 3:4] < 0.0, -1.0, 1.0)
    quaternion = quaternion * sign
    xyz = quaternion[..., :3]
    sine_half = np.linalg.norm(xyz, axis=-1)
    safe_sine = np.where(sine_half < 1e-8, 1.0, sine_half)
    scale = np.where(sine_half < 1e-8, 2.0, 2.0 * np.arctan2(sine_half, quaternion[..., 3]) / safe_sine)
    return xyz * scale[..., None]


def rotation_delta(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Shortest rotation vector in the parent frame (xyzw quaternions)."""
    return _quaternion_to_rotvec(_quaternion_multiply(end, _quaternion_conjugate(start)))


def slerp(start: np.ndarray, end: np.ndarray, fraction: float | np.ndarray) -> np.ndarray:
    scale = np.asarray(fraction, dtype=np.float64)
    delta = rotation_delta(start, end)
    return _quaternion_multiply(_rotvec_to_quaternion(scale[..., None] * delta), start)


def blend_ee_actions(previous: np.ndarray, current: np.ndarray, weight: float | np.ndarray) -> np.ndarray:
    """RTC cross-fade of absolute xyz, row-wise rot6d and trigger for both arms.

    Supports both single actions ``(20,)`` with scalar ``weight`` and batched
    chunks ``(B, 20)`` with per-step ``(B,)`` weights.
    """
    prev_arr = np.asarray(previous, dtype=np.float32)
    cur_arr = np.asarray(current, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float64)
    w_elem = w[..., None]
    result = ((1.0 - w_elem) * prev_arr + w_elem * cur_arr).astype(prev_arr.dtype, copy=False)
    prev_rot = np.stack((prev_arr[..., 3:9], prev_arr[..., 13:19]), axis=-2)
    cur_rot = np.stack((cur_arr[..., 3:9], cur_arr[..., 13:19]), axis=-2)
    w_arm = w if w.ndim == 0 else w[..., None]
    blended_rot = _quaternion_to_rot6d(slerp(_rot6d_to_quaternion(prev_rot), _rot6d_to_quaternion(cur_rot), w_arm))
    result[..., 3:9] = blended_rot[..., 0, :]
    result[..., 13:19] = blended_rot[..., 1, :]
    return result


blend_ee_actions.supports_batch = True
