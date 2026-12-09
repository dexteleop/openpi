"""Blackwell native MXFP8 (float8_e4m3fn + float8_e8m0fnu, block_size=32) PTQ helpers for JAX >= 0.8."""

from __future__ import annotations

import jax
import jax.numpy as jnp

MXFP8_BLOCK_SIZE = 32
_FP8_MAX = 448.0


def supports_mxfp8() -> bool:
    """Return True if the installed JAX version exposes `jax.nn.scaled_matmul` and E8M0."""
    return hasattr(jax.nn, "scaled_matmul") and hasattr(jnp, "float8_e8m0fnu")


def _quantize_last_dim_mxfp8(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Quantize the last dimension of `x` (`[..., K]`, K % 32 == 0) into MXFP8."""
    *lead, k = x.shape
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 requires contracting dim divisible by {MXFP8_BLOCK_SIZE}, got {k}")
    xb = x.reshape(*lead, k // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE).astype(jnp.float32)
    amax = jnp.max(jnp.abs(xb), axis=-1)
    # Power-of-two E8M0 scale so that amax / scale <= 448.0; clip exponent to avoid E8M0 NaN (0xFF).
    exp = jnp.clip(jnp.ceil(jnp.log2(jnp.maximum(amax, 1e-30) / _FP8_MAX)), -127.0, 127.0)
    scale_e8m0 = jnp.exp2(exp).astype(jnp.float8_e8m0fnu)
    inv_scale = jnp.reciprocal(jnp.maximum(scale_e8m0.astype(jnp.float32), 1e-30))
    q = (xb * inv_scale[..., None]).reshape(*lead, k).astype(jnp.float8_e4m3fn)
    return q, scale_e8m0


def quantize_mxfp8_activation(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Dynamically quantize activation `x` of shape `[B, M, K]` into MXFP8."""
    return _quantize_last_dim_mxfp8(x)


@jax.jit
def _quantize_single_kn(w_kn: jax.Array) -> tuple[jax.Array, jax.Array]:
    w_nk = jnp.swapaxes(w_kn, -1, -2)
    return _quantize_last_dim_mxfp8(w_nk)


def quantize_mxfp8_weight_kn(w_kn: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Pre-quantize weight `w_kn` of shape `[L, ..., K, N]` into TN-layout MXFP8 (`[L, ..., N, K]`).

    Quantizes layer-by-layer along axis 0 to avoid multi-GB peak scratch VRAM on 16 GB GPUs.
    """
    if w_kn.ndim <= 2:
        return _quantize_single_kn(w_kn)
    qs, ss = [], []
    for i in range(w_kn.shape[0]):
        q_i, s_i = _quantize_single_kn(w_kn[i])
        qs.append(q_i)
        ss.append(s_i)
    return jnp.stack(qs, axis=0), jnp.stack(ss, axis=0)


def mxfp8_linear(
    x_q: jax.Array,
    x_s: jax.Array,
    w_q_nk: jax.Array,
    w_s_nk: jax.Array,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Compute `x @ w` using Blackwell MXFP8 `jax.nn.scaled_matmul`.

    Args:
        x_q: Quantized activation `[B, M, K]` (`float8_e4m3fn`).
        x_s: Activation scales `[B, M, K // 32]` (`float8_e8m0fnu`).
        w_q_nk: Quantized weight `[N, K]` (`float8_e4m3fn`).
        w_s_nk: Weight scales `[N, K // 32]` (`float8_e8m0fnu`).
    """
    b = x_q.shape[0]
    w_q_b = jnp.broadcast_to(w_q_nk[None, :, :], (b, *w_q_nk.shape))
    w_s_b = jnp.broadcast_to(w_s_nk[None, :, :], (b, *w_s_nk.shape))
    return jax.nn.scaled_matmul(x_q, w_q_b, x_s, w_s_b, preferred_element_type=out_dtype)
