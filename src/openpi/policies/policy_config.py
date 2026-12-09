import dataclasses
import logging
import os
import pathlib
from typing import Any, Literal

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.models.pi0 as _pi0
import openpi.models.rtc as _rtc
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
from openpi.training import ee_assets
import openpi.transforms as transforms


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
    rtc_config: _rtc.RTCConfig | None = None,
    max_token_len: int | None = None,
    paligemma_fp8: Literal["off", "mlp", "all"] | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda", "cuda:0").
                      If None and is_pytorch=True, will use "cuda" if available, otherwise "cpu".
        rtc_config: Enables Real-Time Chunking at inference time. JAX models only. See
                      `openpi.models.rtc.RTCConfig`.

    Note:
        The function automatically detects whether the model is PyTorch-based by checking for the
        presence of "model.safensors" in the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    # Check if this is a PyTorch model by looking for model.safetensors
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)

    ee = isinstance(train_config.data, _config.LeRobotTeleavatarV2EEDataConfig)
    assets_dir = checkpoint_dir / "assets"
    saved = None
    if ee:
        contract = train_config.data.contract(train_config.model)
        if (assets_dir / "ee_schema.json").is_file():
            saved = ee_assets.read_manifest(assets_dir, contract)
        else:
            logging.warning(
                "Legacy EE checkpoint at %s has no assets/ee_schema.json; verifying 18D/20D norm_stats only.",
                checkpoint_dir,
            )
    if max_token_len is not None:
        if max_token_len <= 0:
            raise ValueError(f"max_token_len must be positive, got {max_token_len}")
        logging.info(
            "Overriding inference max_token_len: %d -> %d",
            train_config.model.max_token_len,
            max_token_len,
        )
        train_config = dataclasses.replace(
            train_config,
            model=dataclasses.replace(train_config.model, max_token_len=max_token_len),
        )

    data_config = train_config.data.create(
        train_config.assets_dirs, train_config.model, **({"load_stats": False} if ee else {})
    )
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        asset_id = saved["asset_id"] if saved is not None else data_config.asset_id
        if asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        try:
            norm_stats = _checkpoints.load_norm_stats(assets_dir, asset_id)
        except FileNotFoundError:
            if not ee or saved is not None:
                raise
            # Legacy EE checkpoints packaged stats under an unversioned asset subdir.
            candidates = sorted(p.parent for p in assets_dir.rglob("norm_stats.json"))
            if len(candidates) != 1:
                raise
            norm_stats = _checkpoints.load_norm_stats(assets_dir, str(candidates[0].relative_to(assets_dir)))

    metadata = train_config.policy_metadata
    if ee:
        if saved is not None:
            ee_assets.verify_stats(saved, norm_stats)
            metadata = {
                **(metadata or {}),
                **saved,
                "backend": "pytorch" if is_pytorch else "jax",
            }
        else:
            ee_assets.validate_stats(
                norm_stats, quantiles=data_config.use_quantile_norm, state_dim=contract["state_dim"]
            )
            metadata = {
                **(metadata or {}),
                **contract,
                "backend": "pytorch" if is_pytorch else "jax",
                "legacy_checkpoint": True,
            }
    elif (checkpoint_dir / "assets" / "ee_schema.json").exists():
        raise ValueError("EE checkpoint requires a matching EE train config")

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
        fp8_mode = paligemma_fp8 if paligemma_fp8 is not None else os.environ.get("OPENPI_PALIGEMMA_FP8", "off")
        fp8_mode = fp8_mode.strip().lower()
        if fp8_mode in ("1", "true", "yes"):
            fp8_mode = "mlp"
        elif fp8_mode in ("0", "false", "no", ""):
            fp8_mode = "off"
        if fp8_mode != "off":
            if not isinstance(model, _pi0.Pi0):
                raise ValueError(f"paligemma_fp8={fp8_mode!r} is only supported for JAX Pi0/Pi0.5 models")
            model.enable_paligemma_mxfp8(mode=fp8_mode)  # type: ignore[arg-type]
    # Determine the device to use for PyTorch models
    if is_pytorch and pytorch_device is None:
        try:
            import torch

            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=metadata,
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
        rtc_config=rtc_config,
    )
