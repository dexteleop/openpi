import logging
from typing import Literal

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import mxfp8 as _mxfp8
from openpi.models import pi0_config
from openpi.models import rtc as _rtc
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


def posemb_sincos_nd(pos: at.Real[at.Array, "*b"], embedding_dim: int, min_period: float, max_period: float):
    """`posemb_sincos` over an arbitrary leading shape, returning [*b, embedding_dim]."""
    flat = posemb_sincos(pos.reshape(-1), embedding_dim, min_period=min_period, max_period=max_period)
    return flat.reshape(*pos.shape, embedding_dim)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.rtc_training_max_delay = config.rtc_training_max_delay
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True
        self._paligemma_mxfp8_mode: Literal["off", "mlp", "all"] = "off"

    def enable_paligemma_mxfp8(self, mode: Literal["mlp", "all"] = "mlp") -> None:
        """Pre-quantize PaliGemma-2B weights to Blackwell MXFP8 (block=32) for faster prefill inference.

        Action Expert (300M), SigLIP, Attention, and Norms remain in BF16. Original BF16 PaliGemma
        weights are replaced with 0-byte placeholders so GPU VRAM usage drops by ~1.75–2.0 GB.
        Call after loading checkpoint weights and before JIT-compiling `sample_actions`.
        """
        if mode not in ("mlp", "all"):
            raise ValueError(f"Unsupported paligemma MXFP8 mode: {mode!r} (expected 'mlp' or 'all')")
        if not _mxfp8.supports_mxfp8():
            raise RuntimeError(
                f"Paligemma MXFP8 requires JAX >= 0.8 with `jax.nn.scaled_matmul` and `float8_e8m0fnu`, "
                f"but found jax {jax.__version__}."
            )
        llm_state = nnx.state(self.PaliGemma.llm)
        layers = llm_state["layers"]
        mlp_p = layers["mlp"]
        if "gating_einsum_lora_a" in mlp_p:
            raise ValueError("enable_paligemma_mxfp8 is only supported for non-LoRA PaliGemma weights")

        wg = mlp_p["gating_einsum"].value  # [L, 2, D, H_mlp]
        depth = wg.shape[0]
        empty = jnp.empty((depth, 0), dtype=jnp.bfloat16)

        wg_q, wg_s = _mxfp8.quantize_mxfp8_weight_kn(wg)
        mlp_p["gating_einsum"].value = empty
        del wg
        self._mxfp8_wg_q = nnx.Param(wg_q)
        self._mxfp8_wg_s = nnx.Param(wg_s)

        wl = mlp_p["linear"].value  # [L, H_mlp, D]
        wl_q, wl_s = _mxfp8.quantize_mxfp8_weight_kn(wl)
        mlp_p["linear"].value = empty
        del wl
        self._mxfp8_wl_q = nnx.Param(wl_q)
        self._mxfp8_wl_s = nnx.Param(wl_s)

        if mode == "all":
            attn_p = layers["attn"]
            if "lora_a" in attn_p["q_einsum"]:
                raise ValueError("enable_paligemma_mxfp8(mode='all') does not support LoRA attention weights")
            wq = attn_p["q_einsum"]["w"].value  # [L, N, D, H]
            wkv = attn_p["kv_einsum"]["w"].value  # [L, 2, K, D, H]
            wo = attn_p["attn_vec_einsum"]["w"].value  # [L, N, H, D]
            wq_kn = jnp.transpose(wq, (0, 2, 1, 3)).reshape(depth, wq.shape[2], -1)
            wkv_kn = jnp.transpose(wkv, (0, 3, 1, 2, 4)).reshape(depth, wkv.shape[3], -1)
            wo_kn = wo.reshape(depth, -1, wo.shape[3])
            wq_q, wq_s = _mxfp8.quantize_mxfp8_weight_kn(wq_kn)
            wkv_q, wkv_s = _mxfp8.quantize_mxfp8_weight_kn(wkv_kn)
            wo_q, wo_s = _mxfp8.quantize_mxfp8_weight_kn(wo_kn)
            self._mxfp8_wq_q = nnx.Param(wq_q)
            self._mxfp8_wq_s = nnx.Param(wq_s)
            self._mxfp8_wkv_q = nnx.Param(wkv_q)
            self._mxfp8_wkv_s = nnx.Param(wkv_s)
            self._mxfp8_wo_q = nnx.Param(wo_q)
            self._mxfp8_wo_s = nnx.Param(wo_s)
            attn_p["q_einsum"]["w"].value = empty
            attn_p["kv_einsum"]["w"].value = empty
            attn_p["attn_vec_einsum"]["w"].value = empty

        nnx.update(self.PaliGemma.llm, llm_state)
        self._paligemma_mxfp8_mode = mode
        logger.info("Enabled PaliGemma-2B MXFP8 PTQ (mode=%s)", mode)

    def _get_paligemma_mxfp8_params(self):
        if self._paligemma_mxfp8_mode == "off":
            return None
        mlp_t = (
            self._mxfp8_wg_q.value,
            self._mxfp8_wg_s.value,
            self._mxfp8_wl_q.value,
            self._mxfp8_wl_s.value,
        )
        if self._paligemma_mxfp8_mode == "all":
            attn_t = (
                self._mxfp8_wq_q.value,
                self._mxfp8_wq_s.value,
                self._mxfp8_wkv_q.value,
                self._mxfp8_wkv_s.value,
                self._mxfp8_wo_q.value,
                self._mxfp8_wo_s.value,
            )
        else:
            attn_t = None
        return (attn_t, mlp_t)

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        image_names = list(obs.images.keys())
        if (
            _gemma._env_flag("OPENPI_STACK_CAMS", default=True)  # noqa: SLF001
            and len(image_names) > 1
            and len({obs.images[n].shape for n in image_names}) == 1
        ):
            stacked_images = jnp.concatenate([obs.images[n] for n in image_names], axis=0)
            stacked_tokens, _ = self.PaliGemma.img(stacked_images, train=False)
            split_tokens = jnp.split(stacked_tokens, len(image_names), axis=0)
            for name, image_tokens in zip(image_names, split_tokens, strict=True):
                tokens.append(image_tokens)
                input_mask.append(
                    einops.repeat(
                        obs.image_masks[name],
                        "b -> b s",
                        s=image_tokens.shape[1],
                    )
                )
                # image tokens attend to each other
                ar_mask += [False] * image_tokens.shape[1]
        else:
            for name in image_names:
                image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

                tokens.append(image_tokens)
                input_mask.append(
                    einops.repeat(
                        obs.image_masks[name],
                        "b -> b s",
                        s=image_tokens.shape[1],
                    )
                )
                # image tokens attend to each other
                ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        # [b] drives the whole chunk at one timestep; [b, ah] drives each token separately
        # (RTC trained mode pins the prefix at timestep 0).
        timestep: at.Float[at.Array, " b"] | at.Float[at.Array, "b ah"],
        *,
        compute_adarms: bool = True,
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | at.Float[at.Array, "b ah emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        if self.pi05:
            action_expert_tokens = action_tokens
            if compute_adarms:
                # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
                time_emb = posemb_sincos_nd(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
                # time MLP (for adaRMS)
                time_emb = self.time_mlp_in(time_emb)
                time_emb = nnx.swish(time_emb)
                time_emb = self.time_mlp_out(time_emb)
                time_emb = nnx.swish(time_emb)
                adarms_cond = time_emb  # [b, emb] or [b, ah, emb]; RMSNorm handles both
            else:
                adarms_cond = None
        else:
            # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
            time_emb = posemb_sincos_nd(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
            per_token_time = time_emb.ndim == 3
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = (
                time_emb if per_token_time else einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            )
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001

        rtc_prefix_mask = None
        if self.rtc_training_max_delay > 0:
            # RTC action conditioning: a clean prefix of random length, driven at timestep 0,
            # so the model learns to read a pinned prefix as ground truth. Folded in rather
            # than split off, so disabling this reproduces the original rng stream.
            delays = jax.random.randint(jax.random.fold_in(rng, 1), batch_shape, 0, self.rtc_training_max_delay + 1)
            rtc_prefix_mask = jnp.arange(self.action_horizon) < delays[..., None]  # [*b, ah]
            model_time = jnp.where(rtc_prefix_mask, 0.0, time[..., None])  # [*b, ah]
            time_expanded = model_time[..., None]
        else:
            model_time = time  # [*b]
            time_expanded = time[..., None, None]

        # where model_time is 0 this reduces to x_t = actions, i.e. a clean prefix
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, model_time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        if rtc_prefix_mask is not None:
            # The prefix is ground truth, so it carries no signal. The trainer reduces with a
            # plain mean over [*b, ah]; rescaling makes that equal a per-sample mean over the
            # supervised steps only.
            valid = ~rtc_prefix_mask
            loss = loss * valid * (self.action_horizon / jnp.maximum(jnp.sum(valid, axis=-1, keepdims=True), 1))
        return loss

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        prev_chunk: at.Float[at.Array, "b ah ad"] | None = None,
        inference_delay: at.Int[at.Array, ""] | int = 0,
        execution_horizon: at.Int[at.Array, ""] | int | None = None,
        prefix_valid_length: at.Int[at.Array, ""] | int | None = None,
        rtc_config: _rtc.RTCConfig | None = None,
    ) -> _model.Actions:
        """Sample an action chunk, optionally constrained to agree with the chunk the robot
        is already executing (Real-Time Chunking).

        Args:
            prev_chunk: The chunk currently being executed, already left-aligned to the one
                being sampled (`prev_chunk[k]` and `actions[k]` command the same control
                step) and right-padded with zeros. None disables RTC.
            inference_delay: Leading steps that will already have been executed by the time
                this chunk is installed; they get weight 1, the robot cannot take them back.
            execution_horizon: End of the soft transition region. Defaults to the full horizon.
            prefix_valid_length: Number of real actions remaining in the aligned previous
                chunk. Padding beyond this point must never constrain the new sample.
            rtc_config: Static RTC settings, see `openpi.models.rtc`.
        """
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        use_rtc = rtc_config is not None and prev_chunk is not None
        if use_rtc:
            delay = jnp.clip(jnp.asarray(inference_delay), 0, self.action_horizon)
            horizon = jnp.asarray(self.action_horizon if execution_horizon is None else execution_horizon)
            # [1, ah, 1], broadcasting against x_t
            prefix_weights = _rtc.get_prefix_weights(
                delay, horizon, self.action_horizon, rtc_config.prefix_attention_schedule
            )[None, :, None]
            hard_prefix = (jnp.arange(self.action_horizon) < delay)[None, :, None]
            if prefix_valid_length is not None:
                valid_prefix = (jnp.arange(self.action_horizon) < prefix_valid_length)[None, :, None]
                prefix_weights = jnp.where(valid_prefix, prefix_weights, 0.0)
                hard_prefix = hard_prefix & valid_prefix

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None],
            mask=prefix_attn_mask,
            positions=positions,
            mxfp8_params=self._get_paligemma_mxfp8_params(),
        )

        # Precompute pi05 adaRMS modulation tables for all discrete denoising timesteps once
        # outside the denoising loop (index 0 = timestep 0.0 for RTC TRAINED hard prefix;
        # indices 1..num_steps = the exact sequence of loop timesteps), avoiding re-reading
        # the 226 MB adaRMS Dense weights on every denoising iteration.
        use_precomp_adarms = (
            self.pi05
            and isinstance(num_steps, int)
            and _gemma._env_flag("OPENPI_PRECOMP_ADARMS", default=True)  # noqa: SLF001
        )
        if use_precomp_adarms:
            step_times = [0.0]
            _t = 1.0
            for _ in range(num_steps):
                step_times.append(_t)
                _t = _t + dt
            all_times = jnp.asarray(step_times, dtype=jnp.float32)
            time_emb_table = posemb_sincos_nd(
                all_times, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
            )
            time_emb_table = nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(time_emb_table))))
            pa_table, pf_table, fn_table = self.PaliGemma.llm(time_emb_table, method="precompute_adarms")
        else:
            pa_table = pf_table = fn_table = None

        def velocity(x_t, timestep, adarms_mod=None):
            """Flow-matching velocity field at `x_t`. `timestep` is [b] or [b, ah]."""
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, timestep, compute_adarms=(adarms_mod is None)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
                adarms_mod=adarms_mod,
            )
            assert prefix_out is None
            return self.action_out_proj(suffix_out[:, -self.action_horizon :])

        def step(carry):
            x_t, time, step_idx = carry
            timestep = jnp.broadcast_to(time, (batch_size,))
            per_token_rtc = False

            if use_rtc and rtc_config.mode is _rtc.RTCMode.TRAINED:
                if rtc_config.trained_prefix_noise:
                    # Re-noise to the current timestep, putting each token back on the
                    # training marginal so an unretrained checkpoint stays in distribution.
                    pinned = time * noise + (1.0 - time) * prev_chunk
                else:
                    # Insert clean and say so, by driving those tokens at timestep 0.
                    pinned = prev_chunk
                    per_token_rtc = True
                    timestep = jnp.where(
                        hard_prefix[..., 0], 0.0, jnp.broadcast_to(time, (batch_size, self.action_horizon))
                    )
                x_t = jnp.where(hard_prefix, pinned, x_t)

            if use_precomp_adarms:
                idx = jnp.minimum(step_idx + 1, num_steps)
                if per_token_rtc:
                    hp_b = jnp.broadcast_to(hard_prefix, (batch_size, self.action_horizon, 1))
                    pa_m = jnp.where(hp_b[None, ...], pa_table[:, 0][:, None, None, :], pa_table[:, idx][:, None, None, :])
                    pf_m = jnp.where(hp_b[None, ...], pf_table[:, 0][:, None, None, :], pf_table[:, idx][:, None, None, :])
                    fn_m = jnp.where(hp_b, fn_table[0][None, None, :], fn_table[idx][None, None, :])
                else:
                    pa_m = jnp.broadcast_to(pa_table[:, idx][:, None, :], (pa_table.shape[0], batch_size, pa_table.shape[-1]))
                    pf_m = jnp.broadcast_to(pf_table[:, idx][:, None, :], (pf_table.shape[0], batch_size, pf_table.shape[-1]))
                    fn_m = jnp.broadcast_to(fn_table[idx][None, :], (batch_size, fn_table.shape[-1]))
                adarms_mod = ([None, pa_m], [None, pf_m], [None, fn_m])
            else:
                adarms_mod = None

            if use_rtc and rtc_config.mode is _rtc.RTCMode.GUIDED:

                def clean_pred(x):
                    # x - t * v is the one-step extrapolation to the clean sample: with
                    # x_t = t * noise + (1 - t) * a and v_t ~= noise - a it recovers a.
                    v_t = velocity(x, timestep, adarms_mod)
                    return x - time * v_t, v_t

                x1_t, vjp_fn, v_t = jax.vjp(clean_pred, x_t, has_aux=True)
                (correction,) = vjp_fn((prev_chunk - x1_t) * prefix_weights)
                # dt is negative, so subtracting moves x_t *towards* the previous chunk.
                v_t = v_t - _rtc.guidance_weight(time, rtc_config.max_guidance_weight) * correction
            else:
                v_t = velocity(x_t, timestep, adarms_mod)

            return x_t + dt * v_t, time + dt, step_idx + 1

        def cond(carry):
            x_t, time, _ = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _, _ = jax.lax.while_loop(cond, step, (noise, jnp.float32(1.0), jnp.int32(0)))

        if use_rtc and rtc_config.mode is _rtc.RTCMode.TRAINED:
            # `step` pins at the top of each iteration, covering all but the last one.
            x_0 = jnp.where(hard_prefix, prev_chunk, x_0)
        return x_0
