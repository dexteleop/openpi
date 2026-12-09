"""Representation, checkpoint provenance and training regressions for TeleAvatar EE."""

import dataclasses
import json

import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np
from openpi_client import ee_geometry as geom
from openpi_client import ee_schema
import pytest
from scipy.spatial.transform import Rotation

from openpi import transforms
from openpi.models import model
from openpi.models import rtc
from openpi.policies import policy
from openpi.policies import policy_config
from openpi.policies import teleavatar_v2_ee_policy as ee
from openpi.shared import normalize
from openpi.training import config
from openpi.training import ee_assets
from scripts import compute_norm_stats


class StubModel(nnx.Module):
    action_horizon = 30
    rtc_training_max_delay = 8

    def sample_actions(self, rng, observation, **kwargs):
        return jnp.ones((1, 30, 32))


def stats():
    return {
        key: normalize.NormStats(mean=np.arange(w), std=np.arange(w) + 0.5, q01=-np.ones(w), q99=np.ones(w))
        for key, w in (("actions", 20), ("state", 18))
    }


def sample(rng):
    raw = np.zeros(62)
    for start in (48, 55):
        raw[start : start + 7] = np.r_[rng.normal(size=3), Rotation.random(random_state=rng).as_quat()]
    raw[39] = rng.uniform(0.01, 2.0)
    raw[47] = rng.uniform(-1.6, -0.01)
    return raw


def test_bimanual_reanchor_keeps_absolute_pose_and_trigger():
    rng = np.random.default_rng(2026)
    transform = ee.TeleavatarEEInputs(model_type=model.ModelType.PI0)
    old = {"observation/state": sample(rng), "action": np.stack([sample(rng) for _ in range(32)])}
    for name in ("head_camera", "left_color", "right_color"):
        old["observation/images/" + name] = np.zeros((8, 8, 3), np.uint8)
    new = {**old, "observation/state": sample(rng)}
    old_inputs, new_inputs = transform(old), transform(new)
    prev = old_inputs["actions"]
    reanchored = transform.rtc_reanchor(prev, transform.rtc_action_anchor(old), transform.rtc_action_anchor(new))
    np.testing.assert_allclose(reanchored, new_inputs["actions"], atol=2e-6)
    absolute = ee.TeleavatarEEOutputs()({**new_inputs, "actions": reanchored})["actions"]
    quat_actions = geom._to_quaternion_action_chunk(absolute)
    for src, dst in ((48, 0), (55, 8)):
        np.testing.assert_allclose(quat_actions[:, dst : dst + 3], old["action"][:, src : src + 3], atol=2e-6)
        error = Rotation.from_quat(quat_actions[:, dst + 3 : dst + 7]).inv() * Rotation.from_quat(
            old["action"][:, src + 3 : src + 7]
        )
        assert np.max(error.magnitude()) < 2e-6
    np.testing.assert_array_equal(reanchored[:, [9, 19]], prev[:, [9, 19]])
    np.testing.assert_allclose(quat_actions[:, 7], 0.1 * (1 - old["action"][:, 39] / 2), atol=1e-7)
    np.testing.assert_allclose(quat_actions[:, 15], 0.1 - old["action"][:, 47] * 0.9 / 1.6, atol=1e-7)


@pytest.mark.parametrize("rot", [[0] * 6, [1, 0, 0, 1, 0, 0], [1, 0, 0, 2, 1e-9, 0], [np.nan] * 6])
def test_degenerate_rotations_rejected_by_policy_and_client(rot):
    for convert in (ee._rot6d_to_matrix, geom._rot6d_to_quaternion):
        with pytest.raises(ValueError):
            convert(rot)


@pytest.mark.parametrize("quantiles", [False, True])
def test_rtc_strict_action_stats_preserve_padding(quantiles):
    norm = transforms.Normalize(stats(), use_quantiles=quantiles, strict=True)
    instance = policy.Policy(StubModel(), transforms=[norm], rtc_config=rtc.RTCConfig())
    original = np.arange(96).reshape(3, 32).astype(float)
    physical = instance._rtc_unnormalize_actions(original)
    np.testing.assert_array_equal(physical[:, 20:], original[:, 20:])
    np.testing.assert_allclose(instance._rtc_normalize_actions(physical), original, atol=1e-6)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("tree", [{}, {"state": stats()["state"]}])
def test_policy_without_action_stats(enabled, tree):
    instance = policy.Policy(
        StubModel(), transforms=[transforms.Normalize(tree)], rtc_config=rtc.RTCConfig() if enabled else None
    )
    assert instance._rtc_unnormalize is None


@pytest.mark.parametrize("valid", [0, 1, 3])
def test_policy_passes_only_real_overlap_and_reports_shortfall(valid):
    instance = policy.Policy(StubModel(), rtc_config=rtc.RTCConfig())
    from openpi.policies.policy_test import _rtc_example

    obs = _rtc_example()
    first = instance.infer(obs)
    req = {
        policy.RTC_PREV_CHUNK_ID: first[policy.RTC_CHUNK_ID],
        policy.RTC_PREFIX_START: 30 - valid,
        policy.RTC_INFERENCE_DELAY: 8,
    }
    kw = instance._rtc_sample_kwargs(instance._take_rtc_request(req.copy()), None)
    assert int(kw.get("prefix_valid_length", 0)) == valid
    assert instance.infer({**obs, **req})["rtc/prefix_shortfall"] == 8 - valid
    with pytest.raises(ValueError, match="training_max_delay=8"):
        instance.infer({**obs, **req, policy.RTC_INFERENCE_DELAY: 9})
    previous = instance._rtc_prev_chunk

    def fail(_):
        raise ValueError("bad output")

    instance._output_transform = fail
    with pytest.raises(ValueError, match="bad output"):
        instance.infer(obs)
    assert instance._rtc_prev_chunk is previous and instance._rtc_chunk_id == 2


@pytest.mark.parametrize(
    ("field", "bad"),
    [("mean", np.ones(20)), ("std", np.full(18, np.inf)), ("q99", np.full(18, -2.0)), ("std", -np.ones(18))],
)
def test_invalid_ee_stats(field, bad):
    tree = stats()
    setattr(tree["state"], field, bad)
    with pytest.raises(ValueError):
        ee_assets.validate_stats(tree, quantiles=True)


def test_compute_stats_isolates_local_representations_and_can_recompute(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    normalize.save(dataset, stats())  # Old shared statistics must never be overwritten.
    legacy = (dataset / "norm_stats.json").read_bytes()
    paths = []
    for name, dims in (("pi05_teleavatar_v2_ee", (18, 20)), ("pi05_teleavatar_v2", (14, 16))):
        base = config.get_config(name)
        cfg = dataclasses.replace(
            base, data=dataclasses.replace(base.data, repo_id=str(dataset)), assets_base_dir=str(tmp_path / "assets")
        )
        monkeypatch.setattr(config, "get_config", lambda _, cfg=cfg: cfg)
        batch = {key: np.arange(3 * w).reshape(3, w) for key, w in zip(("state", "actions"), dims, strict=True)}
        monkeypatch.setattr(compute_norm_stats, "create_torch_dataloader", lambda *a, **k: ([batch], 1))
        compute_norm_stats.main(name)
        data = cfg.data.create(cfg.assets_dirs, cfg.model)
        assert data.norm_stats["state"].mean.shape == (dims[0],)
        if data.ee_contract:
            assert "outside [0, 1] [1. 1.]" in capsys.readouterr().out
            assert (dataset / "norm_stats.json").read_bytes() == legacy
            paths.append(cfg.assets_dirs / data.asset_id / "norm_stats.json")
        else:
            paths.append(dataset / "norm_stats.json")
        monkeypatch.undo()
    assert paths[0] != paths[1] and all(p.exists() for p in paths)


def test_checkpoint_schema_is_verified_before_weights(tmp_path, monkeypatch):
    cfg = config.get_config("pi05_teleavatar_v2_ee_rtc")
    assets = tmp_path / "assets"
    assets.mkdir()
    monkeypatch.setattr(model, "restore_params", lambda *a, **kw: {})
    monkeypatch.setattr(type(cfg.model), "load", lambda *a: StubModel())

    # Legacy EE checkpoint without ee_schema.json: rejected if stats are wrong dim (e.g. old 20D state)...
    bad_legacy = stats()
    bad_legacy["state"] = normalize.NormStats(
        mean=np.zeros(20), std=np.ones(20), q01=-np.ones(20), q99=np.ones(20)
    )
    normalize.save(assets / "legacy-dataset", bad_legacy)
    with pytest.raises(ValueError, match="18 finite EE statistics"):
        policy_config.create_trained_policy(cfg, tmp_path)

    # ...and accepted with warning when legacy stats are valid 18D/20D.
    tree = stats()
    normalize.save(assets / "legacy-dataset", tree)
    legacy_loaded = policy_config.create_trained_policy(cfg, tmp_path)
    assert legacy_loaded.metadata["legacy_checkpoint"] is True
    ee_schema.validate_metadata(legacy_loaded.metadata, publish=True)

    # New EE checkpoint with ee_schema.json is strictly checked on every field.
    asset_id = "custom-train-dataset"
    normalize.save(assets / asset_id, tree)
    ee_assets.write_manifest(assets, cfg.policy_metadata, tree, asset_id, "jax")
    loaded = policy_config.create_trained_policy(cfg, tmp_path)
    ee_schema.validate_metadata(loaded.metadata, publish=True)
    manifest = assets / "ee_schema.json"
    saved = json.loads(manifest.read_text())
    for key, wrong in (
        ("discrete_state_input", True),
        ("state_dim", 20),
        ("stats_sha256", "0" * 64),
        ("model_type", "pi0"),
        ("paligemma_variant", "gemma_2b_lora"),
        ("action_expert_variant", "gemma_300m_lora"),
        ("prompt_from_task", False),
    ):
        manifest.write_text(json.dumps({**saved, key: wrong}))
        with pytest.raises(ValueError, match=key):
            policy_config.create_trained_policy(cfg, tmp_path)


def test_all_ee_configs_publish_versioned_contract():
    for name in (
        "pi05_teleavatar_v2_ee",
        "pi05_teleavatar_v2_ee_rtc",
        "pi0_teleavatar_v2_ee",
        "pi0_teleavatar_v2_ee_low_mem_finetune",
    ):
        cfg = config.get_config(name)
        assert cfg.policy_metadata == cfg.data.contract(cfg.model)
        assert cfg.policy_metadata["rtc_training_max_delay"] == (8 if name.endswith("_rtc") else 0)


def test_pytorch_rtc_rejected_in_trainer_and_constructor():
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from scripts import train_pytorch

    cfg = config.get_config("pi05_teleavatar_v2_ee_rtc")
    for function, arg in ((train_pytorch.train_loop, cfg), (PI0Pytorch, cfg.model)):
        with pytest.raises(ValueError, match="scripts/train.py"):
            function(arg)


@pytest.mark.parametrize("full_variant", [None, "paligemma_variant", "action_expert_variant"])
def test_pytorch_lora_rejected_in_trainer_and_constructor(full_variant):
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from scripts import train_pytorch

    cfg = config.get_config("pi0_teleavatar_v2_ee_low_mem_finetune")
    if full_variant:
        full = config.get_config("pi0_teleavatar_v2_ee").model
        model_cfg = dataclasses.replace(cfg.model, **{full_variant: getattr(full, full_variant)})
        cfg = dataclasses.replace(cfg, model=model_cfg)
    for function, arg in ((train_pytorch.train_loop, cfg), (PI0Pytorch, cfg.model)):
        with pytest.raises(ValueError, match="PyTorch does not implement Gemma LoRA"):
            function(arg)


def test_rtc_session_excludes_second_websocket_and_releases_history():
    import asyncio
    from unittest.mock import AsyncMock
    from unittest.mock import MagicMock

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    engine = MagicMock()
    engine.rtc_enabled = True
    server = WebsocketPolicyServer(engine, metadata={})

    async def exercise():
        active, release = asyncio.Event(), asyncio.Event()

        async def serve(_):
            active.set()
            await release.wait()

        server._serve_session = serve
        task = asyncio.create_task(server._handler(AsyncMock()))
        await active.wait()
        second = AsyncMock()
        await server._handler(second)
        second.close.assert_awaited_once()
        engine.reset.side_effect = [ValueError("reset failed"), None]
        release.set()
        with pytest.raises(ValueError, match="reset failed"):
            await task
        assert not server._rtc_connected
        engine.reset.assert_called_once()
        await server._handler(AsyncMock())
        assert engine.reset.call_count == 2

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("key", "wrong"),
    [
        ("discrete_state_input", True),
        ("rtc_training_max_delay", None),
        ("action_representation", "joint"),
        ("state_dim", 20),
        ("cameras", []),
        ("control_frequency", 30),
        ("schema_version", None),
    ],
)
def test_publish_contract_fails_closed(key, wrong):
    cfg = config.get_config("pi05_teleavatar_v2_ee_rtc")
    metadata = {
        **cfg.policy_metadata,
        "stats_sha256": "a" * 64,
        "backend": "jax",
        "rtc_enabled": True,
        "rtc_mode": "TRAINED",
    }
    with pytest.raises(ValueError, match="training_max_delay"):
        ee_schema.validate_metadata(metadata, publish=True, rtc=True, delay=9)
    with pytest.raises(ValueError):
        ee_schema.validate_metadata({**metadata, key: wrong}, publish=True)


@pytest.mark.parametrize("quantiles", [True, False])
def test_policy_reanchors_normalized_padded_ee_chunk_end_to_end(quantiles):
    rng = np.random.default_rng(81)
    obs = {"observation/state": sample(rng)}
    for camera in ee_schema.CAMERA_VIEWS:
        obs["observation/images/" + camera] = np.zeros((224, 224, 3), np.uint8)
    inputs = ee.TeleavatarEEInputs(model_type=model.ModelType.PI0)
    tree = stats()
    normalizer = transforms.Normalize(tree, use_quantiles=quantiles)
    encoded = inputs({**obs, "action": np.stack([sample(rng) for _ in range(4)])})
    encoded["actions"][1, [9, 19]] = [-0.25, 1.4]  # The wire protocol clips both.
    raw_model = np.pad(normalizer(encoded)["actions"], ((0, 0), (0, 12)), constant_values=17)

    class FixedChunk(nnx.Module):
        action_horizon = 4

        def sample_actions(self, key, observation, *, rtc_config, prev_chunk=None, prefix_valid_length=0, **kwargs):
            fresh = jnp.asarray(raw_model)[None]
            if prev_chunk is None:
                return fresh
            return jnp.where((jnp.arange(4) < prefix_valid_length)[None, :, None], prev_chunk, fresh)

    instance = policy.Policy(
        FixedChunk(),
        rtc_config=rtc.RTCConfig(),
        transforms=[inputs, normalizer, *config.ModelTransformFactory()(config.pi0_config.Pi0Config()).inputs],
        output_transforms=[transforms.Unnormalize(tree, use_quantiles=quantiles), ee.TeleavatarEEOutputs()],
    )
    first = instance.infer(obs)
    next_anchor = inputs.rtc_action_anchor({**obs, "observation/state": sample(rng)})
    previous = instance._rtc_sample_kwargs(
        {"prefix_start": 1, "inference_delay": 3, "execution_horizon": 4}, next_anchor
    )
    physical = instance._rtc_unnormalize_actions(np.asarray(previous["prev_chunk"])[0])
    np.testing.assert_allclose(physical[0, [9, 19]], [0, 1], atol=2e-6)
    second = instance.infer(
        {
            **obs,
            "observation/state": sample(rng),
            policy.RTC_PREV_CHUNK_ID: 1,
            policy.RTC_PREFIX_START: 1,
            policy.RTC_INFERENCE_DELAY: 3,
        }
    )
    np.testing.assert_allclose(second["actions"][:3], first["actions"][1:], atol=1e-5)
    np.testing.assert_array_equal(instance._rtc_prev_chunk[:, 20:], 17)


def test_both_checkpoint_writers_package_the_contract(tmp_path):
    from unittest.mock import MagicMock

    import torch

    from openpi.training import checkpoints
    from scripts import train_pytorch

    base = config.get_config("pi0_teleavatar_v2_ee")
    cfg = dataclasses.replace(
        base, checkpoint_base_dir=str(tmp_path), exp_name="test", num_train_steps=2, wandb_enabled=False
    )
    data = config.DataConfig(norm_stats=stats(), ee_contract=cfg.policy_metadata, asset_id="test-dataset")
    writer, loader = MagicMock(), MagicMock()
    loader.data_config.return_value = data

    @dataclasses.dataclass
    class State:
        params: dict
        ema_params: dict | None = None

    directory = tmp_path / "jax-assets"
    writer.save.side_effect = lambda step, items: items["assets"](directory)
    checkpoints.save_state(writer, State({}), loader, 1)
    net = torch.nn.Linear(1, 1)
    train_pytorch.save_checkpoint(net, torch.optim.SGD(net.parameters(), lr=0.01), 1, cfg, True, data)
    for path, backend in ((directory, "jax"), (cfg.checkpoint_dir / "1" / "assets", "pytorch")):
        saved = ee_assets.verify_manifest(path, data.ee_contract, normalize.load(path / data.asset_id))
        assert saved["training_backend"] == backend and saved["asset_id"] == data.asset_id


@pytest.mark.parametrize("reverse", [False, True])
def test_lora_and_full_checkpoints_are_mutually_incompatible(tmp_path, reverse):
    full, lora = (config.get_config("pi0_teleavatar_v2_ee" + suffix) for suffix in ("", "_low_mem_finetune"))
    saved, requested = (full, lora) if reverse else (lora, full)
    assets = tmp_path / "assets"
    normalize.save(assets / "robot", stats())
    ee_assets.write_manifest(assets, saved.policy_metadata, stats(), "robot", "jax")
    for key in ("paligemma_variant", "action_expert_variant", "prompt_from_task"):
        assert saved.policy_metadata[key] != requested.policy_metadata[key]
    with pytest.raises(ValueError, match="mismatch for paligemma_variant"):
        policy_config.create_trained_policy(requested, tmp_path)


@pytest.mark.parametrize("explicit", [False, True])
def test_non_ee_local_stats_roots_and_same_named_datasets(tmp_path, monkeypatch, explicit):
    base = config.get_config("pi05_teleavatar_v2")
    root = tmp_path / "explicit"
    for i, cell in enumerate(("cell_A", "cell_B")):
        dataset = tmp_path / cell / "run"
        factory = dataclasses.replace(
            base.data, repo_id=str(dataset), assets=config.AssetsConfig(assets_dir=str(root) if explicit else None)
        )
        cfg = dataclasses.replace(base, data=factory, assets_base_dir=str(tmp_path / "default"))
        monkeypatch.setattr(config, "get_config", lambda name, cfg=cfg: cfg)
        batch = {key: np.full((3, width), i) for key, width in (("state", 14), ("actions", 16))}
        monkeypatch.setattr(compute_norm_stats, "create_torch_dataloader", lambda *a, batch=batch, **kw: ([batch], 1))
        compute_norm_stats.main(base.name)
        directory = root / dataset.relative_to("/") if explicit else dataset
        assert (directory / "norm_stats.json").is_file()
    for i, cell in enumerate(("cell_A", "cell_B")):
        factory = dataclasses.replace(factory, repo_id=str(tmp_path / cell / "run"))
        np.testing.assert_array_equal(factory.create(cfg.assets_dirs, cfg.model).norm_stats["state"].mean, i)


def test_fake_dataset_stats_path_without_asset_id(tmp_path, monkeypatch):
    cfg = dataclasses.replace(config.get_config("debug"), assets_base_dir=str(tmp_path), batch_size=2, num_workers=0)
    monkeypatch.setattr(config, "get_config", lambda name: cfg)
    compute_norm_stats.main(cfg.name, max_frames=2)
    assert (cfg.assets_dirs / "fake" / "norm_stats.json").is_file()


@pytest.mark.parametrize("remote", [None, "https://example.org/base/assets/"])
def test_compute_stats_writes_local_for_remote_base_assets(tmp_path, monkeypatch, remote):
    cfg = dataclasses.replace(config.get_config("pi05_aloha_pen_uncap"), assets_base_dir=str(tmp_path))
    if remote:
        assets = dataclasses.replace(cfg.data.assets, assets_dir=remote)
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, assets=assets))
    reads = []
    monkeypatch.setattr(type(cfg.data), "_load_norm_stats", lambda _, directory: reads.append(str(directory)))
    monkeypatch.setattr(config, "get_config", lambda _: cfg)
    batch = {key: np.ones((3, 14)) for key in ("state", "actions")}
    monkeypatch.setattr(compute_norm_stats, "create_torch_dataloader", lambda *a, **kw: ([batch], 1))
    # Intercept save before it can touch any remote, even if path resolution regresses.
    writes = []
    monkeypatch.setattr(normalize, "save", lambda directory, _: writes.append(str(directory)))
    compute_norm_stats.main(cfg.name)
    assert reads == [cfg.data.assets.assets_dir.rstrip("/") + "/trossen"]
    assert writes == [str(cfg.assets_dirs / "trossen")]


def test_local_stats_explicit_asset_precedence_and_legacy_basename(tmp_path):
    cfg = config.get_config("pi05_teleavatar_v2")
    root, dataset = tmp_path / "assets", tmp_path / "cell_A" / "run"
    for value, path in enumerate((dataset, root / "run", root / "chosen")):
        tree = {
            key: normalize.NormStats(mean=np.full(width, value), std=np.ones(width))
            for key, width in (("state", 14), ("actions", 16))
        }
        normalize.save(path, tree)
    for assets, expected in (
        (config.AssetsConfig(assets_dir=str(root)), 1),
        (config.AssetsConfig(asset_id="chosen"), 2),
        (config.AssetsConfig(assets_dir=str(root), asset_id="chosen"), 2),
    ):
        factory = dataclasses.replace(cfg.data, repo_id=str(dataset), assets=assets)
        data = factory.create_base_config(root, cfg.model)
        np.testing.assert_array_equal(data.norm_stats["state"].mean, expected)
