import json

import numpy as np
import pytest
from PIL import Image

from evals.video_generation.cache import CachedVideoGenerator, maybe_wrap_with_cache, video_cache_key
from evals.video_generation_compare.comparison import run_episodes


class _CountingGenerator:
    def __init__(self):
        self.calls = 0

    def generate(self, image, prompt, seed):
        self.calls += 1
        rng = np.random.default_rng(seed)
        return [Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)) for _ in range(4)]


def _image(value=10):
    return Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8))


MODEL = {"profile": "wan22_ti2v_5b", "model_id": "Wan-AI/x", "family": "wan_i2v", "guidance_scale": 5.0}


def test_cache_reuses_frames_and_reports_original_generation_time(tmp_path):
    inner = _CountingGenerator()
    cached = CachedVideoGenerator(inner, MODEL, tmp_path)
    first = cached.generate(_image(), "pick the cup", seed=3)
    assert not cached.last_cache_hit
    original_seconds = cached.last_generation_seconds

    second = cached.generate(_image(), "pick the cup", seed=3)
    assert cached.last_cache_hit
    assert inner.calls == 1
    assert cached.last_generation_seconds == pytest.approx(original_seconds)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": "place the cup"},
        {"seed": 4},
        {"image": 11},
        {"model": {**MODEL, "guidance_scale": 6.0}},
        {"model": {**MODEL, "negative_prompt": "blurry"}},
    ],
)
def test_cache_misses_when_any_output_relevant_input_changes(tmp_path, change):
    inner = _CountingGenerator()
    CachedVideoGenerator(inner, MODEL, tmp_path).generate(_image(), "pick the cup", seed=3)
    model = change.get("model", MODEL)
    cached = CachedVideoGenerator(inner, model, tmp_path)
    cached.generate(_image(change.get("image", 10)), change.get("prompt", "pick the cup"), seed=change.get("seed", 3))
    assert not cached.last_cache_hit
    assert inner.calls == 2


def test_cache_key_ignores_runtime_only_settings():
    key_a, _ = video_cache_key(MODEL, "p", 0, _image())
    key_b, _ = video_cache_key({**MODEL, "device": "cuda:1", "cpu_offload": True, "profile": "other"}, "p", 0, _image())
    assert key_a == key_b


def test_cache_key_treats_missing_backend_as_diffusers():
    key_a, _ = video_cache_key({**MODEL, "backend": "diffusers"}, "p", 0, _image())
    key_b, _ = video_cache_key(MODEL, "p", 0, _image())
    key_c, _ = video_cache_key({**MODEL, "backend": "api"}, "p", 0, _image())
    assert key_a == key_b != key_c


def test_resolved_profiles_keep_existing_cache_keys():
    from omegaconf import OmegaConf

    from evals.video_generation.generator import resolve_model_config
    from src.utils.yaml_utils import load_omegaconf_with_base

    model = OmegaConf.to_container(
        load_omegaconf_with_base("configs/video_generation/robocasa_pnp.yaml").video_generation.model
    )
    model["profile"] = "cogvideox_5b_i2v"
    _, payload = video_cache_key(resolve_model_config(model), "p", 0, _image())
    # Same model payload that keyed the cogvideox_5b_i2v entries written on 2026-12-18.
    assert payload["model"] == {
        "backend": "diffusers",
        "dtype": "bfloat16",
        "family": "cogvideox_i2v",
        "guidance_scale": 6.0,
        "height": 480,
        "model_id": "THUDM/CogVideoX-5b-I2V",
        "negative_prompt": "blurry, flickering, morphing objects, discontinuous motion, teleporting, "
        "sliding without grasp, object melting, camera shake",
        "num_frames": 49,
        "num_inference_steps": 50,
        "width": 720,
    }


def test_corrupt_cache_entry_is_regenerated(tmp_path):
    inner = _CountingGenerator()
    cached = CachedVideoGenerator(inner, MODEL, tmp_path)
    cached.generate(_image(), "p", seed=0)
    frames_path = next(cached.cache_dir.glob("*.npz"))
    frames_path.write_bytes(b"truncated")
    cached.generate(_image(), "p", seed=0)
    assert not cached.last_cache_hit
    assert inner.calls == 2
    assert json.loads(next(cached.cache_dir.glob("*.json")).read_text())["num_frames"] == 4


def test_cache_disabled_returns_inner_generator(tmp_path):
    inner = _CountingGenerator()
    assert maybe_wrap_with_cache(inner, MODEL, {"enabled": False, "dir": str(tmp_path)}) is inner
    assert maybe_wrap_with_cache(inner, MODEL, None) is inner


def test_run_episodes_skips_failures_and_saves_progress_each_episode(tmp_path):
    saved = []

    def run_episode(episode):
        if episode == 1:
            raise RuntimeError("boom")
        return {"episode": episode}

    results, failures = run_episodes(
        num_episodes=4,
        run_episode=run_episode,
        output_dir=tmp_path,
        save_progress=lambda results: saved.append(len(results)),
    )
    assert [r["episode"] for r in results] == [0, 2, 3]
    assert failures[0]["episode"] == 1
    assert saved == [1, 1, 2, 3]
    assert "boom" in (tmp_path / "episode_0001" / "error.txt").read_text()
    assert json.loads((tmp_path / "failures.json").read_text())[0]["episode"] == 1


def test_run_episodes_can_start_at_a_later_episode(tmp_path):
    seen = []

    def run_episode(episode):
        seen.append(episode)
        return {"episode": episode}

    results, failures = run_episodes(
        num_episodes=1,
        start_episode=1,
        run_episode=run_episode,
        output_dir=tmp_path,
        save_progress=lambda results: None,
    )
    assert seen == [1]
    assert [r["episode"] for r in results] == [1]
    assert failures == []


def test_run_episodes_aborts_after_consecutive_failures_but_keeps_progress(tmp_path):
    saved = []

    def run_episode(episode):
        if episode >= 1:
            raise RuntimeError("CUDA out of memory")
        return {"episode": episode}

    with pytest.raises(RuntimeError, match="3 consecutive"):
        run_episodes(
            num_episodes=8,
            run_episode=run_episode,
            output_dir=tmp_path,
            save_progress=lambda results: saved.append(len(results)),
            max_consecutive_failures=3,
        )
    assert saved[-1] == 1
    assert len(json.loads((tmp_path / "failures.json").read_text())) == 3
